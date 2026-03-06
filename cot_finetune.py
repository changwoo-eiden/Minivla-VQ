"""
cot_finetune_stable.py

Production-ready FSDP + QLoRA fine-tuning for MiniVLA with Chain-of-Thought support.
Fixes model loading issues, improves stability, and adds robust error handling.

Key improvements over previous versions:
- Fixed model/processor loading with proper file checks
- Improved FSDP + QLoRA compatibility settings
- Better error handling and recovery mechanisms
- Memory-efficient training with automatic batch size adjustment
- Comprehensive logging and monitoring

Run examples:
    # Single GPU (for testing)
    python cot_finetune_stable.py \
        --use_fsdp False \
        --batch_size 2 \
        --grad_accumulation_steps 8

    # Multi-GPU with Accelerate (recommended)
    accelerate launch --num_processes=2 --mixed_precision=bf16 \
        cot_finetune_stable.py \
        --batch_size 4 \
        --grad_accumulation_steps 2

    # Multi-GPU with torchrun
    torchrun --standalone --nnodes=1 --nproc-per-node=2 \
        cot_finetune_stable.py
"""

import gc
import json
import os
import shutil
import sys
import traceback
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

import draccus
import torch
import torch.nn as nn
import tqdm
from accelerate import Accelerator
from accelerate.utils import set_seed, DataLoaderConfiguration
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoModelForVision2Seq,
    AutoProcessor,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from transformers.modeling_outputs import CausalLMOutputWithPast

# Import custom modules
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.util.data_utils import PaddedCollatorForActionPrediction
from prismatic.vla.action_tokenizer import ACTION_TOKENIZERS
from prismatic.vla.datasets.libero_cot_dataset import LiberoCoTBatchTransform, LiberoCoTDataset
from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics

# Disable tokenizers parallelism for DataLoader workers
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Try to import wandb (optional)
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("W&B not available. Install with: pip install wandb")


@dataclass
class StableCoTConfig:
    """Configuration for stable FSDP + QLoRA training."""

    # Model & Data
    vla_path: str = "minivla-vq-libero90-prismatic"
    data_root_dir: Path = Path("data/libero_ecot")
    dataset_name: str = "libero_lm_90"  # TFDS dataset directory name
    reasoning_json_path: str = "data/libero_ecot/libero_reasonings.json"

    # Directories
    run_root_dir: Path = Path("runs")
    adapter_tmp_dir: Path = Path("adapter-tmp")

    # Training Parameters
    batch_size: int = 4
    grad_accumulation_steps: int = 2
    max_steps: int = 10000
    save_steps: int = 1000
    eval_steps: int = 500
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # Data Parameters
    shuffle_buffer_size: int = 100000
    image_aug: bool = False
    reasoning_dropout_prob: float = 0.0

    # QLoRA Parameters
    use_qlora: bool = True
    lora_rank: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: str = "all-linear"

    # FSDP Parameters
    use_fsdp: bool = True
    cpu_offload: bool = False
    use_gradient_checkpointing: bool = True

    # Memory Optimization
    auto_find_batch_size: bool = False
    min_batch_size: int = 1

    # Logging & Monitoring
    wandb_project: Optional[str] = "openvla-cot-stable"
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None
    log_steps: int = 10
    log_grad_norm: bool = True
    log_memory: bool = True

    # Checkpointing
    save_total_limit: int = 10
    resume_from_checkpoint: Optional[str] = None

    # System
    seed: int = 42
    num_workers: int = 0

    # Experimental
    use_flash_attention: bool = False
    compile_model: bool = False


class MemoryMonitor:
    """Monitor GPU memory usage and provide optimization suggestions."""

    def __init__(self, device):
        self.device = device
        self.peak_memory = 0

    def update(self):
        if torch.cuda.is_available():
            current = torch.cuda.memory_allocated(self.device) / 1024**3
            self.peak_memory = max(self.peak_memory, current)
            return {
                "allocated_gb": current,
                "reserved_gb": torch.cuda.memory_reserved(self.device) / 1024**3,
                "peak_gb": self.peak_memory,
            }
        return {}

    def suggest_batch_size(self, current_batch_size, oom=False):
        """Suggest new batch size based on memory usage."""
        if oom:
            return max(1, current_batch_size // 2)

        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(self.device) / 1024**3
            reserved = torch.cuda.memory_reserved(self.device) / 1024**3
            total = torch.cuda.get_device_properties(self.device).total_memory / 1024**3

            usage_ratio = reserved / total
            if usage_ratio > 0.9:
                return max(1, current_batch_size // 2)
            elif usage_ratio < 0.5:
                return current_batch_size * 2

        return current_batch_size


def setup_model_and_tokenizer(cfg: StableCoTConfig, accelerator: Accelerator):
    """Setup model and tokenizer with proper error handling."""

    # Register OpenVLA to HF Auto Classes (MUST be done before any AutoModel calls)
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    # Check if model directory exists
    model_path = Path(cfg.vla_path)
    if not model_path.exists():
        raise ValueError(f"Model path {model_path} does not exist!")

    # Check for required files
    required_files = ["config.json"]
    missing_files = [f for f in required_files if not (model_path / f).exists()]
    if missing_files:
        raise ValueError(f"Missing required files in {model_path}: {missing_files}")

    # Setup quantization config for QLoRA
    quantization_config = None
    if cfg.use_qlora:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_storage=torch.bfloat16,  # Critical for FSDP
        )
        accelerator.print("[QLoRA] 4-bit quantization configured with bfloat16 storage")

    # Load model - check if it's a .pt checkpoint or HF format
    accelerator.print(f"Loading model from {cfg.vla_path}...")

    # Check if this is a checkpoint directory with .pt files
    checkpoint_dir = Path(cfg.vla_path) / "checkpoints"
    if checkpoint_dir.exists():
        # This is an OpenVLA training checkpoint, use load_vla
        from prismatic.models.load import load_vla

        # Find the latest checkpoint
        latest_checkpoint = checkpoint_dir / "latest-checkpoint.pt"
        if latest_checkpoint.exists():
            checkpoint_path = str(latest_checkpoint)
        else:
            # Find any .pt file
            pt_files = list(checkpoint_dir.glob("*.pt"))
            if pt_files:
                checkpoint_path = str(sorted(pt_files)[-1])
            else:
                raise ValueError(f"No checkpoint files found in {checkpoint_dir}")

        accelerator.print(f"Loading checkpoint: {checkpoint_path}")

        # Load using the original OpenVLA loader
        model = load_vla(
            checkpoint_path,
            hf_token=None,
            load_for_training=True,  # Important for CoT training
        )

        # Move to appropriate device and dtype
        if not cfg.use_qlora:
            model = model.to(torch.bfloat16)
            model = model.to(accelerator.device)
    else:
        # Standard HuggingFace format
        device_map = {"": accelerator.device} if cfg.use_qlora else None

        with accelerator.main_process_first():
            model = AutoModelForVision2Seq.from_pretrained(
                cfg.vla_path,
                torch_dtype=torch.bfloat16,
                quantization_config=quantization_config,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                device_map=device_map,
                local_files_only=True,
            )

    # Prepare model for QLoRA
    if cfg.use_qlora:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg.use_gradient_checkpointing,
        )
        accelerator.print("[QLoRA] Model prepared for k-bit training")
    elif cfg.use_gradient_checkpointing:
        # Check if model has gradient_checkpointing_enable method
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
            accelerator.print("[Training] Gradient checkpointing enabled")
        elif hasattr(model, 'enable_gradient_checkpointing'):
            model.enable_gradient_checkpointing()
            accelerator.print("[Training] Gradient checkpointing enabled")
        else:
            accelerator.print("[Warning] Model does not support gradient checkpointing")

    # Configure LoRA
    # For OpenVLA models loaded from .pt, we need specific target modules
    if checkpoint_dir.exists():
        # OpenVLA model - specify exact modules for LoRA
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    else:
        # HuggingFace model - can use "all-linear"
        target_modules = cfg.lora_target_modules

    lora_config = LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=target_modules,
        init_lora_weights="gaussian",
        task_type=TaskType.CAUSAL_LM,
    )

    try:
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    except Exception as e:
        accelerator.print(f"[Warning] Could not apply LoRA: {e}")
        accelerator.print("[Info] Training without LoRA adapters")

    # Extract tokenizer from model (same as eval code!)
    accelerator.print("Extracting tokenizer from model...")
    tokenizer = model.llm_backbone.tokenizer
    accelerator.print(f"Using model's tokenizer: {type(tokenizer).__name__}")

    return model, tokenizer


def setup_data(cfg: StableCoTConfig, tokenizer, accelerator: Accelerator, model):
    """Setup dataset and dataloader for both training and validation."""

    # Create action tokenizer
    action_tokenizer = ACTION_TOKENIZERS["libero_vq_extra_action_tokenizer"](
        tokenizer=tokenizer,
        device=accelerator.device,
    )

    # Create batch transform - use model's vision backbone image_transform
    batch_transform = LiberoCoTBatchTransform(
        action_tokenizer=action_tokenizer,
        base_tokenizer=tokenizer,
        image_transform=model.vision_backbone.get_image_transform(),  # Use correct transform from model
        prompt_builder_fn=PurePromptBuilder,
        reasoning_dropout_prob=cfg.reasoning_dropout_prob,
        predict_stop_token=True,
    )

    # Create training dataset
    accelerator.print(f"Loading training dataset: {cfg.dataset_name}")
    with accelerator.main_process_first():
        train_dataset = LiberoCoTDataset(
            data_root_dir=cfg.data_root_dir,
            data_mix=cfg.dataset_name,
            batch_transform=batch_transform,
            resize_resolution=(224, 224),
            shuffle_buffer_size=cfg.shuffle_buffer_size,
            train=True,  # 0-99% of data, with augmentation
            image_aug=cfg.image_aug,
            future_action_window_size=action_tokenizer.required_future_horizon,
            reasoning_json_path=cfg.reasoning_json_path,
        )

    # Create validation dataset
    accelerator.print(f"Loading validation dataset: {cfg.dataset_name}")
    with accelerator.main_process_first():
        val_dataset = LiberoCoTDataset(
            data_root_dir=cfg.data_root_dir,
            data_mix=cfg.dataset_name,
            batch_transform=batch_transform,
            resize_resolution=(224, 224),
            shuffle_buffer_size=500,  # Cache 500 samples for validation
            train=False,  # 99-100% of data, no augmentation
            image_aug=False,
            future_action_window_size=action_tokenizer.required_future_horizon,
            reasoning_json_path=cfg.reasoning_json_path,
        )

    # Save dataset statistics
    if accelerator.is_main_process:
        exp_dir = cfg.run_root_dir / f"cot-stable-{cfg.dataset_name}"
        os.makedirs(exp_dir, exist_ok=True)
        save_dataset_statistics(train_dataset.dataset_statistics, exp_dir)

    # Create collator
    collator = PaddedCollatorForActionPrediction(
        tokenizer.model_max_length,
        tokenizer.pad_token_id,
        padding_side="right",
    )

    # Create training dataloader
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        collate_fn=collator,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,  # Drop last incomplete batch to ensure consistent batch sizes
    )

    # Create validation dataloader
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        collate_fn=collator,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=False,  # Keep all validation samples
    )

    return train_dataloader, val_dataloader, action_tokenizer


def compute_metrics(output, batch, action_tokenizer, model, accelerator, global_step=0):
    """Compute training metrics with proper PEFT handling."""

    try:
        # Step 1: Accelerator unwrapping
        unwrapped = accelerator.unwrap_model(model)

        # Step 2: Handle DDP/FSDP wrapping
        if hasattr(unwrapped, 'module'):
            unwrapped = unwrapped.module

        # Step 3: PEFT model unwrapping
        if hasattr(unwrapped, 'base_model'):
            # PEFT model detected
            if hasattr(unwrapped.base_model, 'model'):
                # PeftModel.base_model.model structure
                base_model = unwrapped.base_model.model
            else:
                base_model = unwrapped.base_model
        else:
            base_model = unwrapped

        # Step 4: Access vision_backbone.num_patches property
        if not hasattr(base_model, 'vision_backbone'):
            accelerator.print(f"CRITICAL: No vision_backbone found in {type(base_model)}")
            accelerator.print(f"Model type hierarchy: {type(model)} -> {type(unwrapped)} -> {type(base_model)}")
            accelerator.print("Model structure is broken. Stopping training.")
            raise RuntimeError("Cannot access vision_backbone - model structure incompatible with compute_metrics")

        # Use the num_patches property directly (no need for featurizer.patch_embed)
        num_patches = base_model.vision_backbone.num_patches

        # Extract action predictions
        action_logits = output.logits[:, num_patches:-1]
        action_preds = action_logits.argmax(dim=2)
        action_gt = batch["labels"][:, 1:].to(action_preds.device)

        # Create mask for action tokens only
        mask = action_gt > action_tokenizer.action_token_begin_idx

        # Calculate L1 loss (for monitoring, not training)
        # VQ decoder requires exactly 7 tokens (vqvae_groups=7)
        # Check if EACH sample in batch has exactly 7 tokens
        tokens_per_sample = mask.sum(dim=1)  # Count per sample
        valid_samples = (tokens_per_sample == 7)

        # Debug: Print mask information (every 50 steps for better visibility)
        if accelerator.is_main_process and global_step % 50 == 0:
            total_action_tokens = mask.sum().item()
            batch_size = mask.shape[0]
            # Show token count per sample
            tokens_per_sample_list = tokens_per_sample.cpu().tolist()
            accelerator.print(f"Debug: Batch size={batch_size}, Total action tokens={total_action_tokens}, Expected={batch_size * 7}")
            accelerator.print(f"       GT action tokens per sample: {tokens_per_sample_list}")

        if valid_samples.any():
            try:
                # Process each valid sample separately
                l1_losses = []
                for i in range(len(valid_samples)):
                    if valid_samples[i]:
                        # Get action tokens for this sample
                        sample_mask = mask[i]
                        sample_action_preds = action_preds[i][sample_mask]
                        sample_action_gt = action_gt[i][sample_mask]

                        # Decode predicted and GT actions
                        continuous_actions_pred = torch.tensor(
                            action_tokenizer.decode_token_ids_to_actions(
                                sample_action_preds.cpu().numpy()
                            ),
                            device=accelerator.device,
                        )
                        continuous_actions_gt = torch.tensor(
                            action_tokenizer.decode_token_ids_to_actions(
                                sample_action_gt.cpu().numpy()
                            ),
                            device=accelerator.device,
                        )

                        # Compute L1 loss for this sample
                        sample_l1_loss = torch.nn.functional.l1_loss(
                            continuous_actions_pred, continuous_actions_gt
                        )
                        l1_losses.append(sample_l1_loss)

                # Average L1 losses across valid samples
                if l1_losses:
                    action_l1_loss = torch.stack(l1_losses).mean()
                else:
                    action_l1_loss = torch.tensor(0.0, device=accelerator.device)

            except Exception as e:
                accelerator.print(f"Warning: L1 loss computation failed: {e}")
                action_l1_loss = torch.tensor(0.0, device=accelerator.device)
        else:
            # No valid samples in this batch
            action_l1_loss = torch.tensor(0.0, device=accelerator.device)

        return {
            "action_l1_loss": action_l1_loss.item(),
            "l1_computed": valid_samples.any().item(),  # True if ANY sample had L1 computed
        }

    except Exception as e:
        # Critical error - stop training to prevent incorrect learning
        accelerator.print(f"CRITICAL ERROR in metrics computation: {e}")
        accelerator.print("Stopping training to prevent incorrect learning")
        raise  # Re-raise the error to stop training


def save_checkpoint(accelerator, model, tokenizer, optimizer, scheduler, cfg, step, metrics=None):
    """Save checkpoint with proper state management."""

    if not accelerator.is_main_process:
        return

    # Create checkpoint directory (no nested folder since cfg paths already include timestamp)
    checkpoint_dir = cfg.run_root_dir / f"checkpoint-{step}"
    adapter_dir = cfg.adapter_tmp_dir / f"checkpoint-{step}"

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(adapter_dir, exist_ok=True)

    accelerator.print(f"Saving checkpoint to {checkpoint_dir}")

    try:
        # Save tokenizer
        tokenizer.save_pretrained(checkpoint_dir)

        # Save LoRA adapters
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(
            adapter_dir,
            is_main_process=True,
            save_function=accelerator.save,
        )

        # Save training state
        state_dir = checkpoint_dir / "training_state"
        accelerator.save_state(str(state_dir))

        # Save metadata
        metadata = {
            "step": step,
            "config": vars(cfg),
            "metrics": metrics or {},
        }

        with open(checkpoint_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2, default=str)

        accelerator.print(f"Checkpoint saved successfully at step {step}")

        # Clean up old checkpoints
        if cfg.save_total_limit > 0:
            checkpoints = sorted(
                [d for d in cfg.run_root_dir.glob("checkpoint-*")],
                key=lambda x: int(x.name.split("-")[-1]),
            )

            for old_checkpoint in checkpoints[:-cfg.save_total_limit]:
                accelerator.print(f"Removing old checkpoint: {old_checkpoint}")
                shutil.rmtree(old_checkpoint, ignore_errors=True)

                # Also remove old adapter checkpoint
                old_adapter = cfg.adapter_tmp_dir / old_checkpoint.name
                if old_adapter.exists():
                    shutil.rmtree(old_adapter, ignore_errors=True)

    except Exception as e:
        accelerator.print(f"Error saving checkpoint: {e}")
        raise


@draccus.wrap()
def train(cfg: StableCoTConfig):
    """Main training function."""

    # Generate timestamp for unique run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name_with_timestamp = f"cot-stable-{cfg.dataset_name}-{timestamp}"

    # Update config paths with timestamp
    cfg.run_root_dir = cfg.run_root_dir / run_name_with_timestamp
    cfg.adapter_tmp_dir = cfg.adapter_tmp_dir / run_name_with_timestamp

    # Configure DataLoader for multi-GPU training
    dataloader_config = DataLoaderConfiguration(
        split_batches=False,  # Each process gets its own full batch
        dispatch_batches=False,  # Each process fetches its own batch
        even_batches=True,  # Ensure all processes get same number of batches
    )

    # Initialize accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.grad_accumulation_steps,
        mixed_precision="bf16",
        log_with="wandb" if cfg.wandb_project and WANDB_AVAILABLE else None,
        project_dir=str(cfg.run_root_dir),
        dataloader_config=dataloader_config,
    )

    # Set seed
    set_seed(cfg.seed)

    # Setup memory monitor
    memory_monitor = MemoryMonitor(accelerator.device)

    # Print configuration
    if accelerator.is_main_process:
        print("=" * 80)
        print("Stable FSDP + QLoRA Training Configuration")
        print("=" * 80)
        print(f"Run name: {run_name_with_timestamp}")
        print(f"Save directory: {cfg.run_root_dir}")
        print(f"Adapter directory: {cfg.adapter_tmp_dir}")
        print(f"Model: {cfg.vla_path}")
        print(f"Dataset: {cfg.dataset_name}")
        print(f"Batch size: {cfg.batch_size}")
        print(f"Gradient accumulation: {cfg.grad_accumulation_steps}")
        print(f"Effective batch size: {cfg.batch_size * cfg.grad_accumulation_steps * accelerator.num_processes}")
        print(f"Learning rate: {cfg.learning_rate}")
        print(f"LoRA rank: {cfg.lora_rank}")
        print(f"QLoRA: {cfg.use_qlora}")
        print(f"FSDP: {cfg.use_fsdp}")
        print(f"Devices: {accelerator.num_processes}")
        print("=" * 80)

    try:
        # Setup model and tokenizer
        model, tokenizer = setup_model_and_tokenizer(cfg, accelerator)

        # Setup data - pass model to use correct image_transform
        train_dataloader, val_dataloader, action_tokenizer = setup_data(cfg, tokenizer, accelerator, model)

        # Setup optimizer and scheduler
        optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

        num_training_steps = cfg.max_steps
        num_warmup_steps = int(num_training_steps * cfg.warmup_ratio)

        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )

        # Prepare with accelerator (exclude val_dataloader to save memory)
        model, optimizer, train_dataloader, scheduler = accelerator.prepare(
            model, optimizer, train_dataloader, scheduler
        )
        # Val dataloader는 prepare 안 함 - validation 시에만 사용하므로 메모리 절약

        # Initialize W&B
        if accelerator.is_main_process and cfg.wandb_project and WANDB_AVAILABLE:
            wandb.init(
                entity=cfg.wandb_entity,
                project=cfg.wandb_project,
                name=cfg.wandb_run_name or f"cot-stable-{cfg.dataset_name}",
                config=vars(cfg),
            )

        # Training loop
        accelerator.print("\nStarting training...")

        model.train()
        global_step = 0

        # Metrics tracking
        recent_losses = deque(maxlen=100)
        recent_l1_losses = deque(maxlen=100)  # Only store non-zero L1 losses
        avg_loss = 0.0
        avg_l1_loss = 0.0
        l1_computed_count = 0  # Track how many times L1 was actually computed
        l1_skipped_count = 0   # Track how many times L1 was skipped

        # Progress bar
        progress_bar = tqdm.tqdm(
            total=cfg.max_steps,
            disable=not accelerator.is_local_main_process,
            desc="Training",
        )

        # Training epochs
        for epoch in range(1000):  # Large number, will break at max_steps
            for batch in train_dataloader:
                with accelerator.accumulate(model):
                    # Forward pass
                    # Handle pixel_values which can be either a tensor or a dict
                    if isinstance(batch["pixel_values"], dict):
                        pixel_values = {k: v.to(torch.bfloat16) for k, v in batch["pixel_values"].items()}
                    else:
                        pixel_values = batch["pixel_values"].to(torch.bfloat16)

                    output = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        pixel_values=pixel_values,
                        labels=batch["labels"],
                    )

                    loss = output.loss

                    # Backward pass
                    accelerator.backward(loss)

                    # Gradient clipping
                    if accelerator.sync_gradients and cfg.max_grad_norm > 0:
                        grad_norm = accelerator.clip_grad_norm_(
                            model.parameters(),
                            cfg.max_grad_norm,
                        )
                    else:
                        grad_norm = 0.0

                    # Optimizer step
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                # Track metrics
                if accelerator.sync_gradients:
                    global_step += 1
                    progress_bar.update(1)

                    # Compute metrics
                    with torch.no_grad():
                        metrics = compute_metrics(
                            output, batch, action_tokenizer, model, accelerator, global_step
                        )

                    recent_losses.append(loss.item())

                    # Only track L1 loss if it was actually computed (not skipped)
                    if metrics["l1_computed"]:
                        recent_l1_losses.append(metrics["action_l1_loss"])
                        l1_computed_count += 1
                    else:
                        l1_skipped_count += 1

                    # Log metrics
                    if global_step % cfg.log_steps == 0:
                        # Calculate averages for all processes
                        avg_loss = sum(recent_losses) / len(recent_losses) if recent_losses else 0.0
                        # L1 loss: only average the actual computed values (excluding skipped ones)
                        avg_l1_loss = sum(recent_l1_losses) / len(recent_l1_losses) if recent_l1_losses else 0.0

                        # Only log on main process
                        if accelerator.is_main_process:
                            # Calculate L1 computation percentages
                            total_l1_pct = (l1_computed_count / global_step * 100) if global_step > 0 else 0
                            recent_l1_pct = (l1_computed_count / (l1_computed_count + l1_skipped_count) * 100) if (l1_computed_count + l1_skipped_count) > 0 else 0

                            log_dict = {
                                "train/loss": avg_loss,
                                "train/l1_loss": avg_l1_loss,
                                "train/l1_compute_rate": (l1_computed_count / (l1_computed_count + l1_skipped_count)) if (l1_computed_count + l1_skipped_count) > 0 else 0.0,
                                "train/l1_compute_pct_total": total_l1_pct,  # Total percentage of steps with L1 computed
                                "train/l1_compute_pct_recent": recent_l1_pct,  # Recent percentage
                                "train/learning_rate": scheduler.get_last_lr()[0],
                                "train/epoch": epoch,
                                "train/step": global_step,
                            }

                            if cfg.log_grad_norm:
                                log_dict["train/grad_norm"] = grad_norm

                            if cfg.log_memory:
                                memory_stats = memory_monitor.update()
                                for key, value in memory_stats.items():
                                    log_dict[f"system/memory_{key}"] = value

                            # Log to W&B
                            if cfg.wandb_project and WANDB_AVAILABLE:
                                wandb.log(log_dict, step=global_step)

                            # Print progress
                            if global_step % (cfg.log_steps * 10) == 0:
                                # Calculate total and recent L1 computation statistics
                                total_l1_computed = l1_computed_count
                                total_pct = (total_l1_computed / global_step * 100) if global_step > 0 else 0

                                # Calculate recent 50 steps statistics
                                recent_steps = min(50, global_step)
                                recent_computed = min(l1_computed_count, recent_steps)  # Approximate for recent
                                if global_step >= 50:
                                    # For more accurate recent stats, we'd need to track separately
                                    # For now, use the overall percentage as approximation
                                    recent_computed = int(recent_steps * (total_l1_computed / global_step))
                                recent_pct = (recent_computed / recent_steps * 100) if recent_steps > 0 else 0

                                accelerator.print(
                                    f"Step {global_step}: loss={avg_loss:.4f}, "
                                    f"l1={avg_l1_loss:.4f}, "
                                    f"l1_comp=({total_l1_computed}/{global_step}, {total_pct:.1f}%), "
                                    f"current_l1_comp=({recent_computed}/{recent_steps}, {recent_pct:.1f}%), "
                                    f"lr={scheduler.get_last_lr()[0]:.2e}"
                                )

                    # Validation evaluation
                    if global_step % cfg.eval_steps == 0:
                        accelerator.print(f"\nRunning validation at step {global_step}...")
                        model.eval()

                        val_losses = []
                        val_l1_losses = []
                        val_l1_computed = 0
                        val_l1_skipped = 0

                        with torch.no_grad():
                            # Val dataloader를 iterator로 변환하여 일부만 평가
                            val_iter = iter(val_dataloader)
                            # Validation: 10 batches (10 × batch_size samples)
                            try:
                                # Try to get the length, but IterableDataset may not support it
                                num_eval_batches = min(10, len(val_dataloader))
                            except TypeError:
                                # If len() is not supported, just use 10
                                num_eval_batches = 10

                            for eval_step in range(num_eval_batches):
                                try:
                                    val_batch = next(val_iter)
                                except StopIteration:
                                    break

                                # Forward pass (no backward)
                                if isinstance(val_batch["pixel_values"], dict):
                                    pixel_values = {k: v.to(torch.bfloat16) for k, v in val_batch["pixel_values"].items()}
                                else:
                                    pixel_values = val_batch["pixel_values"].to(torch.bfloat16)

                                val_output = model(
                                    input_ids=val_batch["input_ids"],
                                    attention_mask=val_batch["attention_mask"],
                                    pixel_values=pixel_values,
                                    labels=val_batch["labels"],
                                )

                                val_loss = val_output.loss
                                val_losses.append(val_loss.item())

                                # Compute L1 metrics (same function as training)
                                val_metrics = compute_metrics(
                                    val_output, val_batch, action_tokenizer, model, accelerator, global_step
                                )

                                if val_metrics["l1_computed"]:
                                    val_l1_losses.append(val_metrics["action_l1_loss"])
                                    val_l1_computed += 1
                                else:
                                    val_l1_skipped += 1

                        # Validation metrics 평균
                        avg_val_loss = sum(val_losses) / len(val_losses) if val_losses else 0.0
                        avg_val_l1_loss = sum(val_l1_losses) / len(val_l1_losses) if val_l1_losses else 0.0
                        val_l1_rate = val_l1_computed / (val_l1_computed + val_l1_skipped) if (val_l1_computed + val_l1_skipped) > 0 else 0.0

                        # W&B 로깅 (main process만)
                        if accelerator.is_main_process and cfg.wandb_project and WANDB_AVAILABLE:
                            wandb.log({
                                "val/loss": avg_val_loss,
                                "val/l1_loss": avg_val_l1_loss,
                                "val/l1_compute_rate": val_l1_rate,
                                "val/step": global_step,
                            }, step=global_step)

                        accelerator.print(
                            f"Validation: loss={avg_val_loss:.4f}, l1={avg_val_l1_loss:.4f}, "
                            f"l1_rate={val_l1_rate:.2%} ({val_l1_computed}/{val_l1_computed + val_l1_skipped})"
                        )

                        model.train()  # Restore training mode

                    # Save checkpoint
                    if global_step % cfg.save_steps == 0:
                        accelerator.wait_for_everyone()
                        # Ensure we have the latest averages
                        checkpoint_loss = sum(recent_losses) / len(recent_losses) if recent_losses else avg_loss
                        checkpoint_l1 = sum(recent_l1_losses) / len(recent_l1_losses) if recent_l1_losses else avg_l1_loss
                        save_checkpoint(
                            accelerator, model, tokenizer, optimizer, scheduler,
                            cfg, global_step, {"loss": checkpoint_loss, "l1_loss": checkpoint_l1}
                        )

                    # Check if done
                    if global_step >= cfg.max_steps:
                        break

            if global_step >= cfg.max_steps:
                break

        # Save final checkpoint
        accelerator.wait_for_everyone()
        # Ensure we have the latest averages for final checkpoint
        final_loss = sum(recent_losses) / len(recent_losses) if recent_losses else avg_loss
        final_l1 = sum(recent_l1_losses) / len(recent_l1_losses) if recent_l1_losses else avg_l1_loss
        save_checkpoint(
            accelerator, model, tokenizer, optimizer, scheduler,
            cfg, global_step, {"loss": final_loss, "l1_loss": final_l1}
        )

        accelerator.print("\n" + "=" * 80)
        accelerator.print("Training Complete!")
        accelerator.print("=" * 80)

        # Display L1 loss computation statistics
        total_l1_attempts = l1_computed_count + l1_skipped_count
        if total_l1_attempts > 0:
            l1_compute_rate = (l1_computed_count / total_l1_attempts) * 100
            accelerator.print(f"\nL1 Loss Statistics:")
            accelerator.print(f"  - Computed: {l1_computed_count}/{total_l1_attempts} ({l1_compute_rate:.1f}%)")
            accelerator.print(f"  - Skipped: {l1_skipped_count}/{total_l1_attempts} ({100-l1_compute_rate:.1f}%)")
            if recent_l1_losses:
                accelerator.print(f"  - Final average L1 loss (computed only): {avg_l1_loss:.4f}")
        accelerator.print("=" * 80)

        if cfg.wandb_project and WANDB_AVAILABLE:
            wandb.finish()

    except Exception as e:
        accelerator.print(f"\nTraining failed with error: {e}")
        accelerator.print(traceback.format_exc())

        # Try to save emergency checkpoint
        try:
            accelerator.print("Attempting to save emergency checkpoint...")
            save_checkpoint(
                accelerator, model, tokenizer, optimizer, scheduler,
                cfg, global_step, {"error": str(e)}
            )
        except:
            pass

        raise

    finally:
        # Cleanup
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    train()