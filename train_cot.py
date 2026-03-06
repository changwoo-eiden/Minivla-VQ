#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VLA CoT DDP 학습 스크립트
Frozen VLA + LoRA + CoT Decoder, 3-GPU DistributedDataParallel

실행 방법:
  CUDA_VISIBLE_DEVICES=0,1,2 torchrun --nproc_per_node=3 train_cot.py --epochs 50 --batch-size 4

단일 GPU:
  python train_cot.py --epochs 50 --batch-size 4
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import get_scheduler
from tqdm import tqdm
import sys
import json
import re
import argparse
from datetime import datetime


class TeeLogger:
    """stdout을 화면 + 로그 파일에 동시 출력"""
    def __init__(self, log_path):
        self.terminal = sys.stdout
        self.log_file = open(log_path, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

from vla_cot_model import VLACoTModel, CoTConfig
from prepare_cot_dataset import VLAStepReasoningDataset


# ============================================================
# DDP Utilities
# ============================================================

def setup_ddp():
    """DDP 초기화. 이미 init 되어있으면 재초기화하지 않음."""
    if not dist.is_available():
        raise RuntimeError("torch.distributed not available")

    if not dist.is_initialized():
        # NCCL timeout 증가 (기본 30분 → 60분)
        timeout = torch.distributed.timedelta(minutes=60)
        dist.init_process_group(backend="nccl", timeout=timeout)

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_ddp():
    return dist.is_initialized()


def is_main():
    return not is_ddp() or dist.get_rank() == 0


def print_main(*args, **kwargs):
    """rank 0에서만 출력"""
    if is_main():
        print(*args, **kwargs)


# ============================================================
# Trainer
# ============================================================

class CoTTrainer:
    """VLA CoT DDP 트레이너"""

    def __init__(self, config, local_rank=0):
        self.config = config
        self.local_rank = local_rank
        self.device = torch.device(f"cuda:{local_rank}")
        self.distributed = is_ddp()
        self.rank = dist.get_rank() if self.distributed else 0
        self.world_size = dist.get_world_size() if self.distributed else 1

        print_main(f"Using {self.world_size} GPU(s), device: cuda:{local_rank}")

        # ── 모델 초기화 ──
        self.model = VLACoTModel(config).to(self.device)

        # DDP 래핑
        if self.distributed:
            self.model = DDP(
                self.model,
                device_ids=[local_rank],
                find_unused_parameters=True,
            )
            self.base_model = self.model.module
        else:
            self.base_model = self.model

        self.tokenizer = self.base_model.tokenizer
        self.pad_token_id = self.tokenizer.pad_token_id
        self.bos_token_id = self.tokenizer.bos_token_id or self.pad_token_id

        # ── 옵티마이저 (분리된 learning rate) ──
        lora_params = [p for n, p in self.base_model.named_parameters()
                       if 'lora' in n and p.requires_grad]
        # CoT Decoder: embedding은 weight_decay 0, 나머지는 0.01
        cot_embed_params = [p for n, p in self.base_model.named_parameters()
                            if 'cot_decoder' in n and 'embedding' in n and p.requires_grad]
        cot_other_params = [p for n, p in self.base_model.named_parameters()
                            if 'cot_decoder' in n and 'embedding' not in n and p.requires_grad]

        print_main(f"LoRA parameters: {sum(p.numel() for p in lora_params):,}")
        print_main(f"CoT Embed parameters: {sum(p.numel() for p in cot_embed_params):,}")
        print_main(f"CoT Other parameters: {sum(p.numel() for p in cot_other_params):,}")

        self.optimizer = torch.optim.AdamW([
            {'params': lora_params, 'lr': 3e-5, 'weight_decay': 0.01},
            {'params': cot_embed_params, 'lr': 1e-4, 'weight_decay': 0.0},
            {'params': cot_other_params, 'lr': 1e-4, 'weight_decay': 0.01},
        ], betas=(0.9, 0.95))

        # ── 스케줄러 ──
        num_training_steps = 100000
        num_warmup_steps = 500
        self.scheduler = get_scheduler(
            "cosine", self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )
        print_main(f"Scheduler: warmup {num_warmup_steps}, total {num_training_steps} steps")

        # ── 체크포인트 ──
        self.checkpoint_dir = "/root/minivla_tg/checkpoints/vla_cot"
        if is_main():
            os.makedirs(self.checkpoint_dir, exist_ok=True)

        # ── VQ-VAE Action Decoder (rank 0 only, 디버깅용) ──
        self.vqvae_decoder = None
        if is_main():
            try:
                from vqvae_action_decoder import VQVAEActionDecoder
                self.vqvae_decoder = VQVAEActionDecoder(
                    vqvae_checkpoint_path="/root/minivla_tg/vla-scripts/vqvae_ckpts_final_0116/vqvae_final.pt",
                    normalizer_path="/root/minivla_tg/vla-scripts/vqvae_ckpts_final_0116/normalizer.json",
                    device=self.device
                )
                print("VQ-VAE Action Decoder initialized for L1 debugging")
            except Exception as e:
                print(f"VQ-VAE decoder init failed: {e}")

        # ── 학습 통계 ──
        self.global_step = 0
        self.best_val_loss = float('inf')

        # ── Loss History (plot용 저장) ──
        self.loss_history = []  # 매 스텝 loss 기록

    # ────────────────────────────────────────────────────────
    # Training
    # ────────────────────────────────────────────────────────

    def _prepare_decoder_inputs(self, labels):
        """labels에서 decoder_input_ids 생성 (-100을 pad로 치환 후 right-shift)"""
        safe_labels = labels.clone()
        safe_labels[safe_labels == -100] = self.pad_token_id

        decoder_input_ids = torch.zeros_like(labels)
        decoder_input_ids[:, 1:] = safe_labels[:, :-1]
        decoder_input_ids[:, 0] = self.bos_token_id
        return decoder_input_ids

    def _move_pixel_values(self, pixel_values):
        """pixel_values를 GPU로 이동"""
        if pixel_values is None:
            return None
        if isinstance(pixel_values, dict):
            return {k: v.to(self.device) for k, v in pixel_values.items()}
        return pixel_values.to(self.device)

    def train_epoch(self, train_loader, train_sampler, epoch):
        """학습 에포크"""
        self.model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        total_loss = 0.0
        num_batches = 0
        accumulation_steps = 2  # batch=4 × 3GPU × 2accum = effective 24 (큰 모델로 메모리 고려)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}") if is_main() else train_loader

        for batch_idx, batch in enumerate(pbar):
            try:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                component_info = batch['components']
                pixel_values_front = self._move_pixel_values(batch.get('pixel_values_front'))
                pixel_values_gripper = self._move_pixel_values(batch.get('pixel_values_gripper'))

                # ───────────────────────────────────────────────────────
                # 🔍 DEBUG: 토큰 범위 검증 (CUDA device-side assert 조기 탐지)
                # ───────────────────────────────────────────────────────
                vocab_size = len(self.tokenizer)  # .vocab_size는 업데이트 안 되므로 len() 사용

                # input_ids 검사
                mx = input_ids.max().item()
                mn = input_ids.min().item()
                if mn < 0:
                    raise ValueError(f"[Rank {self.rank}] input_ids has NEGATIVE token: min={mn}, batch_idx={batch_idx}")
                if mx >= vocab_size:
                    raise ValueError(f"[Rank {self.rank}] input_ids OUT OF RANGE: max={mx}, vocab_size={vocab_size}, batch_idx={batch_idx}")

                # labels 검사 (-100 제외) + 범위 벗어난 값 클램핑
                valid_mask = (labels != -100)
                if valid_mask.any():
                    lmx = labels[valid_mask].max().item()
                    lmn = labels[valid_mask].min().item()
                    if lmn < 0:
                        print(f"⚠️ [Rank {self.rank}] labels NEGATIVE detected (min={lmn}), batch_idx={batch_idx}. Clamping to 0.")
                        labels = torch.where(labels == -100, labels, torch.clamp(labels, min=0, max=vocab_size-1))
                    if lmx >= vocab_size:
                        print(f"⚠️ [Rank {self.rank}] labels OUT OF RANGE detected (max={lmx}, vocab={vocab_size}), batch_idx={batch_idx}. Clamping.")
                        labels = torch.where(labels == -100, labels, torch.clamp(labels, min=0, max=vocab_size-1))

                # decoder_input_ids 생성
                decoder_input_ids = self._prepare_decoder_inputs(labels)

                # decoder_input_ids 검사 (가장 중요!)
                dmx = decoder_input_ids.max().item()
                dmn = decoder_input_ids.min().item()
                if dmn < 0:
                    raise ValueError(f"[Rank {self.rank}] decoder_input_ids has NEGATIVE token: min={dmn}, batch_idx={batch_idx}")
                if dmx >= vocab_size:
                    raise ValueError(f"[Rank {self.rank}] decoder_input_ids OUT OF RANGE: max={dmx}, vocab_size={vocab_size}, batch_idx={batch_idx}")
                # ───────────────────────────────────────────────────────

                # 순전파
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    decoder_input_ids=decoder_input_ids,
                    labels=labels,
                    component_info=component_info,
                    pixel_values_front=pixel_values_front,
                    pixel_values_gripper=pixel_values_gripper,
                )

                loss = outputs['loss'] / accumulation_steps
                loss.backward()

                # Gradient accumulation step
                if (batch_idx + 1) % accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        max_norm=1.0,
                    )
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1

                raw_loss = loss.item() * accumulation_steps
                total_loss += raw_loss
                num_batches += 1

                # 매 스텝 로그 + loss history 기록 (rank 0)
                if is_main():
                    lr = self.scheduler.get_last_lr()[0]
                    print(f"  [step {self.global_step}] loss={raw_loss:.4f}  lr={lr:.6f}")
                    if isinstance(pbar, tqdm):
                        pbar.set_postfix({'loss': f"{raw_loss:.4f}", 'step': self.global_step})

                    # Loss history 기록
                    self.loss_history.append({
                        'step': self.global_step,
                        'epoch': epoch,
                        'loss': raw_loss,
                        'lr': lr
                    })

            except Exception as e:
                print(f"❌ [Rank {self.rank}] Error at batch {batch_idx}: {e}")
                import traceback
                traceback.print_exc()
                # DDP에서는 모든 rank가 동일하게 에러를 처리해야 함
                if self.distributed:
                    print(f"[Rank {self.rank}] Skipping batch due to error...")
                    continue
                else:
                    raise

        avg_loss = total_loss / max(num_batches, 1)

        # DDP: 모든 rank의 loss 평균
        if self.distributed:
            loss_tensor = torch.tensor(avg_loss, device=self.device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
            avg_loss = loss_tensor.item()

        return avg_loss

    # ────────────────────────────────────────────────────────
    # Validation (rank 0 only)
    # ────────────────────────────────────────────────────────

    def _parse_action_tokens(self, generated_text):
        """<vqvae_N> action 토큰 추출"""
        action_match = re.search(r'<action>(.*?)</action>', generated_text, re.DOTALL)
        if not action_match:
            return None
        vq_codes = [int(m) for m in re.findall(r'<vqvae_(\d+)>', action_match.group(1))]
        if len(vq_codes) != 8:
            return None
        VQ_VAE_TOKEN_START = 151681
        token_ids = [code + VQ_VAE_TOKEN_START for code in vq_codes]
        return torch.tensor(token_ids, dtype=torch.long)

    def _get_ground_truth_actions(self, batch, dataset, indices):
        """ground truth action 로드"""
        gt_actions = []
        for i in indices:
            episode_id = batch['episode'][i]
            step_id = batch['step_id'][i]
            if episode_id not in dataset.episode_data:
                gt_actions.append(torch.zeros(7))
                continue
            episode_steps = dataset.episode_data[episode_id]
            step_idx = int(step_id)
            if step_idx >= len(episode_steps):
                gt_actions.append(torch.zeros(7))
                continue
            action = episode_steps[step_idx]['action']
            gt_actions.append(torch.from_numpy(action).float())
        return torch.stack(gt_actions).to(self.device)

    @torch.no_grad()
    def validate(self, val_loader, dataset=None):
        """검증 (rank 0 only) — 전체 배치에서 L1 계산"""
        if not is_main():
            return 0.0, [], 0.0  # 다른 rank는 즉시 반환

        self.base_model.eval()
        total_loss = 0.0
        num_batches = 0
        display_samples = []       # 로그 출력용 (최대 3개)
        total_action_l1 = 0.0
        action_l1_count = 0
        parse_fail_count = 0
        total_samples = 0

        for batch in tqdm(val_loader, desc="Validation"):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            component_info = batch['components']
            pixel_values_front = self._move_pixel_values(batch.get('pixel_values_front'))
            pixel_values_gripper = self._move_pixel_values(batch.get('pixel_values_gripper'))

            decoder_input_ids = self._prepare_decoder_inputs(labels)

            outputs = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                labels=labels,
                component_info=component_info,
                pixel_values_front=pixel_values_front,
                pixel_values_gripper=pixel_values_gripper,
            )

            total_loss += outputs['loss'].item()
            num_batches += 1

            # 모든 배치에서 L1 계산
            if self.vqvae_decoder is not None and dataset is not None:
                try:
                    logits = outputs['logits']
                    predicted_ids = torch.argmax(logits, dim=-1)
                    for i in range(input_ids.size(0)):
                        total_samples += 1
                        generated_text = self.tokenizer.decode(predicted_ids[i], skip_special_tokens=False)
                        action_token_ids = self._parse_action_tokens(generated_text)
                        if action_token_ids is None:
                            parse_fail_count += 1
                            continue
                        action_token_ids = action_token_ids.unsqueeze(0).to(self.device)
                        decoded_actions = self.vqvae_decoder.decode_tokens_to_actions(action_token_ids)
                        pred_action = decoded_actions[0, 0, :]
                        gt_action = self._get_ground_truth_actions(batch, dataset, [i])[0]
                        action_l1 = torch.abs(pred_action - gt_action).mean().item()
                        total_action_l1 += action_l1
                        action_l1_count += 1

                        # 로그 출력용 샘플 (처음 3개만 저장)
                        if len(display_samples) < 3:
                            display_samples.append({
                                'episode': batch['episode'][i],
                                'step_id': batch['step_id'][i],
                                'generated_text': generated_text[:300],
                                'pred_action': pred_action.cpu().tolist(),
                                'gt_action': gt_action.cpu().tolist(),
                                'action_l1': action_l1,
                            })
                except Exception as e:
                    print(f"Action L1 error: {e}")

        avg_loss = total_loss / max(num_batches, 1)
        avg_action_l1 = total_action_l1 / action_l1_count if action_l1_count > 0 else 0.0
        parse_rate = (total_samples - parse_fail_count) / total_samples * 100 if total_samples > 0 else 0.0
        print(f"  Action parse: {total_samples - parse_fail_count}/{total_samples} ({parse_rate:.1f}%), L1 samples: {action_l1_count}")
        return avg_loss, display_samples, avg_action_l1

    # ────────────────────────────────────────────────────────
    # Checkpoint
    # ────────────────────────────────────────────────────────

    def load_checkpoint(self, checkpoint_path):
        """체크포인트 로드 (모든 rank에서 호출)"""
        print_main(f"Loading checkpoint from {checkpoint_path}")

        # map_location으로 각 rank의 device에 맞게 로드
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # 모델 파라미터 로드
        self.base_model.load_state_dict(checkpoint['model_state_dict'])

        # Optimizer & Scheduler 로드
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        # 학습 상태 복원
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        start_epoch = checkpoint['epoch'] + 1  # 다음 에포크부터 시작

        # loss_history 복원 (있는 경우)
        if is_main():
            loss_history_path = os.path.join(self.checkpoint_dir, 'loss_history.json')
            if os.path.exists(loss_history_path):
                with open(loss_history_path, 'r') as f:
                    self.loss_history = json.load(f)
                print(f"✅ Loss history loaded: {len(self.loss_history)} entries")

        print_main(f"✅ Checkpoint loaded: epoch={checkpoint['epoch']}, step={self.global_step}, best_val_loss={self.best_val_loss:.4f}")

        return start_epoch

    def save_checkpoint(self, epoch, train_loss, val_loss):
        """체크포인트 저장 (rank 0 only)"""
        if not is_main():
            return

        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.base_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'best_val_loss': self.best_val_loss,
            'config': self.config.__dict__,
        }

        # 주기적 저장
        if self.global_step > 0 and self.global_step % 50000 == 0:
            path = os.path.join(self.checkpoint_dir, f'checkpoint_step_{self.global_step}.pt')
            torch.save(checkpoint, path)
            print(f"Checkpoint saved at step {self.global_step}")

        # Best 저장
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            torch.save(checkpoint, os.path.join(self.checkpoint_dir, 'best_checkpoint.pt'))
            print(f"New best model: val_loss={val_loss:.4f}")

        # Latest 저장
        torch.save(checkpoint, os.path.join(self.checkpoint_dir, 'latest_checkpoint.pt'))

    # ────────────────────────────────────────────────────────
    # Main Training Loop
    # ────────────────────────────────────────────────────────

    def train(self, train_loader, val_loader, train_sampler, dataset=None, num_epochs=10, resume_from=None):
        """전체 학습 루프"""
        start_epoch = 0

        # Resume from checkpoint
        if resume_from is not None and os.path.exists(resume_from):
            start_epoch = self.load_checkpoint(resume_from)
            print_main(f"▶️ Resuming from epoch {start_epoch}")
        else:
            print_main(f"Starting training from scratch for {num_epochs} epochs on {self.world_size} GPU(s)...")

        for epoch in range(start_epoch, num_epochs):
            print_main(f"\n{'='*60}")
            print_main(f"Epoch {epoch+1}/{num_epochs} | Step: {self.global_step} | Best Val: {self.best_val_loss:.4f}")
            print_main('='*60)

            # ── 학습 ──
            train_loss = self.train_epoch(train_loader, train_sampler, epoch)

            # ── 검증 + 저장 (rank 0 only) ──
            # DDP: barrier BEFORE validation to ensure all ranks finished training
            if self.distributed:
                dist.barrier()

            if is_main():
                try:
                    val_loss, samples, avg_action_l1 = self.validate(val_loader, dataset)
                    self.save_checkpoint(epoch, train_loss, val_loss)

                    # Loss history JSON 저장
                    loss_history_path = os.path.join(self.checkpoint_dir, 'loss_history.json')
                    with open(loss_history_path, 'w') as f:
                        json.dump(self.loss_history, f, indent=2)
                    print(f"  Loss history saved to {loss_history_path}")

                    print(f"\nEpoch {epoch+1} Results:")
                    print(f"  Train Loss: {train_loss:.4f}")
                    print(f"  Val Loss:   {val_loss:.4f}")
                    if avg_action_l1 > 0:
                        print(f"  Avg Action L1: {avg_action_l1:.6f}")

                    for i, s in enumerate(samples):
                        print(f"\n  Sample {i+1}: {s['episode']} Step {s['step_id']}")
                        print(f"    Generated: {s['generated_text'][:200]}...")
                        if 'action_l1' in s:
                            print(f"    Pred Action: {[f'{x:.4f}' for x in s['pred_action']]}")
                            print(f"    GT Action:   {[f'{x:.4f}' for x in s['gt_action']]}")
                            print(f"    L1: {s['action_l1']:.6f}")
                except Exception as e:
                    print(f"⚠️ Validation error on rank 0: {e}")
                    import traceback
                    traceback.print_exc()

            # DDP barrier: wait for rank 0 to finish validation
            if self.distributed:
                dist.barrier()

        print_main(f"\nTraining completed! Best val_loss: {self.best_val_loss:.4f}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='VLA CoT DDP Training')
    parser.add_argument('--debug', action='store_true',
                        help='Debug mode: 1 episode only')
    parser.add_argument('--max-files', type=int, default=None,
                        help='Max episode files to load')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Per-GPU batch size (A6000 48GB: 4~8 가능)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint path (e.g., checkpoints/vla_cot/latest_checkpoint.pt)')
    args = parser.parse_args()

    # ── DDP 설정 ──
    distributed = "LOCAL_RANK" in os.environ
    if distributed:
        rank, world_size, local_rank = setup_ddp()
    else:
        rank, world_size, local_rank = 0, 1, 0
        torch.cuda.set_device(local_rank)

    max_files = 1 if args.debug else args.max_files

    # ── Config ──
    config = CoTConfig()

    # ── Trainer (모델 초기화 포함) ──
    print_main("Initializing trainer (PrismaticVLM + LoRA + CoT Decoder)...")
    trainer = CoTTrainer(config, local_rank=local_rank)

    # ── 데이터 ──
    image_transform = trainer.base_model.image_transform
    print_main(f"Image transform: {type(image_transform).__name__}")

    reasoning_data_dir = "/root/minivla_tg/VLA_C2/reasoning_data"
    episodes_dir = "/root/minivla_tg/VLA_C2/episodes"

    print_main("Loading dataset...")
    dataset = VLAStepReasoningDataset(
        reasoning_data_dir,
        episodes_dir=episodes_dir,
        image_transform=image_transform,
        max_files=max_files,
    )
    print_main(f"Dataset: {len(dataset)} samples")

    # ── Train / Val 분할 (모든 rank에서 동일한 split) ──
    total_size = len(dataset)
    train_size = int(total_size * 0.8)
    val_size = total_size - train_size
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size], generator=generator
    )
    print_main(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # ── collate_fn ──
    def collate_fn(batch):
        episode = [item['episode'] for item in batch]
        step_id = [item['step_id'] for item in batch]
        input_ids = torch.stack([item['input_ids'] for item in batch])
        attention_mask = torch.stack([item['attention_mask'] for item in batch])
        labels = torch.stack([item['labels'] for item in batch])
        decoder_attention_mask = torch.stack([item['decoder_attention_mask'] for item in batch])
        components = [item['components'] for item in batch]
        instruction = [item['instruction'] for item in batch]

        def _stack_pixel_values(pv_list):
            if all(pv is not None for pv in pv_list):
                if isinstance(pv_list[0], dict):
                    return {k: torch.stack([pv[k] for pv in pv_list]) for k in pv_list[0].keys()}
                else:
                    return torch.stack(pv_list)
            return None

        pixel_values_front = _stack_pixel_values([item['pixel_values_front'] for item in batch])
        pixel_values_gripper = _stack_pixel_values([item['pixel_values_gripper'] for item in batch])

        return {
            'episode': episode,
            'step_id': step_id,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'decoder_attention_mask': decoder_attention_mask,
            'components': components,
            'instruction': instruction,
            'pixel_values_front': pixel_values_front,
            'pixel_values_gripper': pixel_values_gripper,
        }

    # ── DataLoader + DistributedSampler ──
    if distributed:
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=world_size, rank=rank, shuffle=True
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=train_sampler,
            num_workers=0,
            pin_memory=True,
            collate_fn=collate_fn,
        )
    else:
        train_sampler = None
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True,
            collate_fn=collate_fn,
        )

    # Val loader (모든 데이터, rank 0에서만 사용)
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    eff_batch = args.batch_size * world_size * 2  # * accumulation_steps (2로 수정)
    print_main(f"Per-GPU batch: {args.batch_size}, Effective batch: {eff_batch}")
    print_main(f"Train batches/GPU: {len(train_loader)}, Val batches: {len(val_loader)}")

    # ── 학습 시작 ──
    trainer.train(
        train_loader, val_loader, train_sampler,
        dataset=dataset, num_epochs=args.epochs,
        resume_from=args.resume,
    )


if __name__ == "__main__":
    # 로그 파일 자동 저장 (rank 0만)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank == 0:
        os.makedirs("/root/minivla_tg/logs", exist_ok=True)
        log_path = f"/root/minivla_tg/logs/train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        sys.stdout = TeeLogger(log_path)
        print(f"Logging to {log_path}")

    distributed = "LOCAL_RANK" in os.environ
    try:
        main()
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()
