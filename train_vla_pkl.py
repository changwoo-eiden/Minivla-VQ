#!/usr/bin/env python3
"""
train_vla_pkl.py

Fine-tune MiniVLA (Qwen2.5 + DinoSigLIP, front+wrist) on custom pkl data
using VQ action tokens. Replaces the RLDS pipeline with a direct pkl loader.

Single GPU:
    python train_vla_pkl.py

Multi-GPU (torchrun):
    torchrun --standalone --nnodes 1 --nproc-per-node 4 train_vla_pkl.py

Key flags:
    --pretrained_checkpoint : path to minivla .pt file
    --data_dir              : folder containing episode_*.pkl
    --ep_start / --ep_end   : episode range to use
    --action_tokenizer      : name registered in ACTION_TOKENIZERS
    --batch_size            : per-device batch size
    --epochs                : training epochs
"""

import argparse
import glob
import json
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset
from torchvision import transforms as T

import tqdm

from prismatic.models import load_vla
from prismatic.util.data_utils import IGNORE_INDEX, PaddedCollatorForActionPrediction
from prismatic.vla.action_tokenizer import ACTION_TOKENIZERS


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------

def setup_ddp():
    """Init DDP if running under torchrun; otherwise single-GPU."""
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        if not dist.is_initialized():
            dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
        return local_rank, dist.get_rank(), dist.get_world_size()
    return 0, 0, 1


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def move_batch(batch: dict, device: str) -> dict:
    """Recursively move tensors (and dicts of tensors) to device."""
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        elif isinstance(v, dict):
            out[k] = {kk: vv.to(device) for kk, vv in v.items()}
        else:
            out[k] = v  # e.g. dataset_names list
    return out


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PklWristDataset(Dataset):
    """
    Loads pkl episodes (episode_000000.pkl ~ episode_000059.pkl).
    Each step has: image_front (H,W,3 uint8), image_gripper (H,W,3 uint8),
                   action (7,), instruction (str).

    Each sample is a window of chunk_len consecutive steps.
    Stores episode_idx per sample for train/val splitting by episode.
    """

    def __init__(
        self,
        data_dir: str,
        action_tokenizer,
        image_transform,
        tokenizer,
        prompt_builder_fn,
        normalizer_path: str,
        chunk_len: int = 8,
        ep_start: int = 0,
        ep_end: int = 59,
        augment: bool = False,
        idle_threshold: float = 0.0,
    ):
        self.action_tokenizer = action_tokenizer
        self.image_transform = image_transform
        self.tokenizer = tokenizer
        self.prompt_builder_fn = prompt_builder_fn
        self.chunk_len = chunk_len
        self.augment = augment
        self.idle_threshold = idle_threshold
        if augment:
            self.aug_transform = T.Compose([
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
                T.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            ])

        # Load normalizer (mean/std used during VQ training)
        with open(normalizer_path, "r") as f:
            norm = json.load(f)
        self.norm_mean = np.array(norm["mean"], dtype=np.float32)  # (6,)
        self.norm_std  = np.array(norm["std"],  dtype=np.float32)  # (6,)
        print(f"[Dataset] Loaded normalizer from {normalizer_path}")

        self.samples: List[dict] = []
        self._load(data_dir, ep_start, ep_end)

    def _load(self, data_dir: str, ep_start: int, ep_end: int):
        all_files = sorted(glob.glob(os.path.join(data_dir, "episode_*.pkl")))
        pkl_files = []
        for f in all_files:
            stem = os.path.splitext(os.path.basename(f))[0]
            try:
                idx = int(stem.split("_")[-1])
            except ValueError:
                continue
            if ep_start <= idx <= ep_end:
                pkl_files.append((idx, f))

        if not pkl_files:
            raise FileNotFoundError(
                f"No episode pkl files found in '{data_dir}' for range [{ep_start}, {ep_end}]"
            )

        pkl_files.sort()
        print(f"[Dataset] Loading {len(pkl_files)} episodes (ep {ep_start}~{ep_end})")
        for ep_idx, fpath in tqdm.tqdm(pkl_files, desc="Loading pkl"):
            with open(fpath, "rb") as f:
                episode = pickle.load(f)
            T = len(episode)
            n_idle = 0
            for t in range(T - self.chunk_len + 1):
                step = episode[t]
                action_chunk = np.array(
                    [episode[t + k]["action"] for k in range(self.chunk_len)],
                    dtype=np.float32,
                )  # (chunk_len, 7)
                # Filter idle samples (normalized): skip if max action norm < threshold
                if self.idle_threshold > 0:
                    norm_chunk = (action_chunk[:, :-1] - self.norm_mean) / self.norm_std
                    chunk_norm = np.linalg.norm(norm_chunk, axis=1).max()
                    if chunk_norm < self.idle_threshold:
                        n_idle += 1
                        continue
                self.samples.append({
                    "front":       step["image_front"],    # (H, W, 3) uint8
                    "wrist":       step["image_gripper"],  # (H, W, 3) uint8
                    "action":      action_chunk,
                    "instruction": step["instruction"],
                    "ep_idx":      ep_idx,
                })

        if self.idle_threshold > 0:
            print(f"[Dataset] Filtered {n_idle} idle samples (threshold={self.idle_threshold})")
        print(f"[Dataset] Total samples: {len(self.samples)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        s = self.samples[idx]

        # ── Images ──────────────────────────────────────────────────────────
        front_pil = Image.fromarray(s["front"])
        wrist_pil = Image.fromarray(s["wrist"])
        if self.augment:
            front_pil = self.aug_transform(front_pil)
            wrist_pil = self.aug_transform(wrist_pil)
        pixel_values = self.image_transform([front_pil, wrist_pil])

        # ── Action: normalize (same as VQ training) then tokenize ──────────
        action_chunk = s["action"].copy()  # (chunk_len, 7)
        action_chunk[:, :-1] = (action_chunk[:, :-1] - self.norm_mean) / self.norm_std
        action_str = self.action_tokenizer(action_chunk)

        # ── Prompt construction: turn-by-turn (official approach) ───────────
        prompt_builder = self.prompt_builder_fn("openvla")
        instruction = s["instruction"]

        human_msg = prompt_builder.add_turn(
            "human", f"What action should the robot take to {instruction}?"
        )
        human_ids = self.tokenizer(human_msg, add_special_tokens=True).input_ids

        gpt_msg = prompt_builder.add_turn("gpt", action_str)
        gpt_msg = gpt_msg + prompt_builder.eos
        gpt_ids = self.tokenizer(gpt_msg, add_special_tokens=False).input_ids

        input_ids = torch.tensor(human_ids + gpt_ids, dtype=torch.long)

        # Train only on action-token positions (exclude GPT wrapper / EOS tokens).
        action_lo = self.action_tokenizer.action_token_begin_idx
        action_hi = self.action_tokenizer.action_token_end_idx
        gpt_labels = [
            tid if (action_lo < tid < action_hi) else IGNORE_INDEX
            for tid in gpt_ids
        ]
        labels = torch.tensor([IGNORE_INDEX] * len(human_ids) + gpt_labels, dtype=torch.long)

        return {
            "input_ids":    input_ids,
            "labels":       labels,
            "pixel_values": pixel_values,
            "dataset_name": "my_wrist_data",
        }


# ---------------------------------------------------------------------------
# Train / Val split by episode
# ---------------------------------------------------------------------------

def split_by_episode(dataset: PklWristDataset, val_ratio: float = 0.2, seed: int = 42):
    """Split dataset indices into train/val by episode (no data leakage)."""
    ep_indices = sorted(set(s["ep_idx"] for s in dataset.samples))
    n_val = max(1, int(len(ep_indices) * val_ratio))

    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(ep_indices), generator=rng).tolist()
    val_eps = set(ep_indices[p] for p in perm[:n_val])

    train_idx, val_idx = [], []
    for i, s in enumerate(dataset.samples):
        if s["ep_idx"] in val_eps:
            val_idx.append(i)
        else:
            train_idx.append(i)

    return train_idx, val_idx, val_eps


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def validate(vlm, val_loader, device, is_main):
    """Run validation and return average loss."""
    vlm.eval()
    total_loss = 0.0
    n_batches = 0

    for batch in val_loader:
        batch = move_batch(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = vlm(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                pixel_values=batch["pixel_values"],
                labels=batch["labels"],
            )
        total_loss += output.loss.item()
        n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)

    # Reduce across ranks if distributed
    if dist.is_initialized():
        t = torch.tensor([total_loss, n_batches], device=device, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        avg_loss = t[0].item() / max(t[1].item(), 1)

    return avg_loss


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    # Model
    p.add_argument("--pretrained_checkpoint",
                   default="minivla-libero90-prismatic/checkpoints/latest-checkpoint.pt",
                   help="Path to MiniVLA .pt checkpoint file")
    p.add_argument("--hf_token", default=".hf_token",
                   help="HuggingFace token file or env var name")
    p.add_argument("--image_sequence_len", type=int, default=2,
                   help="Number of images per step (2 for front+wrist)")
    # Data
    p.add_argument("--data_dir", default="VLA_C2/episodes")
    p.add_argument("--ep_start", type=int, default=0)
    p.add_argument("--ep_end",   type=int, default=59)
    p.add_argument("--chunk_len", type=int, default=8)
    p.add_argument("--val_ratio", type=float, default=0.2,
                   help="Fraction of episodes for validation")
    # Action tokenizer
    p.add_argument("--action_tokenizer", default="wrist_vq_extra_action_tokenizer")
    p.add_argument("--normalizer_path",
                   default="vq/pretrain_vq+mx-my_wrist_data+fach-7+ng-7+nemb-256+nlatent-512/normalizer.json",
                   help="Path to normalizer.json from VQ training")
    # Training
    p.add_argument("--run_dir",            default="runs/vla-wrist-vq")
    p.add_argument("--epochs",             type=int,   default=100)
    p.add_argument("--batch_size",         type=int,   default=8,   help="Per-device")
    p.add_argument("--lr",                 type=float, default=2e-6)
    p.add_argument("--grad_accum_steps",   type=int,   default=1)
    p.add_argument("--save_every_n_epochs", type=int,   default=50)
    p.add_argument("--num_workers",        type=int,   default=4)
    p.add_argument("--weight_decay",       type=float, default=0.01,
                   help="AdamW weight decay for regularization")
    p.add_argument("--early_stop_patience", type=int,  default=0,
                   help="Stop if val_loss does not improve for N epochs (0=disable)")
    p.add_argument("--augment", action="store_true", default=True,
                   help="Enable image augmentation (ColorJitter, RandomAffine)")
    p.add_argument("--idle_threshold", type=float, default=0.2,
                   help="Filter idle samples where max normalized action norm < threshold (0=disable)")
    args = p.parse_args()

    local_rank, rank, world_size = setup_ddp()
    device = f"cuda:{local_rank}"
    is_main = (rank == 0)

    if is_main:
        Path(args.run_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.run_dir) / "checkpoints").mkdir(exist_ok=True)

    # ── HF token ────────────────────────────────────────────────────────────
    hf_token_path = Path(args.hf_token)
    if hf_token_path.exists():
        hf_token = hf_token_path.read_text().strip()
    elif args.hf_token in os.environ:
        hf_token = os.environ[args.hf_token]
    else:
        hf_token = None

    # ── Load VLA ─────────────────────────────────────────────────────────────
    if is_main:
        print(f"[INFO] Loading VLA from {args.pretrained_checkpoint}")
    vlm = load_vla(
        args.pretrained_checkpoint,
        hf_token=hf_token,
        load_for_training=True,
        image_sequence_len=args.image_sequence_len,
    )
    vlm = vlm.to(device)

    if world_size > 1:
        vlm = DDP(vlm, device_ids=[local_rank], find_unused_parameters=True)
    model_ref = vlm.module if world_size > 1 else vlm

    # ── Setup tokenizer / transform / prompt builder ─────────────────────────
    tokenizer        = model_ref.llm_backbone.get_tokenizer()
    image_transform  = model_ref.vision_backbone.get_image_transform()
    prompt_builder_fn = model_ref.llm_backbone.prompt_builder_fn

    # ── Action tokenizer ─────────────────────────────────────────────────────
    action_tokenizer = ACTION_TOKENIZERS[args.action_tokenizer](tokenizer)
    if is_main:
        print(f"[INFO] Action tokenizer: {args.action_tokenizer}")

    # ── Dataset ──────────────────────────────────────────────────────────────
    full_dataset = PklWristDataset(
        data_dir=args.data_dir,
        action_tokenizer=action_tokenizer,
        image_transform=image_transform,
        tokenizer=tokenizer,
        prompt_builder_fn=prompt_builder_fn,
        normalizer_path=args.normalizer_path,
        chunk_len=args.chunk_len,
        ep_start=args.ep_start,
        ep_end=args.ep_end,
        augment=args.augment,
        idle_threshold=args.idle_threshold,
    )

    # ── Train = full dataset, Val = random subset ──────────────────────────
    train_dataset = full_dataset
    n_val = max(1, int(len(full_dataset) * args.val_ratio))
    rng = torch.Generator().manual_seed(42)
    val_idx = torch.randperm(len(full_dataset), generator=rng)[:n_val].tolist()
    val_dataset = Subset(full_dataset, val_idx)

    if is_main:
        n_eps = len(set(s["ep_idx"] for s in full_dataset.samples))
        print(f"[Data] {n_eps} episodes, train={len(train_dataset)}, val={n_val} (random subset)")

    # ── DataLoaders ──────────────────────────────────────────────────────────
    collator = PaddedCollatorForActionPrediction(
        model_max_length=tokenizer.model_max_length,
        pad_token_id=tokenizer.pad_token_id,
        padding_side="right",
    )

    train_sampler = (
        DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
        if world_size > 1 else None
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_sampler = (
        DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
        if world_size > 1 else None
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        sampler=val_sampler,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    # ── Optimizer + Scheduler ────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        [p for p in vlm.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    # ── Training loop ──────────────────────────────────────────────────────────
    global_step = 0
    best_val_loss = float("inf")
    patience_counter = 0
    optimizer.zero_grad()

    for epoch in range(1, args.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        # ── Train ──
        vlm.train()
        pbar = tqdm.tqdm(train_loader, disable=(not is_main), desc=f"Epoch {epoch}/{args.epochs}")
        epoch_loss = 0.0
        epoch_steps = 0

        for step, batch in enumerate(pbar):
            batch = move_batch(batch, device)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = vlm(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    pixel_values=batch["pixel_values"],
                    labels=batch["labels"],
                )

            loss = output.loss / args.grad_accum_steps
            loss.backward()

            if (step + 1) % args.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(vlm.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                raw_loss = loss.item() * args.grad_accum_steps
                epoch_loss += raw_loss
                epoch_steps += 1

                if is_main:
                    pbar.set_postfix({
                        "loss": f"{raw_loss:.6f}",
                        "step": global_step,
                    })

        avg_train_loss = epoch_loss / max(epoch_steps, 1)

        # ── Validate (disable augmentation) ──
        full_dataset.augment = False
        val_loss = validate(vlm, val_loader, device, is_main)
        full_dataset.augment = args.augment

        # ── LR scheduler step ──
        scheduler.step()

        if is_main:
            cur_lr = optimizer.param_groups[0]["lr"]
            print(f"\n[Epoch {epoch}] train_loss={avg_train_loss:.6f}  "
                  f"val_loss={val_loss:.6f}  lr={cur_lr:.2e}  step={global_step}")

            ckpt_dir = Path(args.run_dir) / "checkpoints"

            # Always overwrite latest
            torch.save(model_ref.state_dict(), ckpt_dir / "latest.pt")

            # Overwrite best if val improved
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model_ref.state_dict(), ckpt_dir / "best.pt")
                print(f"[BEST]  best.pt  (val_loss={best_val_loss:.6f})")
            else:
                patience_counter += 1

        # ── Early stopping (broadcast decision to all ranks) ──
        if args.early_stop_patience > 0:
            if dist.is_initialized():
                stop_flag = torch.tensor([patience_counter >= args.early_stop_patience],
                                         device=device, dtype=torch.int32)
                dist.broadcast(stop_flag, src=0)
                should_stop = stop_flag.item()
            else:
                should_stop = patience_counter >= args.early_stop_patience
            if should_stop:
                if is_main:
                    print(f"[EARLY STOP] No val improvement for {args.early_stop_patience} epochs. Stopping.")
                break

    if is_main:
        print(f"[DONE] best val_loss={best_val_loss:.6f}  →  {args.run_dir}/checkpoints/best.pt")

    cleanup_ddp()


if __name__ == "__main__":
    main()
