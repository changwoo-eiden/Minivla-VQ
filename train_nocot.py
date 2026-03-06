#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VLA Non-CoT DDP 학습 스크립트
Frozen VLA + LoRA, LLM이 직접 VQ-VAE action token 예측

실행 방법:
  CUDA_VISIBLE_DEVICES=0,1,2 torchrun --nproc_per_node=3 train_nocot.py --epochs 50 --batch-size 4

단일 GPU:
  python train_nocot.py --epochs 50 --batch-size 4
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


from vla_nocot_model import VLANoCotModel, NoCotConfig
from prepare_nocot_dataset import VLAActionOnlyDataset


# ============================================================
# DDP Utilities
# ============================================================

def setup_ddp():
    """DDP 초기화"""
    if not dist.is_available():
        raise RuntimeError("torch.distributed not available")

    if not dist.is_initialized():
        from datetime import timedelta
        timeout = timedelta(minutes=60)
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

class NoCotTrainer:
    """VLA Non-CoT DDP 트레이너"""

    def __init__(self, config, local_rank=0):
        self.config = config
        self.local_rank = local_rank
        self.device = torch.device(f"cuda:{local_rank}")
        self.distributed = is_ddp()
        self.rank = dist.get_rank() if self.distributed else 0
        self.world_size = dist.get_world_size() if self.distributed else 1

        print_main(f"Using {self.world_size} GPU(s), device: cuda:{local_rank}")

        # ── 모델 초기화 ──
        self.model = VLANoCotModel(config).to(self.device)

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

        # ── 옵티마이저 (LoRA + lm_head + input embeddings) ──
        trainable = self.base_model.get_trainable_param_groups()
        lora_params = trainable["lora"]
        lm_head_params = trainable["lm_head"]
        input_embedding_params = trainable["input_embeddings"]
        other_params = trainable["other"]

        print_main(f"LoRA parameters: {sum(p.numel() for p in lora_params):,}")
        print_main(f"LM head parameters: {sum(p.numel() for p in lm_head_params):,}")
        print_main(
            "Input embedding parameters: "
            f"{sum(p.numel() for p in input_embedding_params):,}"
        )
        if other_params:
            print_main(
                f"Other trainable parameters: {sum(p.numel() for p in other_params):,}"
            )

        param_groups = []
        self.param_group_names = []
        self.param_group_target_lrs = []

        def _add_group(name, params, lr, weight_decay=0.01):
            if not params:
                return
            param_groups.append({'params': params, 'lr': lr, 'weight_decay': weight_decay})
            self.param_group_names.append(name)
            self.param_group_target_lrs.append(lr)

        _add_group("lora", lora_params, 5e-6)
        _add_group("lm_head", lm_head_params, 1e-5)
        _add_group("input_embeddings", input_embedding_params, 5e-6)
        _add_group("other", other_params, 5e-6)

        if not param_groups:
            raise RuntimeError("No trainable parameters found for optimizer")

        self.optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

        # ── 스케줄러 ──
        num_training_steps = 100000
        num_warmup_steps = 500
        self.scheduler = get_scheduler(
            "cosine", self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )
        self.num_training_steps = num_training_steps
        print_main(f"Scheduler: warmup {num_warmup_steps}, total {num_training_steps} steps")

        # ── 체크포인트 ──
        self.checkpoint_dir = config.checkpoint_dir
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
        self.loss_history = []

    def _current_lr_log(self):
        """현재 optimizer lr 로그 문자열"""
        parts = []
        for i, pg in enumerate(self.optimizer.param_groups):
            name = self.param_group_names[i] if i < len(self.param_group_names) else f"group{i}"
            parts.append(f"{name}:{pg['lr']:.1e}")
        actual_lrs = [pg['lr'] for pg in self.optimizer.param_groups]
        avg_lr = sum(actual_lrs) / len(actual_lrs)
        return avg_lr, ", ".join(parts)

    # ────────────────────────────────────────────────────────
    # Training
    # ────────────────────────────────────────────────────────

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
        accumulation_steps = 4

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}") if is_main() else train_loader

        for batch_idx, batch in enumerate(pbar):
            try:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                pixel_values_front = self._move_pixel_values(
                    batch.get('pixel_values_front')
                )
                pixel_values_gripper = self._move_pixel_values(
                    batch.get('pixel_values_gripper')
                )

                # 토큰 범위 검증
                vocab_size = len(self.tokenizer)
                mx = input_ids.max().item()
                mn = input_ids.min().item()
                if mn < 0:
                    raise ValueError(
                        f"[Rank {self.rank}] input_ids NEGATIVE: min={mn}, "
                        f"batch_idx={batch_idx}"
                    )
                if mx >= vocab_size:
                    raise ValueError(
                        f"[Rank {self.rank}] input_ids OUT OF RANGE: max={mx}, "
                        f"vocab_size={vocab_size}, batch_idx={batch_idx}"
                    )

                # labels 검사 (-100 제외, 범위: 0~255)
                num_action_classes = self.config.num_action_classes
                valid_mask = (labels != -100)
                if valid_mask.any():
                    lmx = labels[valid_mask].max().item()
                    lmn = labels[valid_mask].min().item()
                    if lmn < 0 or lmx >= num_action_classes:
                        print(f"  [Rank {self.rank}] labels range issue: "
                              f"min={lmn}, max={lmx}, num_classes={num_action_classes}. Clamping.")
                        labels = torch.where(
                            labels == -100, labels,
                            torch.clamp(labels, min=0, max=num_action_classes - 1)
                        )

                # 순전파
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    pixel_values_front=pixel_values_front,
                    pixel_values_gripper=pixel_values_gripper,
                )

                loss = outputs['loss'] / accumulation_steps

                # Gradient accumulation: intermediate steps defer allreduce via no_sync()
                is_last_accum = (batch_idx + 1) % accumulation_steps == 0
                if self.distributed and not is_last_accum:
                    with self.model.no_sync():
                        loss.backward()
                else:
                    loss.backward()

                # Gradient accumulation
                if is_last_accum:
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

                if is_main():
                    # 실제 optimizer LR 출력 (scheduler.get_last_lr()은 강제 변경 반영 안됨)
                    avg_lr, lr_detail = self._current_lr_log()
                    print(
                        f"  [step {self.global_step}] loss={raw_loss:.4f}  "
                        f"lr={avg_lr:.6f} ({lr_detail})"
                    )
                    if isinstance(pbar, tqdm):
                        pbar.set_postfix({
                            'loss': f"{raw_loss:.4f}",
                            'step': self.global_step,
                            'lr': f"{avg_lr:.1e}"
                        })

                    self.loss_history.append({
                        'step': self.global_step,
                        'epoch': epoch,
                        'loss': raw_loss,
                        'lr': avg_lr
                    })

            except Exception as e:
                print(f"  [Rank {self.rank}] Error at batch {batch_idx}: {e}")
                import traceback
                traceback.print_exc()
                # DDP에서는 continue 금지: backward가 실행된 rank만 allreduce 대기하다 timeout.
                # 예외 발생 시 모든 rank가 동시에 종료하도록 raise.
                raise

        avg_loss = total_loss / max(num_batches, 1)

        if self.distributed:
            loss_tensor = torch.tensor(avg_loss, device=self.device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
            avg_loss = loss_tensor.item()

        return avg_loss

    # ────────────────────────────────────────────────────────
    # Validation
    # ────────────────────────────────────────────────────────

    def _indices_to_vqvae_token_ids(self, action_indices):
        """action class indices (0~255) → 원본 VQ-VAE codes → VQVAEActionDecoder용 token IDs"""
        VQ_VAE_TOKEN_START = 151681
        vqvae_lookup = self.base_model._vqvae_code_lookup.to(action_indices.device)
        vq_codes = vqvae_lookup[action_indices]
        return vq_codes + VQ_VAE_TOKEN_START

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
        """검증 (모든 rank에서 수행, rank 0만 상세 출력)"""
        self.base_model.eval()
        total_loss = 0.0
        num_batches = 0
        display_samples = []
        total_action_l1 = 0.0
        action_l1_count = 0
        parse_fail_count = 0
        total_samples = 0

        pbar = tqdm(val_loader, desc="Validation") if is_main() else val_loader
        for batch in pbar:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            pixel_values_front = self._move_pixel_values(
                batch.get('pixel_values_front')
            )
            pixel_values_gripper = self._move_pixel_values(
                batch.get('pixel_values_gripper')
            )

            outputs = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                pixel_values_front=pixel_values_front,
                pixel_values_gripper=pixel_values_gripper,
            )

            total_loss += outputs['loss'].item()
            num_batches += 1

            # L1 metric 계산 (lm_head action-256 logits 방식)
            if is_main() and self.vqvae_decoder is not None and dataset is not None:
                try:
                    action_logits = outputs['action_logits']   # [B, total_seq, 256]
                    fused_labels = outputs['fused_labels']     # [B, total_seq]

                    # Causal shift: logits[t] → predicts labels[t+1]
                    shift_logits = action_logits[:, :-1, :]   # [B, T-1, 256]
                    shift_labels = fused_labels[:, 1:]        # [B, T-1]

                    for i in range(input_ids.size(0)):
                        total_samples += 1
                        # action 위치: shift_labels에서 -100이 아닌 위치
                        action_mask = (shift_labels[i] != -100)
                        if action_mask.sum().item() != 8:
                            parse_fail_count += 1
                            continue

                        # argmax → predicted indices (0~255)
                        pred_indices = shift_logits[i][action_mask].argmax(dim=-1)  # [8]

                        # index → VQ-VAE token ID → VQVAEActionDecoder
                        token_ids = self._indices_to_vqvae_token_ids(pred_indices)
                        decoded_actions = self.vqvae_decoder.decode_tokens_to_actions(
                            token_ids.unsqueeze(0)  # [1, 8]
                        )
                        pred_action = decoded_actions[0, 0, :]
                        gt_action = self._get_ground_truth_actions(
                            batch, dataset, [i]
                        )[0]

                        action_l1 = torch.abs(
                            pred_action - gt_action
                        ).mean().item()
                        total_action_l1 += action_l1
                        action_l1_count += 1

                        # pred_indices → 원본 VQ-VAE codes (디스플레이용)
                        vqvae_lookup = self.base_model._vqvae_code_lookup.to(pred_indices.device)
                        pred_vq_codes = vqvae_lookup[pred_indices]

                        if len(display_samples) < 3:
                            display_samples.append({
                                'episode': batch['episode'][i],
                                'step_id': batch['step_id'][i],
                                'pred_codes': pred_vq_codes.cpu().tolist(),
                                'pred_action': pred_action.cpu().tolist(),
                                'gt_action': gt_action.cpu().tolist(),
                                'action_l1': action_l1,
                            })
                except Exception as e:
                    print(f"Action L1 error: {e}")

        local_avg_loss = total_loss / max(num_batches, 1)
        avg_loss = local_avg_loss
        if self.distributed:
            loss_tensor = torch.tensor([total_loss, num_batches], device=self.device, dtype=torch.float64)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            global_total_loss = loss_tensor[0].item()
            global_num_batches = max(int(loss_tensor[1].item()), 1)
            avg_loss = global_total_loss / global_num_batches

        avg_action_l1 = (
            total_action_l1 / action_l1_count if action_l1_count > 0 else 0.0
        )
        parse_rate = (
            (total_samples - parse_fail_count) / total_samples * 100
            if total_samples > 0 else 0.0
        )
        print(f"  Action parse: {total_samples - parse_fail_count}/{total_samples} "
              f"({parse_rate:.1f}%), L1 samples: {action_l1_count}")
        
        return avg_loss, display_samples, avg_action_l1

    # ────────────────────────────────────────────────────────
    # Checkpoint
    # ────────────────────────────────────────────────────────

    def load_checkpoint(self, checkpoint_path):
        """체크포인트 로드 (모든 rank에서 호출)"""
        print_main(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # NOTE:
        # strict=False는 key missing/unexpected만 허용하고, 같은 key의 shape mismatch는 여전히 에러를 냄.
        # tokenizer/vocab이 바뀐 체크포인트 재개를 위해 shape가 맞는 파라미터만 선별 로드한다.
        model_state = self.base_model.state_dict()
        ckpt_state = checkpoint['model_state_dict']
        filtered_state = {}
        skipped_shape_mismatch = []

        for k, v in ckpt_state.items():
            if k in model_state and model_state[k].shape == v.shape:
                filtered_state[k] = v
            elif k in model_state:
                skipped_shape_mismatch.append(
                    (k, tuple(v.shape), tuple(model_state[k].shape))
                )

        missing_keys, unexpected_keys = self.base_model.load_state_dict(
            filtered_state, strict=False
        )
        if missing_keys:
            print_main(f"  Missing keys while loading: {len(missing_keys)}")
        if unexpected_keys:
            print_main(f"  Unexpected keys while loading: {len(unexpected_keys)}")
        if skipped_shape_mismatch:
            print_main(
                f"  Skipped shape-mismatch keys: {len(skipped_shape_mismatch)}"
            )
            for k, ck_shape, md_shape in skipped_shape_mismatch[:8]:
                print_main(f"    - {k}: ckpt{ck_shape} != model{md_shape}")
        
        # optimizer state 로드
        optimizer_loaded = False
        try:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            optimizer_loaded = True
        except Exception as e:
            print_main(f"  Optimizer state load skipped: {e}")
        
        # 로드 직후 LR 확인 (디버깅)
        print_main("  Before LR update:")
        for i, pg in enumerate(self.optimizer.param_groups):
            print_main(f"    param_group[{i}]: lr={pg['lr']}")
        
        # 새로운 LR 설정으로 강제 덮어쓰기 (이전 LR이 너무 높았을 수 있음)
        for i, param_group in enumerate(self.optimizer.param_groups):
            if i < len(self.param_group_target_lrs):
                param_group['lr'] = self.param_group_target_lrs[i]
            group_name = self.param_group_names[i] if i < len(self.param_group_names) else "other"
            print_main(f"    param_group[{i}] ({group_name}) lr set to: {param_group['lr']}")
                
        # 최종 확인
        print_main("  After LR update:")
        for i, pg in enumerate(self.optimizer.param_groups):
            print_main(f"    param_group[{i}]: lr={pg['lr']}")
            
        # global step 설정
        self.global_step = checkpoint.get('global_step', 0)
            
        # scheduler는 새로 생성 (기존 schedule 무시하고 현재 step부터 새 LR로 시작)
        # 주의: scheduler 생성은 LR 업데이트 후에 해야 함
        if self.scheduler is not None:
            # 새 스케줄러 생성 (현재 step에 맞는 새로운 LR 스케줄)
            from transformers import get_scheduler
            # 남은 training steps 재계산
            remaining_steps = max(1, self.num_training_steps - self.global_step) if hasattr(self, 'num_training_steps') else 50000
            self.scheduler = get_scheduler(
                "cosine", self.optimizer,
                num_warmup_steps=0,  # 이미 warmup 지났으므로 0
                num_training_steps=remaining_steps,
            )
            print_main(f"  Scheduler recreated for remaining {remaining_steps} steps")
            
            print_main("  After scheduler creation:")
            for i, pg in enumerate(self.optimizer.param_groups):
                print_main(f"    param_group[{i}]: lr={pg['lr']}")
                
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        start_epoch = checkpoint.get('epoch', -1) + 1

        if is_main():
            loss_history_path = os.path.join(
                self.checkpoint_dir, 'loss_history.json'
            )
            if os.path.exists(loss_history_path):
                with open(loss_history_path, 'r') as f:
                    self.loss_history = json.load(f)
                print(f"  Loss history loaded: {len(self.loss_history)} entries")

        print_main(
            f"  Checkpoint loaded: epoch={checkpoint.get('epoch', -1)}, "
            f"step={self.global_step}, best_val_loss={self.best_val_loss:.4f}, "
            f"optimizer_loaded={optimizer_loaded}"
        )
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
            path = os.path.join(
                self.checkpoint_dir,
                f'checkpoint_step_{self.global_step}.pt'
            )
            torch.save(checkpoint, path)
            print(f"Checkpoint saved at step {self.global_step}")

        # Best 저장
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            torch.save(
                checkpoint,
                os.path.join(self.checkpoint_dir, 'best_checkpoint.pt')
            )
            print(f"New best model: val_loss={val_loss:.4f}")

        # Latest 저장
        torch.save(
            checkpoint,
            os.path.join(self.checkpoint_dir, 'latest_checkpoint.pt')
        )

    # ────────────────────────────────────────────────────────
    # Main Training Loop
    # ────────────────────────────────────────────────────────

    def train(self, train_loader, val_loader, train_sampler,
              dataset=None, num_epochs=10, resume_from=None):
        """전체 학습 루프"""
        start_epoch = 0

        if resume_from is not None and os.path.exists(resume_from):
            start_epoch = self.load_checkpoint(resume_from)
            print_main(f"  Resuming from epoch {start_epoch}")
        else:
            print_main(f"Starting training from scratch for {num_epochs} epochs "
                       f"on {self.world_size} GPU(s)...")

        for epoch in range(start_epoch, num_epochs):
            print_main(f"\n{'='*60}")
            print_main(f"Epoch {epoch+1}/{num_epochs} | Step: {self.global_step} "
                       f"| Best Val: {self.best_val_loss:.4f}")
            print_main('='*60)

            # ── 학습 ──
            train_loss = self.train_epoch(train_loader, train_sampler, epoch)

            # ── 검증 + 저장 ──
            if self.distributed:
                dist.barrier()

            try:
                # IMPORTANT: validate() must be called on all ranks.
                # non-main ranks return early inside validate() after barrier sync.
                val_loss, samples, avg_action_l1 = self.validate(
                    val_loader, dataset
                )

                if is_main():
                    self.save_checkpoint(epoch, train_loss, val_loss)

                    # Loss history 저장
                    loss_history_path = os.path.join(
                        self.checkpoint_dir, 'loss_history.json'
                    )
                    with open(loss_history_path, 'w') as f:
                        json.dump(self.loss_history, f, indent=2)

                    print(f"\nEpoch {epoch+1} Results:")
                    print(f"  Train Loss: {train_loss:.4f}")
                    print(f"  Val Loss:   {val_loss:.4f}")
                    if avg_action_l1 > 0:
                        print(f"  Avg Action L1: {avg_action_l1:.6f}")

                    for i, s in enumerate(samples):
                        print(f"\n  Sample {i+1}: {s['episode']} Step {s['step_id']}")
                        print(f"    Pred Codes:  {s['pred_codes']}")
                        print(f"    Pred Action: "
                              f"{[f'{x:.4f}' for x in s['pred_action']]}")
                        print(f"    GT Action:   "
                              f"{[f'{x:.4f}' for x in s['gt_action']]}")
                        print(f"    L1: {s['action_l1']:.6f}")
            except Exception as e:
                print(f"  [Rank {self.rank}] Validation error: {e}")
                import traceback
                traceback.print_exc()
                raise

            if self.distributed:
                dist.barrier()

        print_main(f"\nTraining completed! Best val_loss: {self.best_val_loss:.4f}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='VLA Non-CoT DDP Training')
    parser.add_argument('--debug', action='store_true',
                        help='Debug mode: 1 episode only')
    parser.add_argument('--max-files', type=int, default=None,
                        help='Max episode files to load')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Per-GPU batch size')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint path')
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
    config = NoCotConfig()

    # ── Trainer ──
    print_main("Initializing trainer (PrismaticVLM + LoRA, No CoT)...")
    trainer = NoCotTrainer(config, local_rank=local_rank)

    # ── 데이터 ──
    image_transform = trainer.base_model.image_transform
    print_main(f"Image transform: {type(image_transform).__name__}")

    reasoning_data_dir = "/root/minivla_tg/VLA_C2/reasoning_data"
    episodes_dir = "/root/minivla_tg/VLA_C2/episodes"

    print_main("Loading dataset...")
    dataset = VLAActionOnlyDataset(
        reasoning_data_dir,
        episodes_dir=episodes_dir,
        tokenizer=trainer.base_model.tokenizer,
        image_transform=image_transform,
        max_files=max_files,
        code_mapping_path=config.code_mapping_path,
    )
    print_main(f"Dataset: {len(dataset)} samples")

    # ── Train / Val 분할 (에피소드 단위 — data leakage 방지) ──
    all_episodes = sorted(set(s['episode'] for s in dataset.data_samples))
    rng = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(all_episodes), generator=rng).tolist()
    train_ep_count = int(len(all_episodes) * 0.8)
    train_episodes = set(all_episodes[perm[i]] for i in range(train_ep_count))

    train_indices = [i for i, s in enumerate(dataset.data_samples) if s['episode'] in train_episodes]
    val_indices = [i for i, s in enumerate(dataset.data_samples) if s['episode'] not in train_episodes]

    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    print_main(f"Episodes: {len(all_episodes)} total, {train_ep_count} train, "
               f"{len(all_episodes) - train_ep_count} val")
    print_main(f"Samples: Train={len(train_dataset)}, Val={len(val_dataset)}")

    # ── collate_fn ──
    def collate_fn(batch):
        episode = [item['episode'] for item in batch]
        step_id = [item['step_id'] for item in batch]
        input_ids = torch.stack([item['input_ids'] for item in batch])
        attention_mask = torch.stack([item['attention_mask'] for item in batch])
        labels = torch.stack([item['labels'] for item in batch])
        instruction = [item['instruction'] for item in batch]

        def _stack_pixel_values(pv_list):
            if all(pv is not None for pv in pv_list):
                if isinstance(pv_list[0], dict):
                    return {
                        k: torch.stack([pv[k] for pv in pv_list])
                        for k in pv_list[0].keys()
                    }
                else:
                    return torch.stack(pv_list)
            return None

        pixel_values_front = _stack_pixel_values(
            [item['pixel_values_front'] for item in batch]
        )
        pixel_values_gripper = _stack_pixel_values(
            [item['pixel_values_gripper'] for item in batch]
        )

        return {
            'episode': episode,
            'step_id': step_id,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'instruction': instruction,
            'pixel_values_front': pixel_values_front,
            'pixel_values_gripper': pixel_values_gripper,
        }

    # ── DataLoader ──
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

    # val_loader는 모든 rank에서 생성 (validation collectives timeout 방지)
    if distributed:
        val_sampler = DistributedSampler(
            val_dataset, num_replicas=world_size, rank=rank, shuffle=False
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            sampler=val_sampler,
            num_workers=0,
            pin_memory=True,
            collate_fn=collate_fn,
        )
    else:
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
            collate_fn=collate_fn,
        )
    print_main(f"Val batches/GPU: {len(val_loader)}")

    eff_batch = args.batch_size * world_size * 2
    print_main(f"Per-GPU batch: {args.batch_size}, Effective batch: {eff_batch}")
    print_main(f"Train batches/GPU: {len(train_loader)}")

    # ── 학습 시작 ──
    trainer.train(
        train_loader, val_loader, train_sampler,
        dataset=dataset, num_epochs=args.epochs,
        resume_from=args.resume,
    )


if __name__ == "__main__":
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank == 0:
        os.makedirs("/root/minivla_tg/logs", exist_ok=True)
        log_path = (
            f"/root/minivla_tg/logs/train_nocot_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )
        sys.stdout = TeeLogger(log_path)
        print(f"Logging to {log_path}")

    distributed = "LOCAL_RANK" in os.environ
    try:
        main()
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()
