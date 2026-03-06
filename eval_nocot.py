#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VLA Non-CoT 모델 평가 스크립트
체크포인트를 로드하여 validation 데이터셋에서 평가

평가 항목:
  1) Validation CE loss (teacher-forcing)
  2) Action L1/MSE (teacher-forcing argmax → VQ-VAE decode)
  3) Autoregressive generation → VQ-VAE decode → Action L1/MSE
  4) 차원별 MAE (x, y, z, roll, pitch, yaw, gripper)

실행 방법:
  python eval_nocot.py
  python eval_nocot.py --checkpoint /path/to/checkpoint.pt
  python eval_nocot.py --debug          # 1 에피소드, 1 배치
  python eval_nocot.py --num-samples 100
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from datetime import datetime

from vla_nocot_model import VLANoCotModel, NoCotConfig
from prepare_nocot_dataset import VLAActionOnlyDataset


class NoCotEvaluator:
    """VLA Non-CoT 모델 평가기"""

    def __init__(self, checkpoint_path, config=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Config
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if config is None:
            config = NoCotConfig()
            if 'config' in checkpoint:
                for key, value in checkpoint['config'].items():
                    if hasattr(config, key):
                        setattr(config, key, value)
        self.config = config

        # 모델 초기화
        print(f"Loading model...")
        self.model = VLANoCotModel(config).to(self.device)

        # 체크포인트 로드 (shape mismatch 허용)
        model_state = self.model.state_dict()
        ckpt_state = checkpoint['model_state_dict']
        filtered_state = {}
        skipped = []
        for k, v in ckpt_state.items():
            if k in model_state and model_state[k].shape == v.shape:
                filtered_state[k] = v
            elif k in model_state:
                skipped.append((k, tuple(v.shape), tuple(model_state[k].shape)))

        missing, unexpected = self.model.load_state_dict(filtered_state, strict=False)
        if missing:
            print(f"  Missing keys: {len(missing)}")
        if skipped:
            print(f"  Shape-mismatch keys skipped: {len(skipped)}")
            for k, cs, ms in skipped[:5]:
                print(f"    {k}: ckpt{cs} != model{ms}")

        self.model.eval()
        self.tokenizer = self.model.tokenizer
        self.image_transform = self.model.image_transform

        epoch = checkpoint.get('epoch', 'N/A')
        step = checkpoint.get('global_step', 'N/A')
        best_val = checkpoint.get('best_val_loss', float('inf'))
        print(f"  Loaded: epoch={epoch}, step={step}, best_val_loss={best_val:.4f}")

        # VQ-VAE Action Decoder
        self.vqvae_decoder = None
        try:
            from vqvae_action_decoder import VQVAEActionDecoder
            self.vqvae_decoder = VQVAEActionDecoder(
                vqvae_checkpoint_path="/root/minivla_tg/vla-scripts/vqvae_ckpts_final_0116/vqvae_final.pt",
                normalizer_path="/root/minivla_tg/vla-scripts/vqvae_ckpts_final_0116/normalizer.json",
                device=self.device
            )
            print("  VQ-VAE Action Decoder initialized")
        except Exception as e:
            print(f"  VQ-VAE decoder init failed: {e}")

    def _indices_to_vqvae_token_ids(self, action_indices):
        """action class indices (0~255) -> VQ-VAE token IDs for decoder"""
        VQ_VAE_TOKEN_START = 151681
        vqvae_lookup = self.model._vqvae_code_lookup.to(action_indices.device)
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

    def _move_pixel_values(self, pv):
        if pv is None:
            return None
        if isinstance(pv, dict):
            return {k: v.to(self.device) for k, v in pv.items()}
        return pv.to(self.device)

    @torch.no_grad()
    def evaluate(self, val_loader, dataset, num_samples=50, debug_mode=False):
        """
        전체 평가 수행

        Returns:
            results dict with keys:
              - avg_loss: CE loss (teacher-forcing)
              - tf_action_l1, tf_action_mse: teacher-forcing action metrics
              - ar_action_l1, ar_action_mse: autoregressive action metrics
              - tf_mae_per_dim, ar_mae_per_dim: 차원별 MAE
              - samples: 상세 샘플 리스트
        """
        print("\n" + "=" * 80)
        print("Starting Non-CoT Evaluation" +
              (" (DEBUG - 1 batch)" if debug_mode else ""))
        print("=" * 80)

        total_loss = 0.0
        num_batches = 0
        samples_collected = []

        # Teacher-forcing metrics
        tf_l1_list = []
        tf_mse_list = []
        tf_mae_per_dim = [[] for _ in range(7)]

        # Autoregressive metrics
        ar_l1_list = []
        ar_mse_list = []
        ar_mae_per_dim = [[] for _ in range(7)]

        total_action_positions = 0
        correct_action_positions = 0

        for batch_idx, batch in enumerate(tqdm(val_loader, desc="Evaluating",
                                                disable=debug_mode)):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            pixel_values_front = self._move_pixel_values(
                batch.get('pixel_values_front'))
            pixel_values_gripper = self._move_pixel_values(
                batch.get('pixel_values_gripper'))

            # ── 1) Teacher-forcing forward ──
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                pixel_values_front=pixel_values_front,
                pixel_values_gripper=pixel_values_gripper,
            )
            total_loss += outputs['loss'].item()
            num_batches += 1

            action_logits = outputs['action_logits']   # [B, total_seq, 256]
            fused_labels = outputs['fused_labels']      # [B, total_seq]

            # Causal shift
            shift_logits = action_logits[:, :-1, :]
            shift_labels = fused_labels[:, 1:]

            # ── 2) Per-sample teacher-forcing decode + autoregressive ──
            for i in range(input_ids.size(0)):
                if len(samples_collected) >= num_samples and not debug_mode:
                    continue

                # Teacher-forcing: action 위치에서 argmax
                action_mask = (shift_labels[i] != -100)
                num_action = action_mask.sum().item()
                if num_action != 8:
                    continue

                pred_indices_tf = shift_logits[i][action_mask].argmax(dim=-1)  # [8]
                gt_indices = shift_labels[i][action_mask]  # [8]

                # Token accuracy
                total_action_positions += 8
                correct_action_positions += (pred_indices_tf == gt_indices).sum().item()

                # VQ-VAE decode (teacher-forcing)
                if self.vqvae_decoder is not None:
                    gt_action = self._get_ground_truth_actions(
                        batch, dataset, [i])[0]

                    # Teacher-forcing decode
                    tf_token_ids = self._indices_to_vqvae_token_ids(pred_indices_tf)
                    tf_decoded = self.vqvae_decoder.decode_tokens_to_actions(
                        tf_token_ids.unsqueeze(0))  # [1, 8, 7]
                    tf_pred = tf_decoded[0, 0, :]  # [7]

                    tf_l1 = torch.abs(tf_pred - gt_action).mean().item()
                    tf_mse = ((tf_pred - gt_action) ** 2).mean().item()
                    tf_l1_list.append(tf_l1)
                    tf_mse_list.append(tf_mse)
                    for d in range(7):
                        tf_mae_per_dim[d].append(
                            torch.abs(tf_pred[d] - gt_action[d]).item())

                    # Autoregressive generation
                    ar_vq_codes = self.model.generate_action(
                        input_ids[i:i+1],
                        attention_mask[i:i+1],
                        pixel_values_front=self._slice_pv(pixel_values_front, i),
                        pixel_values_gripper=self._slice_pv(pixel_values_gripper, i),
                        num_action_tokens=8,
                    )  # [1, 8] VQ codes (0~1023)

                    VQ_VAE_TOKEN_START = 151681
                    ar_token_ids = ar_vq_codes + VQ_VAE_TOKEN_START  # [1, 8]
                    ar_decoded = self.vqvae_decoder.decode_tokens_to_actions(
                        ar_token_ids)  # [1, 8, 7]
                    ar_pred = ar_decoded[0, 0, :]  # [7]

                    ar_l1 = torch.abs(ar_pred - gt_action).mean().item()
                    ar_mse = ((ar_pred - gt_action) ** 2).mean().item()
                    ar_l1_list.append(ar_l1)
                    ar_mse_list.append(ar_mse)
                    for d in range(7):
                        ar_mae_per_dim[d].append(
                            torch.abs(ar_pred[d] - gt_action[d]).item())

                    # 샘플 저장
                    if len(samples_collected) < num_samples:
                        vqvae_lookup = self.model._vqvae_code_lookup.to(
                            pred_indices_tf.device)
                        samples_collected.append({
                            'episode': batch['episode'][i],
                            'step_id': batch['step_id'][i],
                            'gt_indices': gt_indices.cpu().tolist(),
                            'tf_pred_indices': pred_indices_tf.cpu().tolist(),
                            'tf_pred_vq_codes': vqvae_lookup[pred_indices_tf].cpu().tolist(),
                            'tf_pred_action': tf_pred.cpu().tolist(),
                            'ar_pred_vq_codes': ar_vq_codes[0].cpu().tolist(),
                            'ar_pred_action': ar_pred.cpu().tolist(),
                            'gt_action': gt_action.cpu().tolist(),
                            'tf_l1': tf_l1,
                            'tf_mse': tf_mse,
                            'ar_l1': ar_l1,
                            'ar_mse': ar_mse,
                        })

            if debug_mode:
                print(f"  DEBUG: Processed first batch, stopping.")
                break

            if len(samples_collected) >= num_samples:
                print(f"  Reached {num_samples} samples, stopping.")
                break

        # 집계
        avg_loss = total_loss / max(num_batches, 1)
        token_acc = (correct_action_positions / max(total_action_positions, 1)
                     * 100)

        dim_names = ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper']

        results = {
            'avg_loss': avg_loss,
            'token_accuracy': token_acc,
            'total_action_positions': total_action_positions,
            'num_samples_evaluated': len(tf_l1_list),
            # Teacher-forcing
            'tf_action_l1': float(np.mean(tf_l1_list)) if tf_l1_list else 0.0,
            'tf_action_mse': float(np.mean(tf_mse_list)) if tf_mse_list else 0.0,
            'tf_mae_per_dim': {
                dim_names[d]: float(np.mean(tf_mae_per_dim[d]))
                if tf_mae_per_dim[d] else 0.0
                for d in range(7)
            },
            # Autoregressive
            'ar_action_l1': float(np.mean(ar_l1_list)) if ar_l1_list else 0.0,
            'ar_action_mse': float(np.mean(ar_mse_list)) if ar_mse_list else 0.0,
            'ar_mae_per_dim': {
                dim_names[d]: float(np.mean(ar_mae_per_dim[d]))
                if ar_mae_per_dim[d] else 0.0
                for d in range(7)
            },
            'samples': samples_collected,
        }
        return results

    def _slice_pv(self, pv, idx):
        """pixel_values에서 단일 샘플 슬라이스"""
        if pv is None:
            return None
        if isinstance(pv, dict):
            return {k: v[idx:idx+1] for k, v in pv.items()}
        return pv[idx:idx+1]

    def print_results(self, results):
        """평가 결과 출력"""
        print("\n" + "=" * 80)
        print("Evaluation Results")
        print("=" * 80)

        print(f"\n  Val CE Loss:      {results['avg_loss']:.4f}")
        print(f"  Token Accuracy:   {results['token_accuracy']:.2f}% "
              f"({results['total_action_positions']} positions)")
        print(f"  Samples evaluated: {results['num_samples_evaluated']}")

        print(f"\n  [Teacher-Forcing]")
        print(f"    Avg L1:  {results['tf_action_l1']:.6f}")
        print(f"    Avg MSE: {results['tf_action_mse']:.6f}")
        print(f"    MAE per dim:")
        for dim, mae in results['tf_mae_per_dim'].items():
            print(f"      {dim:8s}: {mae:.6f}")

        print(f"\n  [Autoregressive]")
        print(f"    Avg L1:  {results['ar_action_l1']:.6f}")
        print(f"    Avg MSE: {results['ar_action_mse']:.6f}")
        print(f"    MAE per dim:")
        for dim, mae in results['ar_mae_per_dim'].items():
            print(f"      {dim:8s}: {mae:.6f}")

        # 샘플 출력
        print(f"\n  Sample Outputs (first 5):")
        for i, s in enumerate(results['samples'][:5]):
            print(f"\n  {'─' * 70}")
            print(f"  Sample {i+1}: {s['episode']} Step {s['step_id']}")
            print(f"    GT indices:     {s['gt_indices']}")
            print(f"    TF pred idx:    {s['tf_pred_indices']}")
            print(f"    TF pred codes:  {s['tf_pred_vq_codes']}")
            print(f"    TF pred action: {[f'{x:.4f}' for x in s['tf_pred_action']]}")
            print(f"    AR pred codes:  {s['ar_pred_vq_codes']}")
            print(f"    AR pred action: {[f'{x:.4f}' for x in s['ar_pred_action']]}")
            print(f"    GT action:      {[f'{x:.4f}' for x in s['gt_action']]}")
            print(f"    TF L1: {s['tf_l1']:.6f}  |  AR L1: {s['ar_l1']:.6f}")

    def save_results(self, results, output_path):
        """결과를 JSON 파일로 저장"""
        save_dict = {k: v for k, v in results.items() if k != 'samples'}
        save_dict['samples'] = results['samples'][:20]

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(save_dict, f, indent=2, ensure_ascii=False)
        print(f"\n  Results saved to {output_path}")


def collate_fn(batch):
    """train_nocot.py와 동일한 collate_fn"""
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
        [item['pixel_values_front'] for item in batch])
    pixel_values_gripper = _stack_pixel_values(
        [item['pixel_values_gripper'] for item in batch])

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


def main():
    parser = argparse.ArgumentParser(description='VLA Non-CoT Evaluation')
    parser.add_argument('--checkpoint', type=str,
                        default="/root/minivla_tg/checkpoints/vla_nocot/best_checkpoint.pt",
                        help='Checkpoint path')
    parser.add_argument('--debug', action='store_true',
                        help='Debug mode: 1 episode, 1 batch')
    parser.add_argument('--max-files', type=int, default=None,
                        help='Max episode files to load')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--num-samples', type=int, default=50,
                        help='Max samples to evaluate')
    args = parser.parse_args()

    max_files = 1 if args.debug else args.max_files

    # 데이터 경로
    reasoning_data_dir = "/root/minivla_tg/VLA_C2/reasoning_data"
    episodes_dir = "/root/minivla_tg/VLA_C2/episodes"

    # Evaluator 초기화 (모델 로드)
    evaluator = NoCotEvaluator(args.checkpoint)

    # 데이터셋 로드 (모델의 image_transform 사용)
    config = NoCotConfig()
    print("\nLoading dataset...")
    dataset = VLAActionOnlyDataset(
        reasoning_data_dir,
        episodes_dir=episodes_dir,
        tokenizer=evaluator.tokenizer,
        image_transform=evaluator.image_transform,
        max_files=max_files,
        code_mapping_path=config.code_mapping_path,
    )
    print(f"Dataset: {len(dataset)} samples")

    # Train/Val 분할 (train_nocot.py와 동일한 seed=42)
    total_size = len(dataset)
    train_size = int(total_size * 0.8)
    val_size = total_size - train_size
    generator = torch.Generator().manual_seed(42)
    _, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size], generator=generator
    )
    print(f"Val split: {len(val_dataset)} samples")

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    # 평가 수행
    results = evaluator.evaluate(
        val_loader, dataset,
        num_samples=5 if args.debug else args.num_samples,
        debug_mode=args.debug,
    )

    # 결과 출력
    evaluator.print_results(results)

    # 결과 저장
    if not args.debug:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"/root/minivla_tg/eval_nocot_results_{timestamp}.json"
        evaluator.save_results(results, output_path)

    print("\n" + "=" * 80)
    print("Evaluation Complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
