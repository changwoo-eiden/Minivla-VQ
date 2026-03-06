#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VLA CoT 모델 평가 스크립트
best_checkpoint.pt를 로드하여 validation 데이터셋에서 평가
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
import numpy as np
from datetime import datetime

from vla_cot_model import VLACoTModel, CoTConfig
from prepare_cot_dataset import prepare_dataloaders
from vqvae_action_decoder import VQVAEActionDecoder


class CoTEvaluator:
    """VLA CoT 모델 평가기"""

    def __init__(self, checkpoint_path, config=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # 체크포인트 로드
        print(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Config 로드 (체크포인트에서 가져오거나 새로 생성)
        if config is None:
            if 'config' in checkpoint:
                config_dict = checkpoint['config']
                config = CoTConfig()
                for key, value in config_dict.items():
                    if hasattr(config, key):
                        setattr(config, key, value)
                print(f"✓ Loaded config from checkpoint: vocab_size={config.vocab_size}")
            else:
                config = CoTConfig()

        self.config = config

        # 모델 초기화 및 로드
        self.model = VLACoTModel(config).to(self.device)

        # 모델 초기화 후 vocab_size 강제 동기화 (checkpoint 우선)
        if 'config' in checkpoint and 'vocab_size' in checkpoint['config']:
            checkpoint_vocab_size = checkpoint['config']['vocab_size']
            current_vocab_size = len(self.model.tokenizer)
            if current_vocab_size != checkpoint_vocab_size:
                print(f"⚠️  Vocab size mismatch: checkpoint={checkpoint_vocab_size}, current={current_vocab_size}")
                print(f"   This is expected - model will handle it internally")

        # Vocab size 불일치 허용 (strict=False)
        try:
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            print("⚠️  Loaded with strict=False due to vocab size mismatch")
        except Exception as e:
            print(f"❌ Failed to load checkpoint: {e}")
            raise

        self.model.eval()

        print(f"✓ Model loaded from epoch {checkpoint.get('epoch', 'N/A')}, step {checkpoint.get('global_step', 'N/A')}")
        print(f"✓ Best val loss: {checkpoint.get('best_val_loss', 'N/A'):.4f}")

        # VQ-VAE Action Decoder 초기화
        try:
            self.vqvae_decoder = VQVAEActionDecoder(
                vqvae_checkpoint_path="/root/minivla_tg/vla-scripts/vqvae_ckpts_final_0116/vqvae_final.pt",
                normalizer_path="/root/minivla_tg/vla-scripts/vqvae_ckpts_final_0116/normalizer.json",
                device=self.device
            )
            print("✓ VQ-VAE Action Decoder initialized")
        except Exception as e:
            print(f"⚠️  VQ-VAE decoder initialization failed: {e}")
            self.vqvae_decoder = None

    def _safe_decode(self, token_ids, skip_special_tokens=False):
        """vocab size를 벗어나는 토큰을 제거하고 안전하게 디코딩"""
        # NOTE: tokenizer.vocab_size는 base vocab만, len(tokenizer)는 추가 토큰 포함
        vocab_size = len(self.model.tokenizer)
        valid_mask = (token_ids >= 0) & (token_ids < vocab_size)
        clean_tokens = token_ids[valid_mask]
        if len(clean_tokens) == 0:
            return ""
        return self.model.tokenizer.decode(clean_tokens, skip_special_tokens=skip_special_tokens)

    def _parse_action_tokens(self, generated_text, tokenizer):
        """
        생성된 텍스트에서 action 토큰 ID를 추출

        Args:
            generated_text: "...<action><vqvae_603><vqvae_584>...</action>..."
            tokenizer: Qwen tokenizer

        Returns:
            action_token_ids: [8] - 8개 토큰 ID
        """
        import re

        # 1) <action>...</action> 블록 찾기
        m = re.search(r"<action>(.*?)</action>", generated_text, re.DOTALL | re.IGNORECASE)
        if not m:
            return None
        inside = m.group(1)

        # 2) (A) <vqvae_603> 형태 우선 파싱
        vq_codes = [int(x) for x in re.findall(r"<vqvae_(\d+)>", inside)]
        if len(vq_codes) == 8:
            # VQVAE 코드 -> 실제 토큰 id로 바꿔야 하는 경우 (train_cot.py 방식과 일치)
            VQ_VAE_TOKEN_START = 151681
            token_ids = [c + VQ_VAE_TOKEN_START for c in vq_codes]
            return torch.tensor(token_ids, dtype=torch.long)

        # 3) (B) fallback: 숫자 콤마 리스트 (150849,150853,...)
        # inside가 "150849,150853,..." 형태일 때
        try:
            token_ids = [int(t.strip()) for t in inside.strip().split(",")]
            if len(token_ids) == 8:
                return torch.tensor(token_ids, dtype=torch.long)
        except ValueError:
            pass

        return None

    def _get_ground_truth_actions(self, batch, dataset):
        """
        배치의 각 샘플에 대한 ground truth action 로드

        Args:
            batch: DataLoader 배치
            dataset: VLAStepReasoningDataset 인스턴스

        Returns:
            gt_actions: [B, 7] - 첫 번째 step의 ground truth action
        """
        gt_actions = []

        for episode_id, step_id in zip(batch['episode'], batch['step_id']):
            if episode_id not in dataset.episode_data:
                gt_actions.append(torch.zeros(7))
                continue

            episode_steps = dataset.episode_data[episode_id]
            step_idx = int(step_id)

            if step_idx >= len(episode_steps):
                gt_actions.append(torch.zeros(7))
                continue

            # PKL 파일의 action (7-dim)
            action = episode_steps[step_idx]['action']
            gt_actions.append(torch.from_numpy(action).float())

        return torch.stack(gt_actions).to(self.device)

    def evaluate(self, val_loader, dataset, num_samples=50, debug_mode=False):
        """
        전체 평가 수행

        Args:
            val_loader: validation DataLoader
            dataset: VLAStepReasoningDataset 인스턴스
            num_samples: 출력할 생성 샘플 수
            debug_mode: True면 첫 배치만 실행

        Returns:
            results: 평가 결과 딕셔너리
        """
        print("\n" + "="*80)
        print("Starting Evaluation" + (" (DEBUG MODE - 1 batch only)" if debug_mode else ""))
        print("="*80)

        total_loss = 0
        component_losses = {}
        generated_samples = []

        # Action metrics
        action_l1_list = []
        action_mse_list = []
        action_mae_per_dim = [[] for _ in range(7)]

        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(val_loader, desc="Evaluating", disable=debug_mode)):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                component_info = batch['components']

                # pixel_values_front / pixel_values_gripper 개별 처리
                def _move_pv(pv):
                    if pv is None:
                        return None
                    if isinstance(pv, dict):
                        return {k: v.to(self.device) for k, v in pv.items()}
                    return pv.to(self.device)

                pixel_values_front = _move_pv(batch.get('pixel_values_front'))
                pixel_values_gripper = _move_pv(batch.get('pixel_values_gripper'))
                if batch_idx == 0 and pixel_values_front is not None:
                    print(f"Debug: pixel_values_front keys: {list(pixel_values_front.keys()) if isinstance(pixel_values_front, dict) else 'tensor'}")
                    if isinstance(pixel_values_front, dict):
                        print(f"Debug: pixel_values_front['dino'] shape: {pixel_values_front['dino'].shape}")
                decoder_input_ids = torch.zeros_like(labels)
                decoder_input_ids[:, 1:] = labels[:, :-1]
                decoder_input_ids[:, 0] = self.model.tokenizer.bos_token_id or self.model.tokenizer.pad_token_id

                # vocab size 체크 및 클리핑
                # NOTE: tokenizer.vocab_size는 base vocab만, len(tokenizer)는 추가 토큰 포함
                vocab_size = len(self.model.tokenizer)
                invalid_mask = decoder_input_ids >= vocab_size
                if invalid_mask.any():
                    print(f"⚠️  Warning: Found {invalid_mask.sum().item()} tokens >= vocab_size ({vocab_size})")
                    print(f"   Max token ID: {decoder_input_ids.max().item()}")
                    # Invalid 토큰을 pad token으로 대체
                    decoder_input_ids = decoder_input_ids.clamp(min=0, max=vocab_size-1)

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

                loss = outputs['loss']
                batch_component_losses = outputs['component_losses']

                # 손실 누적
                total_loss += loss.item()
                for component, comp_loss in batch_component_losses.items():
                    if component not in component_losses:
                        component_losses[component] = []
                    component_losses[component].append(comp_loss.item())

                # Action 평가 (VQ-VAE 있을 때만)
                if self.vqvae_decoder is not None:
                    try:
                        logits = outputs['logits']  # [B, seq_len, vocab_size]
                        predicted_ids = torch.argmax(logits, dim=-1)  # [B, seq_len]

                        # 배치의 모든 샘플 처리
                        for i in range(input_ids.size(0)):
                            # 샘플 수 제한
                            if len(generated_samples) >= num_samples:
                                break

                            # 디코딩
                            generated_text = self.model.tokenizer.decode(
                                predicted_ids[i],
                                skip_special_tokens=False
                            )

                            # 🔍 DEBUG: labels 분석 (첫 번째 샘플만)
                            if len(generated_samples) == 0:
                                label_tokens = labels[i]
                                non_pad = label_tokens != self.model.tokenizer.pad_token_id
                                print(f"\n{'='*80}")
                                print(f"🔍 DEBUG - Labels Analysis (Sample {i})")
                                print(f"{'='*80}")
                                print(f"Labels shape: {label_tokens.shape}")
                                print(f"Non-padding tokens: {non_pad.sum().item()} / {len(label_tokens)}")

                                # vocab size를 벗어나는 토큰 체크
                                vocab_size = len(self.model.tokenizer)
                                valid_tokens = (label_tokens >= 0) & (label_tokens < vocab_size)
                                print(f"Valid tokens (0 <= token < {vocab_size}): {valid_tokens.sum().item()} / {len(label_tokens)}")
                                if not valid_tokens.all():
                                    invalid_indices = (~valid_tokens).nonzero(as_tuple=True)[0]
                                    print(f"Invalid token indices: {invalid_indices[:10].tolist()}")
                                    print(f"Invalid token values: {label_tokens[invalid_indices[:10]].tolist()}")

                                # -100과 invalid 토큰 제거 후 디코딩
                                clean_tokens = label_tokens[valid_tokens]
                                if len(clean_tokens) > 0:
                                    target_text_full = self.model.tokenizer.decode(clean_tokens, skip_special_tokens=False)
                                    print(f"\nTarget text length: {len(target_text_full)} chars")
                                    print(f"\nTarget text content (first 500 chars):")
                                    print(target_text_full[:500])
                                else:
                                    print(f"\n⚠️  No valid tokens to decode!")
                                print(f"\n{'='*80}\n")

                            # Action 토큰 파싱
                            action_token_ids = self._parse_action_tokens(
                                generated_text,
                                self.model.tokenizer
                            )

                            if action_token_ids is None:
                                # 파싱 실패한 경우도 기록
                                sample = {
                                    'episode': batch['episode'][i],
                                    'step_id': batch['step_id'][i],
                                    'input_text': self.model.tokenizer.decode(input_ids[i], skip_special_tokens=True),
                                    'target_text': self._safe_decode(labels[i], skip_special_tokens=False),
                                    'generated_text': generated_text,
                                    'action_parsed': False
                                }
                                generated_samples.append(sample)
                                continue

                            # VQ-VAE decode - 디버깅 추가
                            action_token_ids_input = action_token_ids.unsqueeze(0).to(self.device)
                            
                            # 디버깅: token_ids vs codes 비교
                            VQ_VAE_TOKEN_START = 151681
                            t = action_token_ids.to(self.device)              # [8] token ids
                            c = (t - VQ_VAE_TOKEN_START).clamp(min=0)         # [8] codes (대충)
                            
                            a_tok = self.vqvae_decoder.decode_tokens_to_actions(t.unsqueeze(0))[0,0,-1].item()
                            a_code = self.vqvae_decoder.decode_tokens_to_actions(c.unsqueeze(0))[0,0,-1].item()
                            print("gripper decode (as token_ids):", a_tok, " / (as codes):", a_code)
                            
                            decoded_actions = self.vqvae_decoder.decode_tokens_to_actions(
                                action_token_ids_input
                            )  # [1, 8, 7]

                            pred_action = decoded_actions[0, 0, :]  # [7] - 첫 번째 step

                            # Ground truth action
                            gt_action = self._get_ground_truth_actions(
                                {
                                    'episode': [batch['episode'][i]],
                                    'step_id': [batch['step_id'][i]]
                                },
                                dataset
                            )[0]  # [7]

                            # Metrics 계산
                            action_l1 = torch.abs(pred_action - gt_action).mean().item()
                            action_mse = ((pred_action - gt_action) ** 2).mean().item()

                            action_l1_list.append(action_l1)
                            action_mse_list.append(action_mse)

                            # 차원별 MAE
                            for dim in range(7):
                                mae = torch.abs(pred_action[dim] - gt_action[dim]).item()
                                action_mae_per_dim[dim].append(mae)

                            # 샘플 저장
                            sample = {
                                'episode': batch['episode'][i],
                                'step_id': batch['step_id'][i],
                                'input_text': self.model.tokenizer.decode(input_ids[i], skip_special_tokens=True),
                                'target_text': self._safe_decode(labels[i], skip_special_tokens=False),
                                'generated_text': generated_text,
                                'action_tokens': action_token_ids.cpu().tolist(),
                                'pred_action': pred_action.cpu().tolist(),
                                'gt_action': gt_action.cpu().tolist(),
                                'action_l1': action_l1,
                                'action_mse': action_mse,
                                'action_parsed': True
                            }
                            generated_samples.append(sample)

                    except Exception as e:
                        print(f"\n⚠️  Error processing batch {batch_idx}, sample {i}: {e}")

                # DEBUG MODE: 첫 배치만 실행
                if debug_mode:
                    print(f"\n✅ DEBUG MODE: Processed first batch, stopping.")
                    break

                # 샘플 수 도달 시 조기 종료 (옵션)
                if len(generated_samples) >= num_samples:
                    print(f"\nReached {num_samples} samples, stopping evaluation early.")
                    break

        # 평균 계산
        avg_loss = total_loss / len(val_loader)
        avg_component_losses = {
            comp: sum(losses) / len(losses)
            for comp, losses in component_losses.items()
        }

        # Action metrics 평균
        avg_action_l1 = np.mean(action_l1_list) if action_l1_list else 0.0
        avg_action_mse = np.mean(action_mse_list) if action_mse_list else 0.0
        avg_action_mae_per_dim = [np.mean(mae_list) if mae_list else 0.0 for mae_list in action_mae_per_dim]

        # 결과 정리
        results = {
            'avg_loss': avg_loss,
            'component_losses': avg_component_losses,
            'action_l1': avg_action_l1,
            'action_mse': avg_action_mse,
            'action_mae_per_dim': avg_action_mae_per_dim,
            'generated_samples': generated_samples,
            'num_samples': len(generated_samples),
            'num_parsed': sum(1 for s in generated_samples if s.get('action_parsed', False))
        }

        return results

    def print_results(self, results):
        """평가 결과 출력"""
        print("\n" + "="*80)
        print("Evaluation Results")
        print("="*80)

        print(f"\n📊 Overall Metrics:")
        print(f"  Average Loss: {results['avg_loss']:.4f}")

        print(f"\n📝 Component Losses:")
        for comp, loss in results['component_losses'].items():
            print(f"  {comp}: {loss:.4f}")

        print(f"\n🎯 Action Metrics:")
        print(f"  Average L1:  {results['action_l1']:.6f}")
        print(f"  Average MSE: {results['action_mse']:.6f}")
        print(f"  MAE per dimension:")
        dim_names = ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper']
        for dim, mae in enumerate(results['action_mae_per_dim']):
            print(f"    {dim_names[dim]:8s}: {mae:.6f}")

        print(f"\n📈 Sample Statistics:")
        print(f"  Total samples: {results['num_samples']}")
        print(f"  Successfully parsed: {results['num_parsed']}")
        if results['num_samples'] > 0:
            print(f"  Parse rate: {results['num_parsed'] / results['num_samples'] * 100:.1f}%")
        else:
            print(f"  Parse rate: N/A (no samples)")

        # 생성 샘플 출력 (처음 5개)
        print(f"\n📄 Sample Outputs (first 5):")
        for i, sample in enumerate(results['generated_samples'][:5]):
            print(f"\n{'─'*80}")
            print(f"Sample {i+1}: {sample['episode']} - Step {sample['step_id']}")
            print(f"\nInput (first 150 chars):")
            print(f"  {sample['input_text'][:150]}...")
            print(f"\nTarget (first 200 chars):")
            print(f"  {sample['target_text'][:200]}...")
            print(f"\nGenerated (full text):")
            print(f"  {sample['generated_text']}")

            if sample.get('action_parsed', False):
                print(f"\n🎯 Action Analysis:")
                print(f"  Tokens: {sample['action_tokens']}")
                print(f"  Predicted: {[f'{x:.4f}' for x in sample['pred_action']]}")
                print(f"  Ground Truth: {[f'{x:.4f}' for x in sample['gt_action']]}")
                print(f"  L1: {sample['action_l1']:.6f}, MSE: {sample['action_mse']:.6f}")
            else:
                print(f"\n⚠️  Action parsing failed")

    def save_results(self, results, output_path):
        """결과를 JSON 파일로 저장"""
        # 저장 가능한 형태로 변환
        save_dict = {
            'avg_loss': results['avg_loss'],
            'component_losses': results['component_losses'],
            'action_l1': results['action_l1'],
            'action_mse': results['action_mse'],
            'action_mae_per_dim': results['action_mae_per_dim'],
            'num_samples': results['num_samples'],
            'num_parsed': results['num_parsed'],
            'samples': results['generated_samples'][:20]  # 처음 20개만 저장
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(save_dict, f, indent=2, ensure_ascii=False)

        print(f"\n💾 Results saved to {output_path}")


def main():
    """메인 평가 함수"""
    import sys

    # 🔍 DEBUG MODE 체크 (command line argument)
    debug_mode = '--debug' in sys.argv or '-d' in sys.argv

    # 경로 설정
    checkpoint_path = "/root/minivla_tg/checkpoints/vla_cot/best_checkpoint.pt"
    reasoning_data_dir = "/root/minivla_tg/VLA_C2/reasoning_data"
    episodes_dir = "/root/minivla_tg/VLA_C2/episodes"

    # 이미지 transform
    from torchvision import transforms

    image_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # 데이터 준비
    print("Preparing datasets...")
    train_loader, val_loader, dataset = prepare_dataloaders(
        reasoning_data_dir,
        episodes_dir=episodes_dir,
        image_transform=image_transform,
        batch_size=2 if debug_mode else 4,  # DEBUG: 작은 배치
        train_split=0.8,
        max_files=1 if debug_mode else None  # 🔍 DEBUG: 1개 파일만 로드
    )

    print(f"✓ Dataset prepared: {len(dataset)} total samples")
    print(f"✓ Validation batches: {len(val_loader)}")

    if debug_mode:
        print("\n" + "🔍"*40)
        print("DEBUG MODE ENABLED - Processing only 1 batch")
        print("🔍"*40 + "\n")

    # Evaluator 초기화
    evaluator = CoTEvaluator(checkpoint_path)

    # 평가 수행
    results = evaluator.evaluate(val_loader, dataset, num_samples=5 if debug_mode else 50, debug_mode=debug_mode)

    # 결과 출력
    evaluator.print_results(results)

    if not debug_mode:
        # 결과 저장 (DEBUG 모드에서는 저장 안 함)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"/root/minivla_tg/eval_results_{timestamp}.json"
        evaluator.save_results(results, output_path)

    print("\n" + "="*80)
    print("Evaluation Complete!")
    print("="*80)


if __name__ == "__main__":
    main()
