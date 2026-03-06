#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VQ-VAE Action Decoder for debugging VLA CoT action generation
Converts VQ-VAE token IDs to continuous action values
"""

import torch
import torch.nn as nn
import json
import numpy as np
from pathlib import Path


class ActionNormalizer:
    """액션 정규화/역정규화"""

    def __init__(self, mean6, std6):
        self.mean6 = torch.tensor(mean6, dtype=torch.float32)
        self.std6 = torch.tensor(std6, dtype=torch.float32)

    def denormalize(self, actions: torch.Tensor) -> torch.Tensor:
        """정규화된 액션을 원래 값으로 복원"""
        a = actions.clone()
        # 첫 6개 차원만 denormalize (gripper는 제외)
        a[..., :6] = (a[..., :6] * self.std6) + self.mean6
        return a

    @classmethod
    def from_json(cls, json_path):
        with open(json_path, 'r') as f:
            data = json.load(f)
        return cls(data['mean6'], data['std6'])


class VQVAEActionDecoder:
    """VQ-VAE를 사용하여 토큰 ID를 action으로 디코드"""

    def __init__(self, vqvae_checkpoint_path, normalizer_path, device='cuda'):
        self.device = device

        # VQ-VAE 로드
        checkpoint = torch.load(vqvae_checkpoint_path, map_location='cpu')
        config = checkpoint['config']

        # VQ-VAE 모델 초기화
        from vqvae.vqvae import VqVae
        self.vqvae = VqVae(
            action_dim=config['action_dim'],
            chunk_len=config['chunk_len'],
            hidden_dim=config['hidden_dim'],
            embed_dim=config['embed_dim'],
            vqvae_n_embed=config['vqvae_n_embed'],
            vqvae_groups=config['vqvae_groups'],
            beta=config['beta']
        )

        # 가중치 로드
        self.vqvae.load_state_dict(checkpoint['model'])
        self.vqvae.to(device)
        self.vqvae.eval()

        # Normalizer 로드
        self.normalizer = ActionNormalizer.from_json(normalizer_path)
        self.normalizer.mean6 = self.normalizer.mean6.to(device)
        self.normalizer.std6 = self.normalizer.std6.to(device)

        print(f"VQ-VAE loaded: {config['vqvae_groups']} groups, {config['vqvae_n_embed']} codes per group")

    @torch.no_grad()
    def decode_tokens_to_actions(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        VQ-VAE 토큰 ID를 연속 action으로 변환

        Args:
            token_ids: [B, 8] - 8개 VQ-VAE 토큰 ID (Qwen tokenizer ID)

        Returns:
            actions: [B, 8, 7] - 디코딩된 연속 action (denormalized)
        """
        # Qwen 토큰 ID -> VQ-VAE 코드 (역매핑)
        # Tokenizer 구조:
        #   0 ~ 151642      : Base Qwen vocab
        #   151643 ~ 151664 : 기존 Qwen special tokens (22개)
        #   151665 ~ 151680 : CoT tags (16개)
        #   151681 ~ 152704 : VQ-VAE tokens <vqvae_0> ~ <vqvae_1023> (1024개)
        # 매핑 공식: <vqvae_i> -> token_id = 151681 + i
        # 역변환: vq_code = token_id - 151681
        VQ_VAE_TOKEN_START = 151681  # 151643 + 22 + 16
        vq_codes = token_ids - VQ_VAE_TOKEN_START
        vq_codes = torch.clamp(vq_codes, 0, 1023)  # VQ-VAE 코드 범위: 0-1023

        # VQ-VAE decode: codes -> normalized actions
        # decode_from_global_ids returns [B, chunk_len, 7] directly
        normalized_actions = self.vqvae.decode_from_global_ids(vq_codes)  # [B, 8, 7]

        # Denormalize
        denormalized_actions = self.normalizer.denormalize(normalized_actions)

        return denormalized_actions


if __name__ == "__main__":
    # 테스트
    print("Testing VQVAEActionDecoder...")

    decoder = VQVAEActionDecoder(
        vqvae_checkpoint_path="/root/minivla_tg/vla-scripts/vqvae_ckpts_final_0116/vqvae_final.pt",
        normalizer_path="/root/minivla_tg/vla-scripts/vqvae_ckpts_final_0116/normalizer.json",
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )

    # 샘플 토큰 ID (Qwen tokenizer ID)
    # VQ-VAE tokens: 151681 ~ 152704 (<vqvae_0> ~ <vqvae_1023>)
    # 예시: <vqvae_0>, <vqvae_1>, <vqvae_100>, <vqvae_200>, <vqvae_300>, <vqvae_400>, <vqvae_500>, <vqvae_600>
    token_ids = torch.tensor([[151681, 151682, 151781, 151881, 151981, 152081, 152181, 152281]])
    token_ids = token_ids.to(decoder.device)

    print(f"\nTest token IDs: {token_ids[0].tolist()}")
    print(f"Corresponding VQ-VAE codes: {(token_ids[0] - 151681).tolist()}")

    # Decode
    actions = decoder.decode_tokens_to_actions(token_ids)
    print(f"\nActions shape: {actions.shape}")  # [1, 8, 7]
    print(f"First step action: {actions[0, 0, :]}")
    print(f"Action value range: [{actions.min().item():.6f}, {actions.max().item():.6f}]")

    print("\n✓ VQVAEActionDecoder test successful!")
