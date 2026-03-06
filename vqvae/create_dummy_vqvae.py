#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
create_dummy_vqvae.py
더미 VQ-VAE 모델 생성 (테스트용)
"""

import torch
import json
from vqvae_mini import VqVaeMini

# 기본 설정
config = {
    "action_dim": 7,
    "chunk_len": 8,
    "hidden_dim": 512,
    "embed_dim": 256,
    "vqvae_n_embed": 1024,
    "vqvae_groups": 8,
    "beta": 0.25
}

# 모델 생성
model = VqVaeMini(**config)

# 체크포인트 저장
checkpoint = {
    "config": config,
    "model": model.state_dict()
}

torch.save(checkpoint, "vqvae_dummy.pt")
print("더미 VQ-VAE 모델이 생성되었습니다: vqvae_dummy.pt")
