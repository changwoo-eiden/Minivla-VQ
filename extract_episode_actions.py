#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
에피소드 pkl에서 action 추출 + VQ-VAE 토큰 변환
각 에피소드별 .npz 파일 생성

실행: python extract_episode_actions.py

출력 구조 (per episode .npz):
  raw_actions:          (T, 7)  원본 action
  norm_actions:         (T, 7)  정규화된 action
  vqvae_local_codes:    (N, 8)  로컬 코드 0~1023
  vqvae_global_codes:   (N, 8)  글로벌 코드 g*1024+c
  chunk_start_indices:  (N,)    각 chunk의 시작 step index
  instruction:          str
  num_steps:            int
  chunk_len:            int (=8)
"""

import os
import sys
import pickle
import json
import glob
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ========================= 경로 설정 =========================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

VQVAE_CKPT = os.path.join(PROJECT_ROOT, "vla-scripts/vqvae_ckpts_final_0116/vqvae_final.pt")
NORMALIZER_PATH = os.path.join(PROJECT_ROOT, "vla-scripts/vqvae_ckpts_final_0116/normalizer.json")
EPISODES_DIR = os.path.join(PROJECT_ROOT, "VLA_C2/episodes")
OUT_DIR = os.path.join(PROJECT_ROOT, "VLA_C2/episode_actions")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 512


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # --- VQ-VAE 로드 ---
    from vqvae.vqvae import VqVae, ActionNormalizer

    with open(NORMALIZER_PATH) as f:
        normalizer = ActionNormalizer.from_dict(json.load(f))

    ckpt = torch.load(VQVAE_CKPT, map_location="cpu")
    config = ckpt['config']
    vqvae = VqVae(
        action_dim=config['action_dim'],
        chunk_len=config['chunk_len'],
        hidden_dim=config['hidden_dim'],
        embed_dim=config['embed_dim'],
        vqvae_n_embed=config['vqvae_n_embed'],
        vqvae_groups=config['vqvae_groups'],
        beta=config['beta'],
    )
    vqvae.load_state_dict(ckpt['model'])
    vqvae.to(DEVICE).eval()

    CHUNK_LEN = config['chunk_len']
    N_EMBED = config['vqvae_n_embed']
    GROUPS = config['vqvae_groups']
    print(f"VQ-VAE: chunk_len={CHUNK_LEN}, groups={GROUPS}, n_embed={N_EMBED}, device={DEVICE}")

    # --- 에피소드 처리 ---
    pkl_files = sorted(glob.glob(os.path.join(EPISODES_DIR, "episode_*.pkl")))
    print(f"Found {len(pkl_files)} episodes\n")

    total_steps = 0
    total_chunks = 0

    for pkl_path in pkl_files:
        ep_name = os.path.basename(pkl_path).replace('.pkl', '')

        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)

        instruction = data[0].get('instruction', '')
        raw_actions = np.array([step['action'] for step in data], dtype=np.float32)
        num_steps = len(raw_actions)

        # normalize
        norm_actions = normalizer.normalize(raw_actions)

        # chunk: stride=1 슬라이딩 윈도우
        chunks = []
        valid_indices = []
        for i in range(num_steps - CHUNK_LEN + 1):
            chunks.append(norm_actions[i:i + CHUNK_LEN])
            valid_indices.append(i)

        if not chunks:
            print(f"  {ep_name}: skipped ({num_steps} steps < chunk_len={CHUNK_LEN})")
            continue

        chunks_tensor = torch.tensor(
            np.array(chunks), dtype=torch.float32, device=DEVICE
        )

        # VQ-VAE encode (배치 처리)
        all_codes = []
        for start in range(0, len(chunks_tensor), BATCH_SIZE):
            batch = chunks_tensor[start:start + BATCH_SIZE]
            codes = vqvae.encode_to_codes(batch)  # (B, 8) local 0~1023
            all_codes.append(codes.cpu())

        local_codes = torch.cat(all_codes, dim=0).numpy()

        # global IDs: group_g * 1024 + local_code
        global_codes = np.zeros_like(local_codes)
        for g in range(GROUPS):
            global_codes[:, g] = g * N_EMBED + local_codes[:, g]

        # 저장
        out_path = os.path.join(OUT_DIR, f"{ep_name}.npz")
        np.savez(
            out_path,
            raw_actions=raw_actions,
            norm_actions=norm_actions,
            vqvae_local_codes=local_codes,
            vqvae_global_codes=global_codes,
            chunk_start_indices=np.array(valid_indices),
            instruction=instruction,
            num_steps=num_steps,
            chunk_len=CHUNK_LEN,
        )

        total_steps += num_steps
        total_chunks += len(valid_indices)
        print(f"  {ep_name}: {num_steps} steps -> {len(valid_indices)} chunks  [{instruction}]")

    print(f"\nDone! {len(pkl_files)} episodes, {total_steps} total steps, {total_chunks} total chunks")
    print(f"Saved to: {OUT_DIR}")

    # --- 검증: 첫 에피소드 디코드 확인 ---
    print("\n=== Reconstruction check ===")
    test_file = os.path.join(OUT_DIR, "episode_000000.npz")
    if os.path.exists(test_file):
        test = np.load(test_file, allow_pickle=True)
        idx = 100
        test_global = torch.tensor(
            test['vqvae_global_codes'][idx:idx + 1], dtype=torch.long, device=DEVICE
        )
        decoded = vqvae.decode_from_global_ids(test_global)
        decoded_denorm = normalizer.denormalize(decoded)
        original = test['raw_actions'][idx:idx + CHUNK_LEN]
        decoded_np = decoded_denorm[0].cpu().numpy()
        l1 = np.abs(original - decoded_np).mean()
        print(f"  Chunk starting at step {idx}:")
        print(f"  Original[0]:  {np.round(original[0], 6)}")
        print(f"  Decoded[0]:   {np.round(decoded_np[0], 6)}")
        print(f"  Mean L1 error (8 steps): {l1:.6f}")


if __name__ == "__main__":
    main()
