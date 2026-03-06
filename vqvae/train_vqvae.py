#!/usr/bin/env python3
"""
VQ-VAE 학습 스크립트
episodes 폴더의 pkl 파일에서 action 데이터를 추출하여 VQ-VAE 학습
"""

import os
import glob
import json
import pickle
import torch
import numpy as np
from tqdm import tqdm
from vqvae_mini import VqVaeMini, ActionNormalizer, VectorQuantizer
import torch.nn as nn
import torch.optim as optim

# 설정
INPUT_DIR = "/root/minivla_tg/VLA_C2/episodes"
CKPT_PATH = "vqvae_trained.pt"
NORM_PATH = "normalizer.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHUNK_LEN = 8
BATCH_SIZE = 64
EPOCHS = 500
LR = 1e-4

def collect_actions():
    """모든 pkl 파일에서 action 데이터 수집"""
    all_actions = []
    
    pkl_files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.pkl")))
    print(f"[INFO] Found {len(pkl_files)} pkl files")
    
    for file_path in tqdm(pkl_files, desc="Collecting actions"):
        try:
            with open(file_path, "rb") as f:
                episode = pickle.load(f)
            
            # action 추출
            actions = [step["action"] for step in episode]
            actions = np.array(actions)  # (T, 7)
            all_actions.append(actions)
            
        except Exception as e:
            print(f"[Error] Failed to process {file_path}: {e}")
    
    # 모든 action 합치기
    all_actions = np.concatenate(all_actions, axis=0)
    print(f"[INFO] Total actions collected: {all_actions.shape}")
    
    return all_actions

def compute_normalizer(actions):
    """action normalizer 계산"""
    # 첫 6차원만 정규화 (마지막은 gripper)
    mean6 = np.mean(actions[:, :6], axis=0)
    std6 = np.std(actions[:, :6], axis=0)
    
    normalizer_dict = {"mean6": mean6.tolist(), "std6": std6.tolist()}
    
    with open(NORM_PATH, 'w') as f:
        json.dump(normalizer_dict, f, indent=2)
    
    print(f"[INFO] Normalizer saved to {NORM_PATH}")
    return ActionNormalizer(mean6, std6)

def create_chunks(actions, normalizer):
    """action 데이터를 chunk로 변환"""
    # 정규화
    actions_norm = normalizer.normalize(actions)
    
    # chunking
    chunks = []
    T = len(actions_norm)
    
    for i in range(0, T - CHUNK_LEN + 1, CHUNK_LEN):
        chunk = actions_norm[i:i + CHUNK_LEN]
        chunks.append(chunk)
    
    chunks = np.array(chunks)  # (N, 8, 7)
    print(f"[INFO] Created {len(chunks)} chunks")
    
    return chunks

def train_vqvae(chunks):
    """VQ-VAE 학습"""
    print("[INFO] Starting VQ-VAE training...")
    
    # 모델 초기화
    model = VqVaeMini(
        action_dim=7,
        chunk_len=CHUNK_LEN,
        hidden_dim=512,
        embed_dim=256,
        vqvae_n_embed=1024,
        vqvae_groups=8,
        beta=0.25,
    ).to(DEVICE)
    
    # 기존 체크포인트 로드
    start_epoch = 1
    if os.path.exists(CKPT_PATH):
        print(f"[INFO] Loading existing checkpoint from {CKPT_PATH}")
        checkpoint = torch.load(CKPT_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint["model"])
        start_epoch = 101  # 100 epoch까지 학습됨
        print(f"[INFO] Resuming from epoch {start_epoch}")
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # 데이터 준비
    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(chunks).float()
    )
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    
    # 학습
    model.train()
    for epoch in range(start_epoch, EPOCHS + 1):
        total_loss = 0
        num_batches = 0
        
        for batch in tqdm(dataloader, desc=f"Epoch {epoch}/{EPOCHS}"):
            actions = batch[0].to(DEVICE)  # (B, 8, 7)
            
            optimizer.zero_grad()
            
            # VQ-VAE forward
            reconstructed, vq_loss = model(actions)
            recon_loss = nn.MSELoss()(reconstructed, actions)
            total_loss_batch = recon_loss + vq_loss
            
            total_loss_batch.backward()
            optimizer.step()
            
            total_loss += total_loss_batch.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        print(f"[Epoch {epoch}] Average Loss: {avg_loss:.4f}")
        
        # 체크포인트 저장 (10 epoch마다)
        if epoch % 10 == 0:
            checkpoint = {
                "config": {
                    "action_dim": 7,
                    "chunk_len": CHUNK_LEN,
                    "hidden_dim": 512,
                    "embed_dim": 256,
                    "vqvae_n_embed": 1024,
                    "vqvae_groups": 8,
                    "beta": 0.25
                },
                "model": model.state_dict(),
                "epoch": epoch
            }
            torch.save(checkpoint, CKPT_PATH)
            print(f"[INFO] Checkpoint saved at epoch {epoch}")
    
    # 최종 체크포인트 저장
    final_checkpoint = {
        "config": {
            "action_dim": 7,
            "chunk_len": CHUNK_LEN,
            "hidden_dim": 512,
            "embed_dim": 256,
            "vqvae_n_embed": 1024,
            "vqvae_groups": 8,
            "beta": 0.25
        },
        "model": model.state_dict(),
        "epoch": EPOCHS
    }
    torch.save(final_checkpoint, CKPT_PATH)
    print(f"[INFO] Final checkpoint saved to {CKPT_PATH}")
    
    return model

def main():
    print("[INFO] VQ-VAE Training Started")
    
    # 1. Action 데이터 수집
    actions = collect_actions()
    
    # 2. Normalizer 계산
    normalizer = compute_normalizer(actions)
    
    # 3. Chunk 생성
    chunks = create_chunks(actions, normalizer)
    
    # 4. VQ-VAE 학습
    model = train_vqvae(chunks)
    
    print("[INFO] VQ-VAE Training Completed!")

if __name__ == "__main__":
    main()
