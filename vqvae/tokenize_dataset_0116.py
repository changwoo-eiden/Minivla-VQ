# tokenize_dataset.py
import os
import glob
import json
import pickle
import torch
import numpy as np
from tqdm import tqdm
from vqvae_mini import VqVaeMini, ActionNormalizer

# ======================================================
# [설정] 경로를 맞춰주세요
# ======================================================
# 1. 원본 데이터셋 경로
INPUT_DIR = "/root/minivla_tg/VLA_C2/episodes"

# 2. 토큰화된 데이터셋을 저장할 경로 (새로 생성됨)
OUTPUT_DIR = "/root/minivla_tg/prismatic/vla/datasets/VLA_C2_TOK"

# 3. VQ-VAE 체크포인트 경로
CKPT_DIR = "."
CKPT_PATH = "vqvae_dummy.pt"  # 더미 체크포인트 (실제 사용 시 학습된 모델 필요)
NORM_PATH = "normalizer.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHUNK_LEN = 8

def main():
    # --------------------------------------------------
    # 1. 모델 로드
    # --------------------------------------------------
    print("[INFO] Loading VQ-VAE model...")
    with open(NORM_PATH, 'r') as f:
        normalizer = ActionNormalizer.from_dict(json.load(f))
    
    checkpoint = torch.load(CKPT_PATH, map_location=DEVICE)
    cfg = checkpoint["config"]
    
    model = VqVaeMini(
        action_dim=cfg.get("action_dim", 7),
        chunk_len=cfg.get("chunk_len", 8),
        hidden_dim=cfg["hidden_dim"],
        embed_dim=cfg["embed_dim"],
        vqvae_n_embed=cfg["vqvae_n_embed"],
        vqvae_groups=cfg["vqvae_groups"],
        beta=cfg["beta"],
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    # --------------------------------------------------
    # 2. 파일 처리
    # --------------------------------------------------
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pkl_files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.pkl")))
    
    print(f"[INFO] Found {len(pkl_files)} files. Start tokenization...")

    for file_path in tqdm(pkl_files):
        try:
            with open(file_path, "rb") as f:
                episode = pickle.load(f)
            
            # (1) 이미지와 텍스트는 그대로 유지하고, Action만 토큰으로 바꿉니다.
            # 데이터 구조가 List[Dict] 형태라고 가정
            
            # 전체 Action 추출
            actions = [step["action"] for step in episode]
            actions = np.array(actions) # (T, 7)
            
            T = len(actions)
            
            # (2) Chunking & Tokenization
            # 주의: 마지막에 길이가 모자란 부분은 버리거나 패딩해야 하는데,
            # MiniVLA 학습 때는 보통 Sliding Window로 가져오므로,
            # 여기서는 미리 '모든 가능한 윈도우'에 대해 토큰을 계산해둘 수도 있고,
            # 혹은 단순히 Raw Action 대신 '전체 시계열을 압축한 토큰'을 저장할 수도 있습니다.
            # **가장 일반적인 방식:** # VLA 학습 시 DataLoader가 Raw Action을 잘라서 토큰화하지 않고,
            # 미리 "Action Token" 필드를 각 step에 추가해주는 방식입니다.
            
            # 하지만 VQ-VAE는 8개씩 묶어서 처리하므로, 
            # 각 Step마다 "이 Step에서 시작하는 8개짜리 Chunk의 토큰들"을 저장해주는 게 좋습니다.
            
            new_episode = []
            
            # Normalize entire sequence first
            actions_norm = normalizer.normalize(actions) # (T, 7)
            actions_tensor = torch.from_numpy(actions_norm).float().to(DEVICE)
            
            for i in range(T):
                step_data = episode[i].copy()
                
                # 현재 시점부터 8개(Chunk)를 가져올 수 있는지 확인
                if i + CHUNK_LEN <= T:
                    chunk = actions_tensor[i : i + CHUNK_LEN] # (8, 7)
                    chunk = chunk.unsqueeze(0) # (1, 8, 7)
                    
                    with torch.no_grad():
                        codes = model.encode_to_codes(chunk) # (1, 8)
                        codes = codes.cpu().numpy()[0].tolist() # List[int] of length 8
                    
                    # step 데이터에 'action_tokens' 추가
                    step_data["action_tokens"] = codes
                else:
                    # 길이가 부족하면 None 처리하거나 빈 리스트 (학습 때 제외됨)
                    step_data["action_tokens"] = None
                
                new_episode.append(step_data)
            
            # (3) 저장
            save_name = os.path.basename(file_path)
            save_path = os.path.join(OUTPUT_DIR, save_name)
            
            with open(save_path, "wb") as f_out:
                pickle.dump(new_episode, f_out)
                
        except Exception as e:
            print(f"\n[Error] Failed to process {file_path}: {e}")

    print("\n[DONE] 모든 데이터의 토큰화가 완료되었습니다.")
    print(f"저장 경로: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()