#!/usr/bin/env python3
"""
VQ codes를 text token IDs로 변환하는 스크립트
step_reasoning.json 파일의 <action>[333, 333, 109, ...]</action>를
<action><|151306|><|151306|><|151530|>...</action>로 변환
"""

import json
import os
import re
import glob
import torch
import numpy as np
from pathlib import Path

# VQ-VAE tokenizer 설정
VQVAE_PATH = "/root/minivla_tg/vqvae"
VQVAE_CHECKPOINT = f"{VQVAE_PATH}/vqvae_trained.pt"
NORMALIZER_PATH = f"{VQVAE_PATH}/normalizer.json"

# MiniVLA tokenizer 설정
MINIVLA_PATH = "/root/minivla_tg/minivla-vq-libero90-prismatic"

def load_vqvae_and_tokenizer():
    """VQ-VAE 모델과 MiniVLA tokenizer 로드"""
    # VQ-VAE 로드
    checkpoint = torch.load(VQVAE_CHECKPOINT, map_location="cpu")
    model_weights = checkpoint["model"]
    config = checkpoint["config"]
    
    # VQ-VAE 모델 초기화
    from vqvae.vqvae import VqVae, ActionNormalizer
    vqvae = VqVae(
        chunk_len=config["chunk_len"],
        embed_dim=config["embed_dim"],
        vqvae_n_embed=config["vqvae_n_embed"],
        vqvae_groups=config["vqvae_groups"],
        action_dim=config["action_dim"],
        hidden_dim=config["hidden_dim"],
        beta=config["beta"]
    )
    vqvae.load_state_dict(model_weights)
    vqvae.eval()
    
    # Normalizer 로드
    with open(NORMALIZER_PATH, "r") as f:
        normalizer_data = json.load(f)
    normalizer = ActionNormalizer.from_dict(normalizer_data)
    
    # MiniVLA tokenizer 직접 로드
    from transformers import AutoTokenizer
    
    # MiniVLA의 config.json 확인
    config_path = f"{MINIVLA_PATH}/config.json"
    with open(config_path, "r") as f:
        model_config = json.load(f)
    
    # base_vlm 정보에서 tokenizer 로드
    base_vlm = model_config["vla"]["base_vlm"]
    # Qwen2.5 tokenizer 사용
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    
    # Qwen2.5의 실제 vocab_size 확인
    print(f"Qwen2.5 tokenizer vocab_size: {tokenizer.vocab_size}")
    
    return vqvae, normalizer, tokenizer

def convert_vq_codes_to_text(vq_codes_str, vqvae, tokenizer):
    """VQ codes string을 text token IDs로 변환"""
    # VQ codes 파싱: "[333, 333, 109, ...]" → [333, 333, 109, ...]
    vq_codes = json.loads(vq_codes_str)
    
    # VQ codes를 text token IDs로 직접 변환
    # VQActionTokenizer와 동일한 방식
    tokenizer_len = tokenizer.vocab_size
    token_ids = tokenizer_len - 1 - np.array(vq_codes)
    
    # Text token IDs를 text로 변환
    text_tokens = tokenizer.decode(token_ids.tolist())
    
    return f"<action>{text_tokens}</action>"

def process_step_reasoning_file(file_path, vqvae, tokenizer):
    """개별 step_reasoning 파일 처리"""
    with open(file_path, "r") as f:
        data = json.load(f)
    
    print(f"Processing {file_path}...")
    
    # 각 step의 action 부분 변환
    for step_idx, step_text in data["step_reasoning"].items():
        # <action>[333, 333, 109, ...]</action> 패턴 찾기
        pattern = r"<action>\[(.*?)\]</action>"
        match = re.search(pattern, step_text)
        
        if match:
            vq_codes_str = match.group(1)  # "333, 333, 109, ..."
            try:
                # VQ codes를 text token IDs로 변환
                new_action_text = convert_vq_codes_to_text(f"[{vq_codes_str}]", vqvae, tokenizer)
                
                # 원본 텍스트에서 action 부분 교체
                step_text = re.sub(pattern, new_action_text, step_text)
                data["step_reasoning"][step_idx] = step_text
                
                print(f"  Step {step_idx}: {vq_codes_str} → {new_action_text[:50]}...")
                
            except Exception as e:
                print(f"  Error processing step {step_idx}: {e}")
                continue
    
    # 변환된 데이터 저장
    with open(file_path, "w") as f:
        json.dump(data, f, indent=2)
    
    print(f"Saved {file_path}")

def main():
    print("Starting VQ codes to text token IDs conversion...")
    
    # 모델 로드
    vqvae, normalizer, tokenizer = load_vqvae_and_tokenizer()
    print(f"Loaded VQ-VAE with {vqvae.vqvae_n_embed} codes")
    print(f"MiniVLA tokenizer vocab size: {tokenizer.vocab_size}")
    
    # 모든 step_reasoning 파일 찾기
    reasoning_dir = "/root/minivla_tg/VLA_C2/reasoning_data"
    step_reasoning_files = glob.glob(os.path.join(reasoning_dir, "*_step_reasoning.json"))
    
    print(f"Found {len(step_reasoning_files)} step_reasoning files")
    
    # 각 파일 처리
    for file_path in step_reasoning_files:
        try:
            process_step_reasoning_file(file_path, vqvae, tokenizer)
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            continue
    
    print("Conversion completed!")

if __name__ == "__main__":
    main()
