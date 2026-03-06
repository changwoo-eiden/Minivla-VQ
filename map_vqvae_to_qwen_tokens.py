#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VQ-VAE 토큰 ID를 Qwen 토큰북(1024개)에 매핑하는 스크립트
"""

import os
import json
import numpy as np
from glob import glob
from tqdm import tqdm

def create_vqvae_to_qwen_mapping():
    """
    VQ-VAE 토큰 ID를 Qwen 토큰북에 매핑
    
    현재 VQ-VAE 설정:
    - vqvae_n_embed: 1024 (각 그룹당 1024개 토큰)
    - vqvae_groups: 8 (8개 그룹)
    - 총 토큰 수: 8192개 (1024 * 8)
    
    Qwen 토큰북: 1024개 (0~1023)
    
    매핑 전략:
    1. VQ-VAE의 8개 그룹을 Qwen의 1024개 토큰에 직접 매핑
    2. 그룹 0: 토큰 0-1023
    3. 그룹 1: 토큰 1024-2047 (존재하지 않음)
    ... 
    8. 그룹 7: 토큰 7168-8191 (존재하지 않음)
    """
    
    print("[INFO] VQ-VAE to Qwen token mapping 생성 중...")
    
    # 매핑 딕셔너리 생성
    mapping = {}
    
    # 8개 그룹에 대해 매핑 (그룹 7은 존재하지 않으므로 0-6까지만 처리)
    for group in range(8):  # 0부터 7까지
        group_mapping = {}
        
        # 각 그룹의 시작과 끝 토큰 ID 계산
        start_token = group * 1024
        end_token = min((group + 1) * 1024, 8191)  # 8191은 총 토큰 수-1
        
        print(f"[INFO] 그룹 {group}: 토큰 {start_token}-{end_token}")
        
        # VQ-VAE 토큰 ID를 Qwen 토큰에 매핑
        for vqvae_id in range(start_token, end_token):
            qwen_id = vqvae_id  # 직접 매핑
            group_mapping[str(vqvae_id)] = qwen_id
        
        # 그룹 매핑 저장
        mapping[f"group_{group}"] = group_mapping
    
    # 전체 매핑 저장
    mapping_info = {
        "vqvae_config": {
            "vqvae_n_embed": 1024,
            "vqvae_groups": 8,
            "total_tokens": 8192
        },
        "qwen_vocab_size": 1024,
        "mapping_strategy": "direct_group_mapping",
        "note": "VQ-VAE 그룹 0-6을 Qwen 토큰 0-8191에 직접 매핑. 그룹 7은 사용되지 않음."
    }
    
    # 매핑 저장
    output_dir = "/root/minivla_tg"
    
    # 매핑 파일 저장
    with open(os.path.join(output_dir, "vqvae_to_qwen_mapping.json"), 'w') as f:
        json.dump({
            "mapping": mapping,
            "info": mapping_info
        }, f, indent=2)
    
    # 그룹별 매핑 파일들 저장
    for group in range(8):
        filename = f"vqvae_group_{group}_to_qwen.json"
        with open(os.path.join(output_dir, filename), 'w') as f:
            json.dump(mapping[f"group_{group}"], f, indent=2)
    
    print(f"[INFO] 매핑 저장 완료: {output_dir}")
    print(f"[INFO] - vqvae_to_qwen_mapping.json (전체 매핑)")
    for group in range(8):
        print(f"[INFO] - vqvae_group_{group}_to_qwen.json (그룹 {group} 매핑)")
    
    return mapping, mapping_info

def apply_mapping_to_reasoning_data(mapping):
    """
    reasoning data의 VQ-VAE 토큰 ID를 Qwen 토큰 ID로 변환
    
    Args:
        mapping: VQ-VAE to Qwen 매핑 딕셔너리
    """
    print("[INFO] reasoning data의 토큰 ID 변환 중...")
    
    reasoning_dir = "/root/minivla_tg/VLA_C2/reasoning_data"
    step_reasoning_files = sorted(glob(os.path.join(reasoning_dir, "*_step_reasoning.json")))
    
    converted_count = 0
    
    for reasoning_file in tqdm(step_reasoning_files, desc="Converting tokens"):
        try:
            # 에피소드 번호 추출
            episode_name = os.path.basename(reasoning_file).replace("_step_reasoning.json", "")
            
            # 파일 로드
            with open(reasoning_file, 'r') as f:
                reasoning_data = json.load(f)
            
            # step_reasoning 데이터 처리
            step_reasoning = reasoning_data.get("step_reasoning", {})
            
            # 각 스텝의 토큰 ID 변환
            for step_key in step_reasoning:
                current_content = step_reasoning[step_key]
                
                # <action> 태그 찾기
                if "<action>" in current_content and "</action>" in current_content:
                    # 현재 토큰 ID 추출
                    start_idx = current_content.find("<action>") + len("<action>")
                    end_idx = current_content.find("</action>")
                    current_tokens = current_content[start_idx:end_idx]
                    
                    if current_tokens and current_tokens != "793,789,396,337,489,842,27,646":  # 실제 토큰가 있는 경우만 변환
                        # 콤마로 분리
                        token_ids = [int(tok.strip()) for tok in current_tokens.split(",")]
                        
                        # 각 토큰 ID를 해당 그룹의 Qwen 토큰 ID로 변환
                        qwen_tokens = []
                        for i, token_id in enumerate(token_ids):
                            group = i  # 0번 그룹이면 0번 토큰, 1번 그룹이면 1번 토큰, ...
                            group_key = f"group_{group}"
                            if group_key in mapping:
                                qwen_id = mapping[group_key].get(str(token_id), token_id)  # 매핑된 값이 있으면 사용, 없으면 원래 값
                                qwen_tokens.append(str(qwen_id))
                            else:
                                qwen_tokens.append(str(token_id))  # 매핑이 없으면 원래 토큰 ID 사용
                        
                        # 새로운 토큰 문자열 생성
                        new_token_str = ",".join(qwen_tokens)
                        
                        # content 교체
                        new_content = current_content.replace(
                            f"<action>{current_tokens}</action>",
                            f"<action>{new_token_str}</action>"
                        )
                        
                        step_reasoning[step_key] = new_content
                        converted_count += 1
            
            # 변환된 데이터 저장
            reasoning_data["step_reasoning"] = step_reasoning
            
            with open(reasoning_file, 'w') as f:
                json.dump(reasoning_data, f, indent=2)
            
            if converted_count > 0:
                print(f"[INFO] {episode_name}: {converted_count} 토큰 변환")
            
        except Exception as e:
            print(f"[ERROR] {reasoning_file}: {e}")
    
    print(f"[INFO] 토큰 변환 완료: 총 {converted_count}개 토큰 변환")

def main():
    """메인 함수"""
    print("=" * 60)
    print("VQ-VAE 토큰 ID를 Qwen 토큰북(1024개)에 매핑 및 변환")
    print("=" * 60)
    
    # 1. 매핑 생성
    mapping, mapping_info = create_vqvae_to_qwen_mapping()
    
    # 2. reasoning data에 적용
    apply_mapping_to_reasoning_data(mapping)
    
    print("\n" + "=" * 60)
    print("작업 완료!")
    print("=" * 60)
    
    print(f"\n매핑 정보:")
    print(f"- VQ-VAE 토큰 범위: 0-8191")
    print(f"- Qwen 토큰북 범위: 0-1023")
    print(f"- 매핑 전략: 그룹 0-6을 직접 매핑 (그룹 7은 미사용)")

if __name__ == "__main__":
    main()
