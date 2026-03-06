#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VQ-VAE 토큰 ID를 Qwen 토큰 ID로 매핑하는 스크립트
VQ-VAE 토큰 ID (0-1023) → Qwen 토큰 ID (vocab_size - 1024 ~ vocab_size - 1)
"""

import os
import json
import re
from tqdm import tqdm
from transformers import AutoTokenizer

def load_qwen_tokenizer():
    """Qwen 토크나이저 로드 및 vocab_size 확인"""
    print("[INFO] Qwen 토크나이저 로드 중...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    vocab_size = tokenizer.vocab_size
    print(f"[INFO] Qwen vocab_size: {vocab_size}")
    print(f"[INFO] 매핑 범위: [{vocab_size - 1024}, {vocab_size - 1}]")
    return tokenizer, vocab_size

def convert_vq_codes_to_token_ids(vq_codes_str, vocab_size):
    """
    VQ-VAE 코드를 Qwen 토큰 ID로 변환
    
    Args:
        vq_codes_str: "793,789,396,337,489,842,27,646" 형태의 문자열
        vocab_size: Qwen 토크나이저의 vocab_size
    
    Returns:
        "151142,151146,151539,151598,151446,151093,151908,151289" 형태의 문자열
    """
    try:
        # 쉼표로 구분된 VQ 코드를 정수 리스트로 변환
        vq_codes = [int(x.strip()) for x in vq_codes_str.split(',') if x.strip()]
        
        # 각 VQ 코드를 Qwen 토큰 ID로 변환
        token_ids = []
        for vq_code in vq_codes:
            # VQ 코드 범위 검증 (0-1023)
            if not (0 <= vq_code <= 1023):
                raise ValueError(f"VQ 코드 {vq_code}가 유효한 범위(0-1023)를 벗어남")
            
            # 매핑 공식: token_id = vocab_size - 1 - vq_code
            token_id = vocab_size - 1 - vq_code
            token_ids.append(str(token_id))
        
        return ",".join(token_ids)
    
    except Exception as e:
        print(f"[ERROR] VQ 코드 변환 실패: {vq_codes_str} -> {e}")
        return None

def process_json_file(file_path, vocab_size):
    """
    단일 JSON 파일의 action 태그를 변환
    
    Args:
        file_path: JSON 파일 경로
        vocab_size: Qwen 토크나이저의 vocab_size
    
    Returns:
        (success_count, error_count)
    """
    try:
        # JSON 파일 로드
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        success_count = 0
        error_count = 0
        
        # step_reasoning의 각 step 처리
        if 'step_reasoning' in data:
            for step_key, step_content in data['step_reasoning'].items():
                # action 태그 찾기
                action_pattern = r'<action>([\d,]*)</action>'
                match = re.search(action_pattern, step_content)
                
                if match:
                    vq_codes_str = match.group(1)
                    
                    # 빈 action 태그는 건너뛰기
                    if not vq_codes_str.strip():
                        continue
                    
                    # VQ 코드를 Qwen 토큰 ID로 변환
                    token_ids_str = convert_vq_codes_to_token_ids(vq_codes_str, vocab_size)
                    
                    if token_ids_str:
                        # action 태그 내용 교체
                        new_content = re.sub(
                            action_pattern,
                            f'<action>{token_ids_str}</action>',
                            step_content
                        )
                        data['step_reasoning'][step_key] = new_content
                        success_count += 1
                    else:
                        error_count += 1
        
        # 변환된 데이터 저장
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        return success_count, error_count
    
    except Exception as e:
        print(f"[ERROR] 파일 처리 실패 {file_path}: {e}")
        return 0, 1

def verify_conversion(file_path, vocab_size):
    """변환 결과 검증"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 첫 번째 step의 action 태그 검증
        if 'step_reasoning' in data and '0' in data['step_reasoning']:
            step_content = data['step_reasoning']['0']
            action_pattern = r'<action>([\d,]*)</action>'
            match = re.search(action_pattern, step_content)
            
            if match and match.group(1).strip():
                token_ids = [int(x.strip()) for x in match.group(1).split(',') if x.strip()]
                
                # 토큰 ID 범위 검증
                min_expected = vocab_size - 1024
                max_expected = vocab_size - 1
                
                in_range = all(min_expected <= tid <= max_expected for tid in token_ids)
                
                if in_range:
                    # 역변환 검증
                    vq_codes = [vocab_size - 1 - tid for tid in token_ids]
                    valid_vq = all(0 <= code <= 1023 for code in vq_codes)
                    
                    return True, {
                        'token_ids': token_ids[:3],  # 처음 3개만 표시
                        'vq_codes': vq_codes[:3],
                        'range_check': in_range,
                        'reverse_check': valid_vq
                    }
        
        return False, None
    
    except Exception as e:
        print(f"[ERROR] 검증 실패 {file_path}: {e}")
        return False, None

def main():
    """메인 실행 함수"""
    print("=" * 60)
    print("VQ-VAE 토큰 ID를 Qwen 토큰 ID로 매핑 및 변환")
    print("=" * 60)
    
    # Qwen 토크나이저 로드
    tokenizer, vocab_size = load_qwen_tokenizer()
    
    # reasoning_data 디렉토리 경로
    reasoning_dir = "/root/minivla_tg/VLA_C2/reasoning_data"
    
    # 모든 step_reasoning.json 파일 찾기
    json_files = []
    for file_name in os.listdir(reasoning_dir):
        if file_name.endswith('_step_reasoning.json'):
            json_files.append(os.path.join(reasoning_dir, file_name))
    
    json_files.sort()
    print(f"[INFO] 처리할 파일 수: {len(json_files)}")
    
    # 파일 처리
    total_success = 0
    total_errors = 0
    
    for file_path in tqdm(json_files, desc="Converting tokens"):
        success, errors = process_json_file(file_path, vocab_size)
        total_success += success
        total_errors += errors
        
        if success > 0:
            file_name = os.path.basename(file_path)
            print(f"[INFO] {file_name}: {success} 토큰 변환")
        
        if errors > 0:
            file_name = os.path.basename(file_path)
            print(f"[ERROR] {file_name}: {errors} 에러")
    
    # 검증
    print("\n[INFO] 변환 결과 검증 중...")
    verification_passed = 0
    verification_failed = 0
    
    for file_path in json_files[:5]:  # 처음 5개 파일만 검증
        passed, details = verify_conversion(file_path, vocab_size)
        if passed:
            verification_passed += 1
            file_name = os.path.basename(file_path)
            print(f"[✓] {file_name}: {details['token_ids']}...")
        else:
            verification_failed += 1
            file_name = os.path.basename(file_path)
            print(f"[✗] {file_name}: 검증 실패")
    
    # 최종 요약
    print("\n" + "=" * 60)
    print("작업 완료!")
    print("=" * 60)
    print(f"처리된 파일 수: {len(json_files)}")
    print(f"총 변환된 action 수: {total_success}")
    print(f"총 에러 수: {total_errors}")
    print(f"검증 통과: {verification_passed}/5")
    print(f"검증 실패: {verification_failed}/5")
    
    print(f"\n매핑 정보:")
    print(f"- VQ-VAE 토큰 범위: 0-1023")
    print(f"- Qwen 토큰북 범위: [{vocab_size - 1024}, {vocab_size - 1}]")
    print(f"- 매핑 공식: token_id = vocab_size - 1 - vq_code")
    
    if total_errors == 0 and verification_failed == 0:
        print("\n[✓] 모든 변환이 성공적으로 완료되었습니다!")
    else:
        print(f"\n[!] {total_errors}개의 에러와 {verification_failed}개의 검증 실패가 있습니다.")

if __name__ == "__main__":
    main()
