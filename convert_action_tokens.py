#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Reasoning data의 action 토큰 ID를 이전 매핑에서 새로운 매핑으로 변환

이전 매핑: token_id = 151935 - vq_code  (vocab_size - 1 - vq_code)
새로운 매핑: token_id = 151681 + vq_code
"""

import json
import re
from glob import glob
from pathlib import Path
from tqdm import tqdm

def convert_token_id(old_token_id):
    """
    이전 토큰 ID를 새로운 토큰 ID로 변환

    Args:
        old_token_id: 이전 매핑의 토큰 ID

    Returns:
        new_token_id: 새로운 매핑의 토큰 ID
    """
    # 이전 매핑: token_id = 151935 - vq_code
    # 역변환: vq_code = 151935 - token_id
    OLD_VOCAB_SIZE = 151936
    vq_code = (OLD_VOCAB_SIZE - 1) - old_token_id

    # 새로운 매핑: token_id = 151681 + vq_code
    VQ_VAE_TOKEN_START = 151681
    new_token_id = VQ_VAE_TOKEN_START + vq_code

    return new_token_id

def convert_action_tokens_in_file(file_path):
    """
    파일 내의 action 토큰들을 변환

    Args:
        file_path: step_reasoning.json 파일 경로

    Returns:
        converted_count: 변환된 토큰 수
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    converted_count = 0
    modified = False

    # step_reasoning 데이터 처리
    if "step_reasoning" in data:
        step_reasoning = data["step_reasoning"]

        for step_key, content in step_reasoning.items():
            # <action>토큰1,토큰2,...,토큰8</action> 패턴 찾기
            action_pattern = r'<action>([\d,\s]+)</action>'
            matches = re.finditer(action_pattern, content)

            for match in matches:
                old_tokens_str = match.group(1)
                old_token_ids = [int(t.strip()) for t in old_tokens_str.split(',') if t.strip()]

                # 8개 토큰이 아니면 스킵
                if len(old_token_ids) != 8:
                    continue

                # 각 토큰 ID를 변환
                new_token_ids = [convert_token_id(old_id) for old_id in old_token_ids]
                new_tokens_str = ','.join(map(str, new_token_ids))

                # 내용 교체
                old_action_tag = f"<action>{old_tokens_str}</action>"
                new_action_tag = f"<action>{new_tokens_str}</action>"

                if old_action_tag in content:
                    content = content.replace(old_action_tag, new_action_tag)
                    converted_count += 1
                    modified = True

            # 업데이트된 content 저장
            step_reasoning[step_key] = content

        data["step_reasoning"] = step_reasoning

    # 변경사항이 있으면 파일 저장
    if modified:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    return converted_count

def main():
    """메인 함수"""
    print("="*80)
    print("Reasoning Data Action Token Conversion")
    print("="*80)
    print("\n이전 매핑: token_id = 151935 - vq_code")
    print("새로운 매핑: token_id = 151681 + vq_code")
    print("\n예시:")
    print(f"  vq_code 0:    {151935} (old) → {151681} (new)")
    print(f"  vq_code 512:  {151423} (old) → {152193} (new)")
    print(f"  vq_code 1023: {150912} (old) → {152704} (new)")
    print("="*80)

    # reasoning_data 디렉토리 경로
    reasoning_dir = Path("/home/kist/minivla_tg/VLA_C2/reasoning_data")

    if not reasoning_dir.exists():
        print(f"\n❌ Error: {reasoning_dir} does not exist!")
        return

    # 모든 step_reasoning.json 파일 찾기
    json_files = list(reasoning_dir.glob("*_step_reasoning.json"))

    if not json_files:
        print(f"\n❌ No *_step_reasoning.json files found in {reasoning_dir}")
        return

    print(f"\n📁 Found {len(json_files)} step_reasoning.json files")
    print("\n🔄 Converting action tokens...")

    total_converted = 0
    files_modified = 0

    for json_file in tqdm(json_files, desc="Processing files"):
        try:
            count = convert_action_tokens_in_file(json_file)
            if count > 0:
                total_converted += count
                files_modified += 1
        except Exception as e:
            print(f"\n⚠️  Error processing {json_file.name}: {e}")

    print("\n" + "="*80)
    print("Conversion Complete!")
    print("="*80)
    print(f"✅ Files processed: {len(json_files)}")
    print(f"✅ Files modified: {files_modified}")
    print(f"✅ Total action tokens converted: {total_converted}")
    print("="*80)

    # 샘플 확인
    if json_files:
        print("\n📋 Sample verification (first file):")
        sample_file = json_files[0]
        with open(sample_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if "step_reasoning" in data:
            step_reasoning = data["step_reasoning"]
            first_step = next(iter(step_reasoning.values()))

            # action 태그 찾기
            action_match = re.search(r'<action>([\d,\s]+)</action>', first_step)
            if action_match:
                tokens_str = action_match.group(1)
                token_ids = [int(t.strip()) for t in tokens_str.split(',')]
                print(f"  File: {sample_file.name}")
                print(f"  Action tokens: {token_ids}")
                print(f"  Token range: [{min(token_ids)}, {max(token_ids)}]")
                print(f"  Expected range: [151681, 152704]")

                # 범위 확인
                if all(151681 <= tid <= 152704 for tid in token_ids):
                    print("  ✅ Tokens are in correct range!")
                else:
                    print("  ⚠️  Some tokens are outside expected range!")

if __name__ == "__main__":
    main()
