#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
태그 토큰화 테스트
"""

from transformers import AutoTokenizer

# Qwen 토크나이저 로드
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

# 테스트 텍스트
test_texts = [
    "<plan>Pick up the red block</plan>",
    "<action>150849,150853,151246</action>",
    "Action: 150849,150853,151246",
    "Bboxes: [[0.1, 0.2, 0.3, 0.4]]",
    "<subtask>Grasp the object</subtask>",
]

print("=" * 80)
print("태그 토큰화 분석")
print("=" * 80)

for text in test_texts:
    encoding = tokenizer(text, return_tensors='pt')
    token_ids = encoding['input_ids'][0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(token_ids)

    print(f"\n원본 텍스트: {text}")
    print(f"토큰 개수: {len(tokens)}")
    print(f"토큰 ID: {token_ids[:15]}{'...' if len(token_ids) > 15 else ''}")
    print(f"토큰들: {tokens[:15]}{'...' if len(tokens) > 15 else ''}")

    # 태그 부분 확인
    decoded = tokenizer.decode(token_ids)
    print(f"디코딩: {decoded}")

print("\n" + "=" * 80)
print("특수 토큰 확인")
print("=" * 80)
print(f"Special tokens: {tokenizer.special_tokens_map}")
print(f"Added tokens: {tokenizer.added_tokens_encoder}")
print(f"Vocab size: {tokenizer.vocab_size}")

# '<plan>' 같은 태그가 vocab에 있는지 확인
test_tags = ['<plan>', '</plan>', '<action>', '</action>', '<subtask>', '</subtask>']
print("\n태그가 단일 토큰인지 확인:")
for tag in test_tags:
    token_ids = tokenizer.encode(tag, add_special_tokens=False)
    if len(token_ids) == 1:
        print(f"  ✓ '{tag}' → 단일 토큰 (ID: {token_ids[0]})")
    else:
        tokens = tokenizer.convert_ids_to_tokens(token_ids)
        print(f"  ✗ '{tag}' → {len(token_ids)}개 토큰: {tokens}")
