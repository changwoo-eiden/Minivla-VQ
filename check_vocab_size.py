#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
vocab_size 불일치 확인 스크립트
"""

from transformers import AutoTokenizer
import json

# Tokenizer 로드
tokenizer_path = "/root/minivla_tg/qwen-model"
print(f"Loading tokenizer from {tokenizer_path}...")

try:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    print("\n" + "="*60)
    print("Tokenizer Information")
    print("="*60)
    print(f"vocab_size: {tokenizer.vocab_size}")
    print(f"pad_token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})")
    print(f"bos_token: {tokenizer.bos_token} (ID: {tokenizer.bos_token_id})")
    print(f"eos_token: {tokenizer.eos_token} (ID: {tokenizer.eos_token_id})")
    print(f"unk_token: {tokenizer.unk_token} (ID: {tokenizer.unk_token_id})")

    # 특수 토큰 ID가 vocab_size 범위 내에 있는지 확인
    print("\n" + "="*60)
    print("Special Token ID Validation")
    print("="*60)

    special_tokens = {
        'pad_token_id': tokenizer.pad_token_id,
        'bos_token_id': tokenizer.bos_token_id,
        'eos_token_id': tokenizer.eos_token_id,
        'unk_token_id': tokenizer.unk_token_id
    }

    all_valid = True
    for name, token_id in special_tokens.items():
        if token_id is not None:
            is_valid = 0 <= token_id < tokenizer.vocab_size
            status = "✓" if is_valid else "✗"
            print(f"{status} {name}: {token_id} {'in' if is_valid else 'OUT OF'} range [0, {tokenizer.vocab_size-1}]")
            if not is_valid:
                all_valid = False
        else:
            print(f"- {name}: None")

    # 샘플 텍스트 토크나이징하여 최대 ID 확인
    print("\n" + "="*60)
    print("Sample Tokenization Test")
    print("="*60)

    sample_texts = [
        "Instruction: Pick up the red block",
        "Bboxes: [[0.1, 0.2, 0.3, 0.4]]",
        "Action: move to position"
    ]

    for text in sample_texts:
        encoding = tokenizer(text, return_tensors='pt')
        token_ids = encoding['input_ids'][0].tolist()
        max_id = max(token_ids)
        print(f"Text: {text[:40]}...")
        print(f"  Token IDs: {token_ids[:10]}... (showing first 10)")
        print(f"  Max ID: {max_id} {'✓' if max_id < tokenizer.vocab_size else '✗ OUT OF RANGE'}")

    # 결론
    print("\n" + "="*60)
    print("Conclusion")
    print("="*60)

    if all_valid:
        print("✓ All special tokens are within vocab_size range")
        print(f"✓ Recommended config.vocab_size: {tokenizer.vocab_size}")
        print(f"  (Current code uses: {tokenizer.vocab_size + 1})")

        print("\n⚠️  Potential Issue:")
        print(f"   - CoTConfig sets vocab_size = 151643")
        print(f"   - VLACoTModel overrides it to {tokenizer.vocab_size + 1}")
        print(f"   - This creates unnecessary +1 padding")
        print(f"   - Recommendation: Use tokenizer.vocab_size directly")
    else:
        print("✗ Some special tokens are OUT OF vocab_size range!")
        print("  This will cause IndexError in nn.Embedding")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
