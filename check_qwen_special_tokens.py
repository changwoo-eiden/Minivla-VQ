#!/usr/bin/env python3
"""Check Qwen tokenizer's original special tokens"""

from transformers import AutoTokenizer

# Qwen tokenizer 로드
tokenizer = AutoTokenizer.from_pretrained("/root/minivla_tg/qwen-model")

print("="*80)
print("Qwen Tokenizer Analysis")
print("="*80)

print(f"\n📊 Vocab Statistics:")
print(f"  Total vocab size: {len(tokenizer)}")
print(f"  Base vocab size: {tokenizer.vocab_size}")
print(f"  Additional special tokens: {len(tokenizer.additional_special_tokens)}")

print(f"\n🔍 All Special Tokens ({len(tokenizer.all_special_tokens)} total):")
for i, token in enumerate(tokenizer.all_special_tokens[:20]):  # 첫 20개만
    print(f"  {i+1}. '{token}'")

if len(tokenizer.additional_special_tokens) > 0:
    print(f"\n✨ Additional Special Tokens ({len(tokenizer.additional_special_tokens)} total):")
    for i, token in enumerate(tokenizer.additional_special_tokens):
        token_id = tokenizer.convert_tokens_to_ids(token)
        print(f"  {i+1}. '{token}' (ID: {token_id})")
else:
    print(f"\n✨ No additional special tokens found")

print(f"\n📋 Standard Special Tokens:")
print(f"  BOS token: {tokenizer.bos_token} (ID: {tokenizer.bos_token_id})")
print(f"  EOS token: {tokenizer.eos_token} (ID: {tokenizer.eos_token_id})")
print(f"  PAD token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})")
print(f"  UNK token: {tokenizer.unk_token} (ID: {tokenizer.unk_token_id})")

print("\n" + "="*80)
print(f"Summary: {len(tokenizer)} = {tokenizer.vocab_size} (base) + {len(tokenizer.additional_special_tokens)} (additional)")
print("="*80)
