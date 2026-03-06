#!/usr/bin/env python3
"""
VQ-VAE 토큰들이 Qwen tokenizer에 어떻게 매핑되었는지 확인
"""

from transformers import AutoTokenizer

# Qwen tokenizer 로드
tokenizer = AutoTokenizer.from_pretrained("/root/minivla_tg/qwen-model")

print("="*80)
print("Original Qwen Tokenizer (before adding VQ-VAE tokens)")
print("="*80)
print(f"Original vocab size: {tokenizer.vocab_size}")
print(f"Total tokens (with existing special tokens): {len(tokenizer)}")
print(f"Existing additional special tokens: {len(tokenizer.additional_special_tokens)}")

# CoT tags + VQ-VAE tokens 추가 (모델과 동일하게)
cot_special_tokens = [
    '<bboxes>', '</bboxes>',
    '<task>', '</task>',
    '<plan>', '</plan>',
    '<subtask>', '</subtask>',
    '<subtask_reason>', '</subtask_reason>',
    '<move>', '</move>',
    '<move_reason>', '</move_reason>',
    '<action>', '</action>',
]

# VQ-VAE 토큰 추가 (0-1023)
vqvae_tokens = [f'<vqvae_{i}>' for i in range(1024)]
cot_special_tokens.extend(vqvae_tokens)

print(f"\nAdding {len(cot_special_tokens)} special tokens...")
num_added = tokenizer.add_special_tokens({
    'additional_special_tokens': cot_special_tokens
})

print("\n" + "="*80)
print("After Adding VQ-VAE Tokens")
print("="*80)
print(f"Total vocab size: {len(tokenizer)}")
print(f"Tokens added: {num_added}")

# VQ-VAE 토큰 매핑 확인
print("\n" + "="*80)
print("VQ-VAE Token Mapping (first 10 and last 10)")
print("="*80)

# 첫 10개
for i in range(10):
    token = f'<vqvae_{i}>'
    token_id = tokenizer.convert_tokens_to_ids(token)
    print(f"  {token:15s} → Token ID: {token_id}")

print("  ...")

# 마지막 10개
for i in range(1014, 1024):
    token = f'<vqvae_{i}>'
    token_id = tokenizer.convert_tokens_to_ids(token)
    print(f"  {token:15s} → Token ID: {token_id}")

# 매핑 공식 확인
print("\n" + "="*80)
print("Mapping Formula Analysis")
print("="*80)

# 첫 번째 VQ-VAE 토큰의 ID 찾기
first_vqvae_token_id = tokenizer.convert_tokens_to_ids('<vqvae_0>')
last_vqvae_token_id = tokenizer.convert_tokens_to_ids('<vqvae_1023>')

print(f"\nFirst VQ-VAE token ID: {first_vqvae_token_id}")
print(f"Last VQ-VAE token ID: {last_vqvae_token_id}")
print(f"\nMapping formula (new special tokens):")
print(f"  <vqvae_i> → Token ID = {first_vqvae_token_id} + i")
print(f"  (i ranges from 0 to 1023)")

# 기존 vqvae_action_decoder.py의 매핑과 비교
print("\n" + "="*80)
print("⚠️  IMPORTANT: Comparison with Old Mapping")
print("="*80)
print("\n🔴 Old mapping (vqvae_action_decoder.py):")
print("  token_id = vocab_size - 1 - vq_code")
print("  vocab_size = 151936")
print("  vq_code 0 → token_id 151935")
print("  vq_code 1023 → token_id 150912")

print("\n🟢 New mapping (special tokens):")
print(f"  <vqvae_{{i}}> → token_id = {first_vqvae_token_id} + i")
print(f"  vq_code 0 (<vqvae_0>) → token_id {first_vqvae_token_id}")
print(f"  vq_code 1023 (<vqvae_1023>) → token_id {last_vqvae_token_id}")

print("\n⚠️  These are COMPLETELY DIFFERENT mappings!")
print("   The old vqvae_action_decoder.py will NOT work with new token IDs")
print("   Need to update decoder to use new special token mapping")

# CoT 태그들의 매핑도 확인
print("\n" + "="*80)
print("CoT Tag Token Mapping")
print("="*80)
cot_tags = ['<bboxes>', '</bboxes>', '<task>', '</task>', '<plan>', '</plan>',
            '<subtask>', '</subtask>', '<subtask_reason>', '</subtask_reason>',
            '<move>', '</move>', '<move_reason>', '</move_reason>',
            '<action>', '</action>']

for tag in cot_tags:
    token_id = tokenizer.convert_tokens_to_ids(tag)
    print(f"  {tag:20s} → Token ID: {token_id}")

print("\n" + "="*80)
print("Summary")
print("="*80)
print(f"✓ Total vocabulary size: {len(tokenizer)}")
print(f"✓ Original Qwen vocab: 151643")
print(f"✓ Existing special tokens: 22")
print(f"✓ CoT tags: 16")
print(f"✓ VQ-VAE tokens: 1024")
print(f"✓ VQ-VAE token ID range: [{first_vqvae_token_id}, {last_vqvae_token_id}]")
print("="*80)
