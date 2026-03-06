#!/usr/bin/env python3
"""labels의 실제 내용 확인"""

import torch
from prepare_cot_dataset import prepare_dataloaders
from transformers import AutoTokenizer
from torchvision import transforms

# 이미지 transform
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 데이터로더 준비
reasoning_data_dir = "/root/minivla_tg/VLA_C2/reasoning_data"
episodes_dir = "/root/minivla_tg/VLA_C2/episodes"

print("Loading dataset...")
train_loader, val_loader, dataset = prepare_dataloaders(
    reasoning_data_dir,
    episodes_dir=episodes_dir,
    image_transform=image_transform,
    batch_size=1,
    train_split=0.8
)

# 첫 번째 배치 가져오기
batch = next(iter(val_loader))

labels = batch['labels'][0]  # [512]
tokenizer = dataset.tokenizer

print("="*80)
print("📊 Labels Analysis")
print("="*80)
print(f"Labels shape: {labels.shape}")
print(f"Labels dtype: {labels.dtype}")

# 패딩 제거
non_pad_mask = labels != tokenizer.pad_token_id
non_pad_labels = labels[non_pad_mask]

print(f"\nNon-padding tokens: {non_pad_mask.sum().item()} / {len(labels)}")

# 디코딩
decoded_text = tokenizer.decode(labels, skip_special_tokens=True)

print(f"\n{'='*80}")
print("📝 Decoded Target Text:")
print(f"{'='*80}")
print(decoded_text)
print(f"{'='*80}")

# 각 부분이 포함되어 있는지 확인
print("\n🔍 Component Check:")
print(f"  Contains 'Bboxes:':            {('Bboxes:' in decoded_text)}")
print(f"  Contains 'Subtask:':           {('Subtask:' in decoded_text)}")
print(f"  Contains 'Subtask Reasoning:': {('Subtask Reasoning:' in decoded_text)}")
print(f"  Contains 'Move:':              {('Move:' in decoded_text)}")
print(f"  Contains 'Move Reasoning:':    {('Move Reasoning:' in decoded_text)}")
print(f"  Contains 'Action:':            {('Action:' in decoded_text)}")

# 실제 토큰 ID들 확인 (마지막 20개)
print(f"\n🔢 Last 20 tokens:")
print(f"  Token IDs: {labels[-20:].tolist()}")
print(f"  Decoded: {tokenizer.decode(labels[-20:], skip_special_tokens=False)}")

print(f"\n✅ Episode: {batch['episode'][0]}, Step: {batch['step_id'][0]}")
