#!/usr/bin/env python3
"""Loss 높은 원인 디버깅 스크립트"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
import torch.nn.functional as F
from vla_cot_model import VLACoTModel, CoTConfig
from prepare_cot_dataset import VLAStepReasoningDataset

def main():
    print("="*60)
    print("Loss 디버깅 시작")
    print("="*60)

    # Config
    config = CoTConfig()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 모델 로드
    print("\n1. 모델 로딩...")
    model = VLACoTModel(config).to(device)
    model.eval()

    # 데이터셋 로드 (1개 파일만)
    print("\n2. 데이터셋 로딩...")
    dataset = VLAStepReasoningDataset(
        reasoning_data_dir="VLA_C2/reasoning_data",
        episodes_dir="VLA_C2/episodes",
        image_transform=model.image_transform,
        max_files=1
    )
    print(f"   Dataset size: {len(dataset)}")

    if len(dataset) == 0:
        print("ERROR: Dataset is empty!")
        return

    # 샘플 확인
    print("\n3. 샘플 데이터 확인...")
    sample = dataset[0]

    print(f"   Input shape: {sample['input_ids'].shape}")
    print(f"   Label shape: {sample['labels'].shape}")
    print(f"   Valid labels: {(sample['labels'] != -100).sum().item()} / {len(sample['labels'])}")

    # Input 텍스트
    print(f"\n   Input text:")
    input_text = dataset.tokenizer.decode(sample['input_ids'], skip_special_tokens=False)
    print(f"   {input_text[:200]}...")

    # Label 텍스트
    print(f"\n   Label text (first 500 chars):")
    valid_labels = sample['labels'][sample['labels'] != -100]
    if len(valid_labels) > 0:
        label_text = dataset.tokenizer.decode(valid_labels[:200], skip_special_tokens=False)
        print(f"   {label_text[:500]}...")

    # 4. Forward pass 테스트
    print("\n4. Forward pass 테스트...")
    input_ids = sample['input_ids'].unsqueeze(0).to(device)
    attention_mask = sample['attention_mask'].unsqueeze(0).to(device)
    labels = sample['labels'].unsqueeze(0).to(device)

    # Decoder input 생성 (train_cot.py의 _prepare_decoder_inputs와 동일하게)
    bos_id = model.tokenizer.bos_token_id if model.tokenizer.bos_token_id is not None else model.tokenizer.pad_token_id
    pad_id = model.tokenizer.pad_token_id

    safe_labels = labels.clone()
    safe_labels[safe_labels == -100] = pad_id
    decoder_input_ids = torch.zeros_like(labels)
    decoder_input_ids[:, 1:] = safe_labels[:, :-1]
    decoder_input_ids[:, 0] = bos_id

    pixel_values = None
    if sample['pixel_values'] is not None:
        pv = sample['pixel_values']
        if isinstance(pv, dict):
            pixel_values = {k: v.unsqueeze(0).to(device) for k, v in pv.items()}

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            labels=labels,
            pixel_values=pixel_values
        )

    loss = outputs['loss'].item()
    logits = outputs['logits']

    print(f"   Loss: {loss:.4f}")
    print(f"   Logits shape: {logits.shape}")
    print(f"   Logits mean: {logits.mean().item():.4f}")
    print(f"   Logits std: {logits.std().item():.4f}")
    print(f"   Logits min/max: {logits.min().item():.4f} / {logits.max().item():.4f}")

    # 5. Logit 분석
    print("\n5. Logit 분석...")
    valid_mask = (labels != -100)
    valid_logits = logits[valid_mask]  # [num_valid, vocab_size]
    valid_labels_flat = labels[valid_mask]  # [num_valid]

    # Softmax 확률
    probs = F.softmax(valid_logits, dim=-1)

    # 정답 토큰의 확률
    correct_probs = probs[torch.arange(len(valid_labels_flat)), valid_labels_flat]

    print(f"   정답 토큰 확률 통계:")
    print(f"     Mean: {correct_probs.mean().item():.6f}")
    print(f"     Median: {correct_probs.median().item():.6f}")
    print(f"     Min: {correct_probs.min().item():.6f}")
    print(f"     Max: {correct_probs.max().item():.6f}")

    # Top-k 분석
    top5_probs, top5_ids = torch.topk(probs, k=5, dim=-1)
    print(f"\n   Top-5 예측 확률 (처음 10개 토큰):")
    for i in range(min(10, len(valid_labels_flat))):
        gt_token = dataset.tokenizer.decode([valid_labels_flat[i].item()])
        pred_tokens = [dataset.tokenizer.decode([tid]) for tid in top5_ids[i].tolist()]
        print(f"     [{i}] GT: '{gt_token}' (prob={correct_probs[i].item():.4f})")
        print(f"          Top5: {list(zip(pred_tokens, [f'{p:.4f}' for p in top5_probs[i].tolist()]))}")

    # 6. Embedding 분석
    print("\n6. Embedding 통계...")
    decoder_emb = model.cot_decoder.decoder_embedding.weight
    print(f"   Decoder embedding shape: {decoder_emb.shape}")
    print(f"   Decoder embedding mean: {decoder_emb.mean().item():.6f}")
    print(f"   Decoder embedding std: {decoder_emb.std().item():.6f}")

    pos_emb = model.cot_decoder.position_embedding.weight
    print(f"   Position embedding shape: {pos_emb.shape}")
    print(f"   Position embedding mean: {pos_emb.mean().item():.6f}")
    print(f"   Position embedding std: {pos_emb.std().item():.6f}")

    # 7. 진단
    print("\n" + "="*60)
    print("진단 결과:")
    print("="*60)

    if loss > 10:
        print("❌ CRITICAL: Loss > 10 (랜덤보다 나쁨)")
        print("   → 모델이 아예 학습하지 못하고 있음")
    elif loss > 7:
        print("⚠️  WARNING: Loss > 7 (거의 랜덤 수준)")
        print("   → 학습 초기 또는 심각한 문제")
    elif loss > 5:
        print("⚠️  WARNING: Loss > 5 (학습 매우 느림)")
    else:
        print("✓ OK: Loss < 5 (학습 진행 중)")

    if correct_probs.mean().item() < 0.01:
        print("❌ CRITICAL: 정답 토큰 평균 확률 < 1%")
        print("   → Embedding 초기화 또는 데이터 문제")
    elif correct_probs.mean().item() < 0.05:
        print("⚠️  WARNING: 정답 토큰 평균 확률 < 5%")
    else:
        print(f"✓ OK: 정답 토큰 평균 확률 = {correct_probs.mean().item()*100:.2f}%")

    if decoder_emb.std().item() < 0.01:
        print("❌ CRITICAL: Embedding std < 0.01 (너무 작음)")
        print("   → Logit 범위가 좁아서 학습 어려움")
    else:
        print(f"✓ OK: Embedding std = {decoder_emb.std().item():.4f}")

if __name__ == "__main__":
    main()
