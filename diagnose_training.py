#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Loss 정체 원인 진단 스크립트
"""

import torch
import numpy as np
from vla_cot_model import VLACoTModel, CoTConfig
from prepare_cot_dataset import prepare_dataloaders
from torchvision import transforms
from collections import defaultdict

def diagnose_training():
    print("=" * 80)
    print("Loss 정체 원인 진단")
    print("=" * 80)

    config = CoTConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 데이터 로드
    image_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    print("\n데이터 로딩 중...")
    train_loader, val_loader, dataset = prepare_dataloaders(
        reasoning_data_dir="/root/minivla_tg/VLA_C2/reasoning_data",
        episodes_dir="/root/minivla_tg/VLA_C2/episodes",
        image_transform=image_transform,
        batch_size=4,
        train_split=0.8
    )

    # 모델 로드
    print("\n모델 초기화 중...")
    model = VLACoTModel(config).to(device)

    # 1. 학습 가능한 파라미터 확인
    print("\n" + "=" * 80)
    print("1. 학습 가능한 파라미터 분석")
    print("=" * 80)

    total_params = 0
    trainable_params = 0
    decoder_params = 0
    lora_params = 0

    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
            if 'cot_decoder' in name:
                decoder_params += param.numel()
            elif 'lora' in name.lower():
                lora_params += param.numel()

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.2f}%)")
    print(f"  - Decoder parameters: {decoder_params:,}")
    print(f"  - LoRA parameters: {lora_params:,}")
    print(f"Frozen parameters: {total_params - trainable_params:,}")

    # 2. Gradient flow 확인
    print("\n" + "=" * 80)
    print("2. Gradient Flow 확인")
    print("=" * 80)

    model.train()

    # 샘플 배치로 forward + backward
    batch = next(iter(train_loader))
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    labels = batch['labels'].to(device)
    pixel_values = batch.get('pixel_values')
    if pixel_values is not None:
        pixel_values = pixel_values.to(device)

    decoder_input_ids = torch.zeros_like(labels)
    decoder_input_ids[:, 1:] = labels[:, :-1]
    decoder_input_ids[:, 0] = model.tokenizer.bos_token_id or model.tokenizer.pad_token_id

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        decoder_input_ids=decoder_input_ids,
        labels=labels,
        component_info=batch['components'],
        pixel_values=pixel_values
    )

    loss = outputs['loss']
    loss.backward()

    # Gradient 통계
    grad_stats = defaultdict(list)

    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            grad_norm = param.grad.norm().item()
            if 'cot_decoder' in name:
                grad_stats['decoder'].append(grad_norm)
            elif 'lora' in name.lower():
                grad_stats['lora'].append(grad_norm)
            else:
                grad_stats['other'].append(grad_norm)

    print(f"\nGradient 통계:")
    for module_type, grads in grad_stats.items():
        if grads:
            print(f"  {module_type}:")
            print(f"    Mean: {np.mean(grads):.6f}")
            print(f"    Max: {np.max(grads):.6f}")
            print(f"    Min: {np.min(grads):.6f}")
            print(f"    Count: {len(grads)}")

    # Gradient가 너무 작은지 확인
    all_grads = []
    for grads in grad_stats.values():
        all_grads.extend(grads)

    if all_grads:
        avg_grad = np.mean(all_grads)
        if avg_grad < 1e-6:
            print(f"\n⚠️  WARNING: Gradient가 너무 작습니다! (평균: {avg_grad:.10f})")
            print("    → Vanishing gradient 문제 가능성")
        elif avg_grad > 100:
            print(f"\n⚠️  WARNING: Gradient가 너무 큽니다! (평균: {avg_grad:.10f})")
            print("    → Exploding gradient 문제 가능성")

    # 3. 데이터 품질 확인
    print("\n" + "=" * 80)
    print("3. 데이터 품질 확인")
    print("=" * 80)

    model.eval()

    with torch.no_grad():
        # 입력 텍스트
        input_text = model.tokenizer.decode(input_ids[0], skip_special_tokens=True)
        target_text = model.tokenizer.decode(labels[0], skip_special_tokens=True)

        print(f"\n입력 길이: {(input_ids[0] != model.tokenizer.pad_token_id).sum().item()} 토큰")
        print(f"출력 길이: {(labels[0] != -100).sum().item()} 토큰")

        print(f"\n입력 예시:")
        print(input_text[:200] + "...")

        print(f"\n출력 예시:")
        print(target_text[:300] + "...")

        # 출력에 action 토큰이 있는지 확인
        if 'action' in target_text.lower():
            print("\n✓ Action 토큰이 출력에 포함되어 있습니다")
        else:
            print("\n⚠️  WARNING: Action 토큰이 출력에 없습니다!")

    # 4. Top-k Accuracy 확인
    print("\n" + "=" * 80)
    print("4. Top-k Accuracy 확인 (10개 샘플)")
    print("=" * 80)

    model.eval()
    topk_accuracies = {1: [], 5: [], 10: [], 20: []}

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= 10:
                break

            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            pixel_values = batch.get('pixel_values')
            if pixel_values is not None:
                pixel_values = pixel_values.to(device)

            decoder_input_ids = torch.zeros_like(labels)
            decoder_input_ids[:, 1:] = labels[:, :-1]
            decoder_input_ids[:, 0] = model.tokenizer.bos_token_id or model.tokenizer.pad_token_id

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                labels=labels,
                component_info=batch['components'],
                pixel_values=pixel_values
            )

            logits = outputs['logits']  # [B, seq_len, vocab_size]
            probs = torch.softmax(logits, dim=-1)  # [B, seq_len, vocab_size]

            # 배치의 각 샘플에 대해
            for b in range(logits.size(0)):
                valid_positions = (labels[b] != -100)
                total_valid = valid_positions.sum().item()

                if total_valid == 0:
                    continue

                for k in [1, 5, 10, 20]:
                    topk_ids = torch.topk(probs[b], k=k, dim=-1).indices  # [seq_len, k]
                    target_expanded = labels[b].unsqueeze(-1).expand(-1, k)  # [seq_len, k]
                    in_topk = (topk_ids == target_expanded).any(dim=-1)  # [seq_len]
                    in_topk_valid = in_topk & valid_positions
                    accuracy = in_topk_valid.sum().item() / total_valid * 100
                    topk_accuracies[k].append(accuracy)

    print(f"\nTop-k Accuracy (평균):")
    for k in [1, 5, 10, 20]:
        avg_acc = np.mean(topk_accuracies[k]) if topk_accuracies[k] else 0
        print(f"  Top-{k:2d}: {avg_acc:6.2f}%")

    # Top-1 accuracy가 낮으면 경고
    top1_avg = np.mean(topk_accuracies[1]) if topk_accuracies[1] else 0
    if top1_avg < 5:
        print(f"\n⚠️  WARNING: Top-1 accuracy가 매우 낮습니다! ({top1_avg:.2f}%)")
        print("    → 모델이 제대로 학습하지 못하고 있습니다")
    elif top1_avg < 20:
        print(f"\n⚠️  WARNING: Top-1 accuracy가 낮습니다 ({top1_avg:.2f}%)")
        print("    → 학습이 느리게 진행되고 있습니다")

    # 5. 토큰 분포 확인
    print("\n" + "=" * 80)
    print("5. 예측 토큰 분포 확인")
    print("=" * 80)

    with torch.no_grad():
        batch = next(iter(val_loader))
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        pixel_values = batch.get('pixel_values')
        if pixel_values is not None:
            pixel_values = pixel_values.to(device)

        decoder_input_ids = torch.zeros_like(labels)
        decoder_input_ids[:, 1:] = labels[:, :-1]
        decoder_input_ids[:, 0] = model.tokenizer.bos_token_id or model.tokenizer.pad_token_id

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            labels=labels,
            component_info=batch['components'],
            pixel_values=pixel_values
        )

        logits = outputs['logits'][0]  # [seq_len, vocab_size]
        probs = torch.softmax(logits, dim=-1)

        # 각 위치에서 가장 확률이 높은 토큰
        predicted_ids = torch.argmax(logits, dim=-1)

        # Entropy 계산 (낮으면 confident, 높으면 uncertain)
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
        avg_entropy = entropy.mean().item()

        print(f"\n평균 Entropy: {avg_entropy:.4f}")
        if avg_entropy > 8:
            print(f"⚠️  WARNING: Entropy가 높습니다 → 모델이 불확실합니다")

        # 가장 자주 예측되는 토큰들
        unique_preds, counts = torch.unique(predicted_ids, return_counts=True)
        top_5_indices = torch.argsort(counts, descending=True)[:5]

        print(f"\n가장 자주 예측되는 토큰 Top-5:")
        for i, idx in enumerate(top_5_indices):
            token_id = unique_preds[idx].item()
            count = counts[idx].item()
            token_str = model.tokenizer.decode([token_id])
            print(f"  {i+1}. '{token_str}' (ID: {token_id}, {count}회)")

        # 같은 토큰만 반복 예측하는지 확인
        if counts[top_5_indices[0]].item() / predicted_ids.numel() > 0.5:
            print(f"\n⚠️  WARNING: 한 토큰이 50% 이상 예측됩니다")
            print("    → 모델이 다양한 토큰을 생성하지 못하고 있습니다")

    # 6. Loss 구성 요소 확인
    print("\n" + "=" * 80)
    print("6. Loss 구성 요소 확인")
    print("=" * 80)

    with torch.no_grad():
        batch = next(iter(val_loader))
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        pixel_values = batch.get('pixel_values')
        if pixel_values is not None:
            pixel_values = pixel_values.to(device)

        decoder_input_ids = torch.zeros_like(labels)
        decoder_input_ids[:, 1:] = labels[:, :-1]
        decoder_input_ids[:, 0] = model.tokenizer.bos_token_id or model.tokenizer.pad_token_id

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            labels=labels,
            component_info=batch['components'],
            pixel_values=pixel_values
        )

        loss = outputs['loss']
        print(f"\nTotal Loss: {loss.item():.4f}")

        # Perplexity 계산
        perplexity = torch.exp(loss).item()
        print(f"Perplexity: {perplexity:.2f}")

        if perplexity > 100:
            print(f"⚠️  WARNING: Perplexity가 매우 높습니다 ({perplexity:.2f})")
            print("    → 모델이 출력 시퀀스를 잘 예측하지 못하고 있습니다")

    # 7. 결론 및 권장사항
    print("\n" + "=" * 80)
    print("7. 진단 결론 및 권장사항")
    print("=" * 80)

    issues = []

    if trainable_params / total_params < 0.001:
        issues.append("학습 가능한 파라미터 비율이 매우 낮습니다 (LoRA rank 증가 권장)")

    if all_grads and np.mean(all_grads) < 1e-6:
        issues.append("Vanishing gradient 문제 (learning rate 증가 권장)")

    if top1_avg < 10:
        issues.append("Top-1 accuracy가 매우 낮습니다 (모델 구조 또는 데이터 확인 필요)")

    if avg_entropy > 8:
        issues.append("높은 entropy (모델이 불확실, 학습 더 필요)")

    if perplexity > 100:
        issues.append("높은 perplexity (출력 예측 어려움)")

    if issues:
        print("\n🔴 발견된 문제:")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")

        print("\n💡 권장사항:")
        if "vanishing gradient" in str(issues).lower():
            print("  - Learning rate를 10배 증가 (5e-4 → 5e-3)")
        if "top-1 accuracy" in str(issues).lower():
            print("  - 데이터셋 크기 확인 (너무 작으면 overfitting)")
            print("  - Decoder 레이어 수 감소 (2층 → 1층)")
            print("  - Max length 감소 (512 → 256)")
        if "lora rank" in str(issues).lower():
            print("  - LoRA rank 증가 (16 → 32 또는 64)")
        if "entropy" in str(issues).lower() or "perplexity" in str(issues).lower():
            print("  - 더 오래 학습 필요")
            print("  - Label smoothing 적용")
    else:
        print("\n✅ 심각한 문제가 발견되지 않았습니다")
        print("   Loss가 1.8에서 정체되는 것은 정상일 수 있습니다")
        print("   더 오래 학습하거나 hyperparameter 조정이 필요할 수 있습니다")

if __name__ == "__main__":
    diagnose_training()
