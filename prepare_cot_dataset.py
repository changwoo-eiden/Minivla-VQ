#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VLA + LoRA CoT 학습을 위한 데이터셋 준비
step_reasoning의 모든 컴포넌트를 학습 대상으로 포함
"""

import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
import re
import pickle
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm

class VLAStepReasoningDataset(Dataset):
    """VLA CoT 학습을 위한 전체 step_reasoning 데이터셋"""

    def __init__(self, reasoning_data_dir, episodes_dir=None,
                 tokenizer_name="/root/minivla_tg/qwen-model",
                 image_transform=None, image_size=224, max_files=None):
        # reasoning_data 디렉토리 (A6000 서버용 /root 경로)
        self.reasoning_dir = reasoning_data_dir  # "/root/minivla_tg/VLA_C2/reasoning_data"
        self.episodes_dir = episodes_dir  # 새로 추가
        self.image_size = image_size      # 새로 추가
        self.image_transform = image_transform  # 새로 추가
        self.max_files = max_files  # 🔍 DEBUG: 파일 개수 제한

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=True)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 🔥 Special tokens 추가 (Model과 동일하게)
        self._add_special_tokens()

        # PKL 파일 로드
        self.episode_data = self._load_episode_data()

        self.data_samples = self._load_data()

    def _add_special_tokens(self):
        """모델과 동일한 순서로 토큰 추가: 256 extra action → 16 CoT tags → 1024 VQ-VAE"""

        # 1) 모델(Qwen25LLMBackbone)과 동일하게 256개 extra action token 먼저 추가
        extra_action_tokens = [f"<|extra_{i}|>" for i in range(256)]
        num_extra = self.tokenizer.add_tokens(extra_action_tokens)
        print(f"  Added {num_extra} extra action tokens (matching VLA model)")

        # 2) CoT 태그 (16개) + VQ-VAE 토큰 (1024개)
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
        vqvae_tokens = [f'<vqvae_{i}>' for i in range(1024)]
        cot_special_tokens.extend(vqvae_tokens)

        num_added = self.tokenizer.add_special_tokens({
            'additional_special_tokens': cot_special_tokens
        })

        print(f"  Added {num_added} CoT/VQ-VAE special tokens")
        print(f"  Final vocab size: {len(self.tokenizer)}")

    def _load_episode_data(self):
        """PKL 파일들을 로드하여 딕셔너리로 저장"""
        episode_data = {}

        if self.episodes_dir is None:
            return episode_data

        episode_files = sorted(Path(self.episodes_dir).glob("episode_*.pkl"))

        # 🔍 DEBUG: 파일 개수 제한
        if self.max_files is not None:
            episode_files = episode_files[:self.max_files]
            print(f"🔍 DEBUG: Loading only first {self.max_files} episode files")

        for pkl_file in tqdm(episode_files, desc="Loading episode data"):
            episode_id = pkl_file.stem  # "episode_000000"

            with open(pkl_file, 'rb') as f:
                data = pickle.load(f)  # list of dicts
                episode_data[episode_id] = data

        print(f"Loaded {len(episode_data)} episode PKL files")
        return episode_data

    def _load_data(self):
        """reasoning_data 로드 및 전처리"""
        samples = []
        samples_with_images = 0
        samples_without_images = 0

        # 파일 리스트 생성
        json_files = sorted([f for f in os.listdir(self.reasoning_dir) if f.endswith('_step_reasoning.json')])

        # 🔍 DEBUG: 파일 개수 제한
        if self.max_files is not None:
            json_files = json_files[:self.max_files]
            print(f"🔍 DEBUG: Loading only first {self.max_files} reasoning files")

        print(f"Found {len(json_files)} step_reasoning files")

        for file_name in tqdm(json_files, desc="Loading reasoning data"):
            file_path = os.path.join(self.reasoning_dir, file_name)

            with open(file_path, 'r') as f:
                data = json.load(f)

            # 각 step에 대해 학습 샘플 생성
            for step_id, step_content in data['step_reasoning'].items():
                sample = self._process_step(data, step_id, step_content)
                if sample:
                    samples.append(sample)
                    # 이미지 통계
                    if sample['pixel_values'] is not None:
                        samples_with_images += 1
                    else:
                        samples_without_images += 1

        print(f"Total samples loaded: {len(samples)}")
        print(f"  - Samples with images: {samples_with_images}")
        print(f"  - Samples without images: {samples_without_images}")

        # 첫 번째 샘플의 이미지 확인
        if samples_with_images > 0:
            for sample in samples:
                if sample['pixel_values'] is not None:
                    front_img = sample['pixel_values']['front']
                    gripper_img = sample['pixel_values']['gripper']
                    print(f"  Front image: {type(front_img).__name__}, size: {front_img.size}")
                    print(f"  Gripper image: {type(gripper_img).__name__}, size: {gripper_img.size}")
                    print(f"  (Individual 224x224 PIL images, transform applied in __getitem__)")
                    break

        return samples
    
    def _extract_all_components(self, step_content):
        """step_reasoning의 모든 컴포넌트 추출"""
        components = {}
        
        # 모든 XML 태그 추출
        patterns = {
            'bboxes': r'<bboxes>(.*?)</bboxes>',
            'task': r'<task>(.*?)</task>',
            'plan': r'<plan>(.*?)</plan>',
            'subtask': r'<subtask>(.*?)</subtask>',
            'subtask_reason': r'<subtask_reason>(.*?)</subtask_reason>',
            'move': r'<move>(.*?)</move>',
            'move_reason': r'<move_reason>(.*?)</move_reason>',
            'action': r'<action>(.*?)</action>'
        }
        
        for key, pattern in patterns.items():
            match = re.search(pattern, step_content, re.DOTALL)
            components[key] = match.group(1).strip() if match else ""
        
        return components

    def _process_images(self, episode_id, step_id):
        """Front + Gripper 이미지를 각각 개별 PIL 이미지로 반환 (2장)"""
        if episode_id not in self.episode_data:
            return None

        episode_steps = self.episode_data[episode_id]
        step_idx = int(step_id)

        if step_idx >= len(episode_steps):
            return None

        step_data = episode_steps[step_idx]

        # Front 이미지
        front_image = step_data.get('image_front')
        if front_image is None:
            return None
        if isinstance(front_image, np.ndarray):
            front_image = Image.fromarray(front_image)
        front_image = front_image.convert('RGB').resize((self.image_size, self.image_size))

        # Gripper 이미지
        gripper_image = step_data.get('image_gripper')
        if gripper_image is None:
            return None
        if isinstance(gripper_image, np.ndarray):
            gripper_image = Image.fromarray(gripper_image)
        gripper_image = gripper_image.convert('RGB').resize((self.image_size, self.image_size))

        return {'front': front_image, 'gripper': gripper_image}  # 개별 PIL Image

    def _convert_action_to_vqvae_tokens(self, action_str):
        """
        Action 문자열(Qwen token IDs)을 VQ-VAE special tokens로 변환

        Args:
            action_str: "152474,152470,152077,..." 형식의 문자열 (Qwen tokenizer IDs)

        Returns:
            "<vqvae_793><vqvae_789><vqvae_396>..." 형식의 문자열
        """
        # 빈 문자열이면 그대로 반환
        if not action_str or action_str.strip() == "":
            return ""

        try:
            # 콤마로 분리하여 Qwen 토큰 ID 추출
            qwen_token_ids = [int(x.strip()) for x in action_str.split(',') if x.strip().isdigit()]

            # Qwen token ID → VQ-VAE code 역변환
            # 매핑: <vqvae_i> -> token_id = 151681 + i
            # 역변환: vq_code = token_id - 151681
            VQ_VAE_TOKEN_START = 151681  # 151643 (base) + 22 (existing) + 16 (CoT tags)
            vq_codes = [tid - VQ_VAE_TOKEN_START for tid in qwen_token_ids]

            # Clamp to valid range [0, 1023]
            vq_codes = [max(0, min(1023, code)) for code in vq_codes]

            # VQ-VAE special tokens로 변환
            vqvae_tokens = [f"<vqvae_{code}>" for code in vq_codes]

            return "".join(vqvae_tokens)
        except Exception as e:
            print(f"⚠️  Warning: Failed to parse action tokens: {action_str}, error: {e}")
            return ""  # 파싱 실패 시 빈 문자열 반환

    def _process_step(self, data, step_id, step_content):
        """단일 step 처리"""
        try:
            # 모든 컴포넌트 추출
            components = self._extract_all_components(step_content)

            # 입력 텍스트: instruction + task + plan (context)
            instruction = data.get('instruction', '')
            input_text = f"Instruction: {instruction}"

            # Action을 VQ-VAE special tokens로 변환
            action_vqvae = self._convert_action_to_vqvae_tokens(components['action'])

            # 출력 텍스트: 모든 컴포넌트를 순서대로 (special tokens 사용)
            output_parts = []
            output_parts.append(f"<bboxes>{components['bboxes']}</bboxes>")
            output_parts.append(f"<task>{components['task']}</task>")
            output_parts.append(f"<plan>{components['plan']}</plan>")
            output_parts.append(f"<subtask>{components['subtask']}</subtask>")
            output_parts.append(f"<subtask_reason>{components['subtask_reason']}</subtask_reason>")
            output_parts.append(f"<move>{components['move']}</move>")
            output_parts.append(f"<move_reason>{components['move_reason']}</move_reason>")
            output_parts.append(f"<action>{action_vqvae}</action>")  # VQ-VAE tokens

            output_text = "\n".join(output_parts)

            # 이미지 처리 추가
            episode_id = data['episode']
            pixel_values = self._process_images(episode_id, step_id)

            return {
                'episode': data['episode'],
                'step_id': step_id,
                'input_text': input_text,
                'output_text': output_text,
                'components': components,
                'instruction': instruction,
                'pixel_values': pixel_values  # 새로 추가
            }
            
        except Exception as e:
            print(f"Error processing step {step_id}: {e}")
            return None
    
    def __len__(self):
        return len(self.data_samples)
    
    def __getitem__(self, idx):
        sample = self.data_samples[idx]

        # 입력 텍스트 토크나이징 (instruction: ~50 토큰)
        input_encoding = self.tokenizer(
            sample['input_text'],
            max_length=256,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # 출력 텍스트 토크나이징 (CoT ~630 토큰 + VQ-VAE 여유)
        output_encoding = self.tokenizer(
            sample['output_text'],
            max_length=1024,  # 증가: 768 → 1024
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # 패딩 토큰을 -100으로 마스킹 (CE loss에서 무시되도록)
        label_ids = output_encoding['input_ids'].squeeze()
        label_ids[label_ids == self.tokenizer.pad_token_id] = -100

        # 🔒 SAFETY: vocab_size 범위 검증 및 클램핑
        vocab_size = len(self.tokenizer)
        valid_mask = (label_ids != -100)
        if valid_mask.any():
            invalid_mask = valid_mask & ((label_ids < 0) | (label_ids >= vocab_size))
            if invalid_mask.any():
                invalid_ids = label_ids[invalid_mask].unique()
                print(f"⚠️ WARNING [Episode {sample['episode']}, Step {sample['step_id']}]: "
                      f"Invalid token IDs detected: {invalid_ids.tolist()}, vocab_size={vocab_size}")
                # 범위 벗어난 값을 pad token으로 치환
                label_ids = torch.where(invalid_mask, -100, label_ids)

        # 이미지 transform 적용: front/gripper 각각 개별 처리
        # pixel_values_front: Dict{"dino": [3,H,W], "siglip": [3,H,W]}
        # pixel_values_gripper: Dict{"dino": [3,H,W], "siglip": [3,H,W]}
        pixel_values_front = None
        pixel_values_gripper = None
        if sample['pixel_values'] is not None:
            front_img = sample['pixel_values']['front']
            gripper_img = sample['pixel_values']['gripper']

            if self.image_transform is not None:
                pv_front = self.image_transform(front_img)
                pv_gripper = self.image_transform(gripper_img)
                if not isinstance(pv_front, dict):
                    import torchvision.transforms as T
                    pv_front = {"dino": T.ToTensor()(front_img), "siglip": T.ToTensor()(front_img)}
                    pv_gripper = {"dino": T.ToTensor()(gripper_img), "siglip": T.ToTensor()(gripper_img)}
                pixel_values_front = pv_front
                pixel_values_gripper = pv_gripper
            else:
                import torchvision.transforms as T
                pixel_values_front = {"dino": T.ToTensor()(front_img), "siglip": T.ToTensor()(front_img)}
                pixel_values_gripper = {"dino": T.ToTensor()(gripper_img), "siglip": T.ToTensor()(gripper_img)}

        return {
            'episode': sample['episode'],
            'step_id': sample['step_id'],
            'input_ids': input_encoding['input_ids'].squeeze(),
            'attention_mask': input_encoding['attention_mask'].squeeze(),
            'labels': label_ids,
            'decoder_attention_mask': output_encoding['attention_mask'].squeeze(),
            'components': sample['components'],
            'instruction': sample['instruction'],
            'pixel_values_front': pixel_values_front,
            'pixel_values_gripper': pixel_values_gripper,
        }

def prepare_dataloaders(reasoning_data_dir, episodes_dir=None,
                       image_transform=None, batch_size=4, train_split=0.8, max_files=None):
    """학습/검증 데이터로더 준비"""

    print("Loading dataset...")
    dataset = VLAStepReasoningDataset(
        reasoning_data_dir,
        episodes_dir=episodes_dir,
        image_transform=image_transform,
        max_files=max_files  # 🔍 DEBUG: 파일 개수 제한
    )
    print(f"Dataset loaded: {len(dataset)} samples")
    
    # 학습/검증 분할
    total_size = len(dataset)
    train_size = int(total_size * train_split)
    val_size = total_size - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    # collate_fn 정의
    def collate_fn(batch):
        """배치 정리 (front/gripper 개별 pixel_values 지원)"""
        episode = [item['episode'] for item in batch]
        step_id = [item['step_id'] for item in batch]
        input_ids = torch.stack([item['input_ids'] for item in batch])
        attention_mask = torch.stack([item['attention_mask'] for item in batch])
        labels = torch.stack([item['labels'] for item in batch])
        decoder_attention_mask = torch.stack([item['decoder_attention_mask'] for item in batch])
        components = [item['components'] for item in batch]
        instruction = [item['instruction'] for item in batch]

        # pixel_values_front / pixel_values_gripper 개별 처리
        def _stack_pixel_values(pv_list):
            if all(pv is not None for pv in pv_list):
                if isinstance(pv_list[0], dict):
                    return {k: torch.stack([pv[k] for pv in pv_list]) for k in pv_list[0].keys()}
                else:
                    return torch.stack(pv_list)
            return None

        pixel_values_front = _stack_pixel_values([item['pixel_values_front'] for item in batch])
        pixel_values_gripper = _stack_pixel_values([item['pixel_values_gripper'] for item in batch])

        return {
            'episode': episode,
            'step_id': step_id,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'decoder_attention_mask': decoder_attention_mask,
            'components': components,
            'instruction': instruction,
            'pixel_values_front': pixel_values_front,
            'pixel_values_gripper': pixel_values_gripper,
        }

    # 데이터로더 생성 (num_workers=0: DinoSigLIPImageTransform 직렬화 이슈 방지)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    return train_loader, val_loader, dataset

if __name__ == "__main__":
    # 테스트 (A6000 서버용 /root 경로)
    reasoning_dir = "/root/minivla_tg/VLA_C2/reasoning_data"
    
    try:
        train_loader, val_loader, dataset = prepare_dataloaders(reasoning_dir, batch_size=2)
        
        print(f"Dataset size: {len(dataset)}")
        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        
        # 샘플 확인
        for batch in train_loader:
            print(f"Input IDs shape: {batch['input_ids'].shape}")
            print(f"Labels shape: {batch['labels'].shape}")
            
            sample_input = dataset.tokenizer.decode(batch['input_ids'][0], skip_special_tokens=True)
            sample_output = dataset.tokenizer.decode(batch['labels'][0], skip_special_tokens=True)
            
            print(f"Sample input:\n{sample_input}")
            print(f"\nSample output:\n{sample_output}")
            break
            
    except Exception as e:
        print(f"Error: {e}")
        print("Please check if the reasoning_data directory exists and contains valid JSON files.")
