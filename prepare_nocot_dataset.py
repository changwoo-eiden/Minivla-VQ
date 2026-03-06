#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VLA Non-CoT 학습을 위한 데이터셋 준비
- 토큰 추가 없이 기존 Qwen vocab 사용
- Top-256 VQ-VAE 코드를 Qwen vocab 맨 뒤 256개 ID에 매핑
- 시퀀스: instruction_tokens + action_tokens(8)
- Labels: -100(instruction) + 0~255(action index)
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


VQ_VAE_TOKEN_START = 151681  # legacy reasoning 포맷: (VQ code + 151681)


class VLAActionOnlyDataset(Dataset):
    """VLA Non-CoT 학습: instruction → action token 직접 예측"""

    def __init__(self, reasoning_data_dir, episodes_dir=None,
                 tokenizer_name="/root/minivla_tg/qwen-model",
                 tokenizer=None,
                 image_transform=None, image_size=224, max_files=None,
                 code_mapping_path="/root/minivla_tg/vqvae_code_mapping.json"):
        self.reasoning_dir = reasoning_data_dir
        self.episodes_dir = episodes_dir
        self.image_size = image_size
        self.image_transform = image_transform
        self.max_files = max_files
        self.max_seq_length = 280

        if tokenizer is not None:
            self.tokenizer = tokenizer
            tokenizer_src = "provided tokenizer"
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_name, local_files_only=True
            )
            tokenizer_src = f"path: {tokenizer_name}"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(
            f"  Tokenizer vocab size: {len(self.tokenizer)} "
            f"(source: {tokenizer_src})"
        )

        # VQ-VAE 코드 매핑 로드
        self._load_code_mapping(code_mapping_path)

        # PKL 에피소드 데이터 로드
        self.episode_data = self._load_episode_data()

        # 학습 샘플 로드
        self.data_samples = self._load_data()

    def _load_code_mapping(self, code_mapping_path):
        """top-256 VQ-VAE 코드 매핑 로드"""
        with open(code_mapping_path) as f:
            mapping_data = json.load(f)

        self.vqvae_to_index = {
            int(k): v for k, v in mapping_data["vqvae_to_index"].items()
        }
        self.index_to_qwen_id = {
            int(k): v for k, v in mapping_data["index_to_qwen_token_id"].items()
        }
        vocab_size = len(self.tokenizer)
        top_k = int(mapping_data["top_k"])

        # 매핑 파일의 token id가 현재 tokenizer vocab을 벗어나면 자동 재매핑
        if self.index_to_qwen_id:
            loaded_min = min(self.index_to_qwen_id.values())
            loaded_max = max(self.index_to_qwen_id.values())
        else:
            loaded_min, loaded_max = -1, -1
        if loaded_min < 0 or loaded_max >= vocab_size:
            new_end = vocab_size - 1
            new_start = new_end - (top_k - 1)
            print(
                "  WARNING: mapping token range out of tokenizer vocab. "
                f"loaded={loaded_min}~{loaded_max}, vocab_size={vocab_size}. "
                f"Using {new_start}~{new_end} instead."
            )
            self.index_to_qwen_id = {
                i: new_end - i for i in range(top_k)
            }

        self.qwen_id_to_index = {
            v: k for k, v in self.index_to_qwen_id.items()
        }
        self.fallback_mapping = {
            int(k): v for k, v in mapping_data["fallback_mapping"].items()
        }
        self.num_action_classes = top_k
        self.action_qwen_min = min(self.index_to_qwen_id.values())
        self.action_qwen_max = max(self.index_to_qwen_id.values())

        print(f"  Code mapping loaded: top-{self.num_action_classes}, "
              f"coverage: {mapping_data['coverage_percent']:.2f}%, "
              f"fallback: {len(self.fallback_mapping)} codes, "
              f"action token range: {self.action_qwen_min}~{self.action_qwen_max}")

    def _vq_code_to_action_index(self, vq_code):
        """VQ code(0~1023)를 action index(0~255)로 변환"""
        if vq_code in self.vqvae_to_index:
            return self.vqvae_to_index[vq_code]
        if vq_code in self.fallback_mapping:
            mapped_code = self.fallback_mapping[vq_code]
            return self.vqvae_to_index[mapped_code]
        return None

    def _token_id_to_action_index(self, token_id):
        """action 문자열의 token_id를 action index(0~255)로 정규화

        지원 포맷:
        1) 현재 매핑된 Qwen action token id (mapping 기준 동적 범위)
        2) 예전 매핑 token id (151920-idx 또는 151935-idx)
        3) legacy VQ token id (151681~152704)
        4) raw VQ code (0~1023)
        """
        # 1) 이미 매핑된 Qwen action token
        if token_id in self.qwen_id_to_index:
            return self.qwen_id_to_index[token_id]

        # 1-1) 예전 매핑 호환: index -> (151920 - index)
        if 151665 <= token_id <= 151920:
            idx = 151920 - token_id
            if 0 <= idx < self.num_action_classes:
                return idx

        # 1-2) 더 예전 매핑 호환: index -> (151935 - index)
        if 151680 <= token_id <= 151935:
            idx = 151935 - token_id
            if 0 <= idx < self.num_action_classes:
                return idx

        # 2) legacy token -> VQ code
        if VQ_VAE_TOKEN_START <= token_id <= VQ_VAE_TOKEN_START + 1023:
            vq_code = token_id - VQ_VAE_TOKEN_START
            return self._vq_code_to_action_index(vq_code)

        # 3) raw VQ code
        if 0 <= token_id <= 1023:
            return self._vq_code_to_action_index(token_id)

        return None

    def _load_episode_data(self):
        """PKL 파일들을 로드"""
        episode_data = {}
        if self.episodes_dir is None:
            return episode_data

        episode_files = sorted(Path(self.episodes_dir).glob("episode_*.pkl"))
        if self.max_files is not None:
            episode_files = episode_files[:self.max_files]
            print(f"  DEBUG: Loading only first {self.max_files} episode files")

        for pkl_file in tqdm(episode_files, desc="Loading episode data"):
            episode_id = pkl_file.stem
            with open(pkl_file, 'rb') as f:
                data = pickle.load(f)
                episode_data[episode_id] = data

        print(f"Loaded {len(episode_data)} episode PKL files")
        return episode_data

    def _load_data(self):
        """reasoning_data 로드 (action만 사용)"""
        samples = []
        samples_with_images = 0
        samples_without_images = 0

        json_files = sorted([
            f for f in os.listdir(self.reasoning_dir)
            if f.endswith('_step_reasoning.json')
        ])
        if self.max_files is not None:
            json_files = json_files[:self.max_files]
            print(f"  DEBUG: Loading only first {self.max_files} reasoning files")

        print(f"Found {len(json_files)} step_reasoning files")

        for file_name in tqdm(json_files, desc="Loading reasoning data"):
            file_path = os.path.join(self.reasoning_dir, file_name)
            with open(file_path, 'r') as f:
                data = json.load(f)

            for step_id, step_content in data['step_reasoning'].items():
                sample = self._process_step(data, step_id, step_content)
                if sample:
                    samples.append(sample)
                    if sample['pixel_values'] is not None:
                        samples_with_images += 1
                    else:
                        samples_without_images += 1

        print(f"Total samples loaded: {len(samples)}")
        print(f"  - With images: {samples_with_images}")
        print(f"  - Without images: {samples_without_images}")
        return samples

    def _extract_action(self, step_content):
        """step_reasoning에서 action 컴포넌트만 추출"""
        match = re.search(r'<action>(.*?)</action>', step_content, re.DOTALL)
        return match.group(1).strip() if match else ""

    def _convert_action_to_mapped_tokens(self, action_str):
        """Action 문자열 → top-256 매핑된 (Qwen token IDs, label indices)

        Returns:
            action_token_ids: list[int] - Qwen token IDs (input_ids 임베딩용)
            action_label_indices: list[int] - 0~255 (action_head CE loss용)
            None, None: 파싱 실패 시
        """
        if not action_str or action_str.strip() == "":
            return None, None

        try:
            raw_token_ids = [
                int(x.strip()) for x in action_str.split(',')
                if x.strip().isdigit()
            ]

            action_label_indices = []
            for tid in raw_token_ids:
                idx = self._token_id_to_action_index(tid)
                if idx is None:
                    return None, None
                action_label_indices.append(idx)

            action_token_ids = [
                self.index_to_qwen_id[idx] for idx in action_label_indices
            ]
            return action_token_ids, action_label_indices

        except Exception as e:
            print(f"  Warning: Failed to parse action: {action_str}, error: {e}")
            return None, None

    def _process_images(self, episode_id, step_id):
        """Front + Gripper 이미지를 PIL 이미지로 반환"""
        if episode_id not in self.episode_data:
            return None

        episode_steps = self.episode_data[episode_id]
        step_idx = int(step_id)
        if step_idx >= len(episode_steps):
            return None

        step_data = episode_steps[step_idx]

        front_image = step_data.get('image_front')
        if front_image is None:
            return None
        if isinstance(front_image, np.ndarray):
            front_image = Image.fromarray(front_image)
        front_image = front_image.convert('RGB').resize(
            (self.image_size, self.image_size)
        )

        gripper_image = step_data.get('image_gripper')
        if gripper_image is None:
            return None
        if isinstance(gripper_image, np.ndarray):
            gripper_image = Image.fromarray(gripper_image)
        gripper_image = gripper_image.convert('RGB').resize(
            (self.image_size, self.image_size)
        )

        return {'front': front_image, 'gripper': gripper_image}

    def _process_step(self, data, step_id, step_content):
        """단일 step 처리 — action을 top-256 매핑 후 저장"""
        try:
            action_raw = self._extract_action(step_content)
            action_token_ids, action_label_indices = \
                self._convert_action_to_mapped_tokens(action_raw)
            if action_token_ids is None:
                return None

            instruction = data.get('instruction', '')
            input_text = f"Instruction: {instruction}"

            episode_id = data['episode']
            pixel_values = self._process_images(episode_id, step_id)

            return {
                'episode': data['episode'],
                'step_id': step_id,
                'input_text': input_text,
                'action_token_ids': action_token_ids,
                'action_label_indices': action_label_indices,
                'instruction': instruction,
                'pixel_values': pixel_values,
            }
        except Exception as e:
            print(f"Error processing step {step_id}: {e}")
            return None

    def __len__(self):
        return len(self.data_samples)

    def __getitem__(self, idx):
        sample = self.data_samples[idx]

        # Instruction 토크나이징 (Qwen2.5: bos=None, 텍스트만)
        input_tokens = self.tokenizer(
            sample['input_text'],
            add_special_tokens=True,
            truncation=True,
            max_length=256,
        )

        # 시퀀스: instruction_tokens + action_token_ids(8)
        full_input_ids = input_tokens['input_ids'] + sample['action_token_ids']
        num_instruction = len(input_tokens['input_ids'])

        # Labels: instruction = -100, action = 0~255
        full_labels = [-100] * num_instruction + sample['action_label_indices']

        # 고정 길이로 패딩
        total_len = len(full_input_ids)
        pad_length = self.max_seq_length - total_len

        if pad_length > 0:
            full_input_ids = full_input_ids + [self.tokenizer.pad_token_id] * pad_length
            full_labels = full_labels + [-100] * pad_length
            full_attention_mask = [1] * total_len + [0] * pad_length
        else:
            full_input_ids = full_input_ids[:self.max_seq_length]
            full_labels = full_labels[:self.max_seq_length]
            full_attention_mask = [1] * self.max_seq_length

        input_ids = torch.tensor(full_input_ids, dtype=torch.long)
        attention_mask = torch.tensor(full_attention_mask, dtype=torch.long)
        labels = torch.tensor(full_labels, dtype=torch.long)

        # input_ids vocab 범위 검증 (action token IDs는 mapping 기반 동적 범위)
        qwen_vocab_size = len(self.tokenizer)
        if input_ids.max().item() >= qwen_vocab_size or input_ids.min().item() < 0:
            print(f"  WARNING [{sample['episode']}, Step {sample['step_id']}]: "
                  f"input_ids out of range, clamping")
            input_ids = torch.clamp(input_ids, 0, qwen_vocab_size - 1)

        # 이미지 transform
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
                    pv_front = {"dino": T.ToTensor()(front_img),
                                "siglip": T.ToTensor()(front_img)}
                    pv_gripper = {"dino": T.ToTensor()(gripper_img),
                                  "siglip": T.ToTensor()(gripper_img)}
                pixel_values_front = pv_front
                pixel_values_gripper = pv_gripper
            else:
                import torchvision.transforms as T
                pixel_values_front = {"dino": T.ToTensor()(front_img),
                                      "siglip": T.ToTensor()(front_img)}
                pixel_values_gripper = {"dino": T.ToTensor()(gripper_img),
                                        "siglip": T.ToTensor()(gripper_img)}

        return {
            'episode': sample['episode'],
            'step_id': sample['step_id'],
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'instruction': sample['instruction'],
            'pixel_values_front': pixel_values_front,
            'pixel_values_gripper': pixel_values_gripper,
        }


if __name__ == "__main__":
    reasoning_dir = "/root/minivla_tg/VLA_C2/reasoning_data"
    episodes_dir = "/root/minivla_tg/VLA_C2/episodes"

    try:
        dataset = VLAActionOnlyDataset(
            reasoning_dir, episodes_dir=episodes_dir, max_files=1
        )
        print(f"\nDataset size: {len(dataset)}")

        sample = dataset[0]
        print(f"Input IDs shape: {sample['input_ids'].shape}")
        print(f"Labels shape: {sample['labels'].shape}")
        print(f"Attention mask shape: {sample['attention_mask'].shape}")

        # Labels에서 action 위치 확인
        action_mask = sample['labels'] != -100
        action_indices = sample['labels'][action_mask]
        print(f"Action token count: {action_mask.sum().item()}")
        print(f"Action label indices (0~255): {action_indices.tolist()}")

        # input_ids에서 action 위치의 토큰 ID 확인
        action_positions = torch.where(action_mask)[0]
        action_input_ids = sample['input_ids'][action_positions]
        print(f"Action Qwen token IDs: {action_input_ids.tolist()}")
        expected_min = min(dataset.index_to_qwen_id.values())
        expected_max = max(dataset.index_to_qwen_id.values())
        print(f"  (expected range: {expected_min}~{expected_max})")

        # 이미지 확인
        if sample['pixel_values_front'] is not None:
            for k, v in sample['pixel_values_front'].items():
                print(f"pixel_values_front[{k}]: {v.shape}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
