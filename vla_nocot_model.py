#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Vision-Language-Action 모델 (Non-CoT, LM Head)
PrismaticVLM (DinoSigLIP + Qwen2.5-0.5B) + LoRA + LM Head

구조:
  이미지 (Front+Gripper) → DinoSigLIP → Projector → visual tokens
  텍스트 (instruction + action tokens) → Qwen2.5-0.5B
  [front(256) | gripper(256) | instruction | action_tokens(8)]
  → LLM (frozen + LoRA + lm_head trainable) → vocab logits [B, seq, V]
  → action token 256개만 추출 → CE loss over top-256 VQ-VAE codes (0~255)
"""

import os
import sys
import json
import torch
import torch.nn as nn
import re
from peft import LoraConfig, get_peft_model

# Mock bitsandbytes if not installed
try:
    import bitsandbytes
except ImportError:
    import importlib.util
    class _MockBnBSub: pass
    class _MockBnB:
        def __init__(self):
            self.nn = _MockBnBSub()
            self.__spec__ = importlib.util.spec_from_loader("bitsandbytes", loader=None)
    sys.modules["bitsandbytes"] = _MockBnB()
    sys.modules["bitsandbytes.nn"] = sys.modules["bitsandbytes"].nn

os.environ.setdefault("PRISMATIC_DATA_ROOT", "data")
os.environ.setdefault("PEFT_DISABLE_BNB", "1")
os.environ["HF_HUB_OFFLINE"] = "1"

from prismatic.models.load import load_vla


class NoCotConfig:
    """Non-CoT VLA 설정"""

    def __init__(self):
        # VLA 모델 체크포인트 경로
        self.base_model_path = "/root/minivla_tg/minivla-libero90-prismatic/checkpoints/latest-checkpoint.pt"

        # LoRA 설정
        self.lora_r = 32
        self.lora_alpha = 64
        self.lora_dropout = 0.1
        self.target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                               "gate_proj", "up_proj", "down_proj"]

        # 모델 설정
        self.hidden_size = 896  # Qwen2.5-0.5B hidden size
        self.num_action_classes = 256  # top-256 VQ-VAE codes
        self.train_input_embeddings = True

        # 시퀀스 길이
        self.input_max_length = 256
        self.max_seq_length = 280

        # 체크포인트
        self.checkpoint_dir = "/root/minivla_tg/checkpoints/vla_nocot"

        # VQ-VAE 코드 매핑
        self.code_mapping_path = "/root/minivla_tg/vqvae_code_mapping.json"


class VLANoCotModel(nn.Module):
    """PrismaticVLM (frozen + LoRA) + LM Head (action 256-way CE)"""

    def __init__(self, config):
        super().__init__()
        self.config = config

        # 1. PrismaticVLM 로드
        print(f"Loading PrismaticVLM from {config.base_model_path}...")
        self.vla = load_vla(config.base_model_path, load_for_training=True)

        # 2. 토크나이저 (VLA가 이미 로드한 것 사용, 토큰 추가 없음)
        self.tokenizer = self.vla.llm_backbone.tokenizer
        print(f"  Tokenizer vocab size: {len(self.tokenizer)} (no tokens added)")

        # 3. pad_token 설정
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        print(f"  Special tokens: pad={self.tokenizer.pad_token_id}, "
              f"bos={self.tokenizer.bos_token_id}, eos={self.tokenizer.eos_token_id}")

        # 4. VQ-VAE 코드 매핑 로드
        self._load_code_mapping(config.code_mapping_path)

        # 5. 이미지 transform
        self.image_transform = self.vla.vision_backbone.get_image_transform()

        # 6. VLA 전체 동결 (이후 LoRA/lm_head만 선택적으로 학습)
        self._freeze_backbone()

        # 7. LoRA 추가
        self._add_lora_adapters()

        # 8. LM Head(+optionally input embedding) 학습 활성화
        self._enable_lm_head_training()

        # 9. Loss 함수
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=-100)

        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Model: {total_params:,} total, {trainable_params:,} trainable")

    def _load_code_mapping(self, code_mapping_path):
        """top-256 VQ-VAE 코드 매핑 로드"""
        with open(code_mapping_path) as f:
            mapping_data = json.load(f)

        self.index_to_vqvae = {
            int(k): v for k, v in mapping_data["index_to_vqvae"].items()
        }
        self.index_to_qwen_id = {
            int(k): v for k, v in mapping_data["index_to_qwen_token_id"].items()
        }
        # GPU에서 빠르게 변환하기 위한 lookup tensor
        n = len(self.index_to_qwen_id)
        if n != self.config.num_action_classes:
            raise ValueError(
                f"Mapping size mismatch: got {n}, expected {self.config.num_action_classes}. "
                "Run: python3 fix_token_mapping.py --path /root/minivla_tg/vqvae_code_mapping.json"
            )

        vocab_size = len(self.tokenizer)
        loaded_min = min(self.index_to_qwen_id.values())
        loaded_max = max(self.index_to_qwen_id.values())
        if loaded_min < 0 or loaded_max >= vocab_size:
            new_end = vocab_size - 1
            new_start = new_end - (n - 1)
            print(
                "  WARNING: mapping token range out of tokenizer vocab. "
                f"loaded={loaded_min}~{loaded_max}, vocab_size={vocab_size}. "
                f"Using {new_start}~{new_end} instead."
            )
            self.index_to_qwen_id = {i: new_end - i for i in range(n)}

        self._qwen_id_lookup = torch.tensor(
            [self.index_to_qwen_id[i] for i in range(n)],
            dtype=torch.long,
        )
        self.action_token_id_start = min(self.index_to_qwen_id.values())
        self.action_token_id_end = max(self.index_to_qwen_id.values())
        self._vqvae_code_lookup = torch.tensor(
            [self.index_to_vqvae[i] for i in range(n)],
            dtype=torch.long,
        )
        print(
            f"  Code mapping loaded: {len(self.index_to_vqvae)} codes "
            f"(token id range: {self.action_token_id_start}~{self.action_token_id_end})"
        )

    def _freeze_backbone(self):
        """VLA 전체 파라미터 동결"""
        frozen = 0
        for param in self.vla.parameters():
            param.requires_grad = False
            frozen += param.numel()
        print(f"  Frozen {frozen:,} VLA parameters")

    def _add_lora_adapters(self):
        """LLM 백본에 LoRA 추가"""
        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            bias="none",
            target_modules=self.config.target_modules,
            task_type="CAUSAL_LM"
        )
        self.vla.llm_backbone.llm = get_peft_model(
            self.vla.llm_backbone.llm, lora_config
        )
        self.vla.llm_backbone.llm.print_trainable_parameters()

    def _enable_lm_head_training(self):
        """lm_head(+옵션 input embedding)만 학습 가능하게 설정"""
        llm = self.vla.llm_backbone.llm

        output_embeddings = llm.get_output_embeddings()
        if output_embeddings is None:
            raise RuntimeError("LLM does not expose output embeddings (lm_head)")

        for p in output_embeddings.parameters():
            p.requires_grad = True
        lm_head_params = sum(p.numel() for p in output_embeddings.parameters())

        input_trainable = 0
        if self.config.train_input_embeddings:
            input_embeddings = llm.get_input_embeddings()
            if input_embeddings is not None:
                for p in input_embeddings.parameters():
                    p.requires_grad = True
                input_trainable = sum(p.numel() for p in input_embeddings.parameters())

        print(f"  Unfroze lm_head params: {lm_head_params:,}")
        if self.config.train_input_embeddings:
            print(f"  Unfroze input embedding params: {input_trainable:,}")

    def _select_action_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """전체 vocab logits에서 action class(0~255) 순서에 맞는 256 logits만 추출"""
        action_token_ids = self._qwen_id_lookup.to(logits.device)
        return logits.index_select(dim=-1, index=action_token_ids)

    def get_trainable_param_groups(self):
        """Optimizer 구성용 trainable parameter group 반환"""
        llm = self.vla.llm_backbone.llm

        lora_params = []
        lm_head_params = []
        input_embedding_params = []
        other_params = []
        seen = set()

        for name, p in llm.named_parameters():
            if p.requires_grad and "lora_" in name and id(p) not in seen:
                lora_params.append(p)
                seen.add(id(p))

        out_emb = llm.get_output_embeddings()
        if out_emb is not None:
            for p in out_emb.parameters():
                if p.requires_grad and id(p) not in seen:
                    lm_head_params.append(p)
                    seen.add(id(p))

        in_emb = llm.get_input_embeddings()
        if in_emb is not None:
            for p in in_emb.parameters():
                if p.requires_grad and id(p) not in seen:
                    input_embedding_params.append(p)
                    seen.add(id(p))

        for p in self.parameters():
            if p.requires_grad and id(p) not in seen:
                other_params.append(p)
                seen.add(id(p))

        return {
            "lora": lora_params,
            "lm_head": lm_head_params,
            "input_embeddings": input_embedding_params,
            "other": other_params,
        }

    def _fuse_images_and_text(self, input_ids, attention_mask,
                               pixel_values_front, pixel_values_gripper):
        """이미지 + 텍스트 임베딩 융합: [front | gripper | text]"""
        has_images = pixel_values_front is not None and pixel_values_gripper is not None

        if has_images:
            with torch.set_grad_enabled(self.vla.vision_backbone_requires_grad):
                front_patches = self.vla.vision_backbone(pixel_values_front)
                gripper_patches = self.vla.vision_backbone(pixel_values_gripper)

            front_embeds = self.vla.projector(front_patches)    # [B, 256, 896]
            gripper_embeds = self.vla.projector(gripper_patches) # [B, 256, 896]

            input_embeddings = self.vla.llm_backbone.embed_input_ids(input_ids)

            # [img_front | img_gripper | text_전체]
            fused_embeddings = torch.cat([
                front_embeds,         # front patches (256)
                gripper_embeds,       # gripper patches (256)
                input_embeddings,     # ALL text (instruction + action)
            ], dim=1)

            num_image_tokens = front_embeds.shape[1] + gripper_embeds.shape[1]  # 512
            image_attn = torch.ones(
                attention_mask.shape[0], num_image_tokens,
                dtype=attention_mask.dtype, device=attention_mask.device
            )
            fused_attention_mask = torch.cat([
                image_attn,            # image patches (always attend)
                attention_mask,        # text attention mask
            ], dim=1)
        else:
            fused_embeddings = self.vla.llm_backbone.embed_input_ids(input_ids)
            fused_attention_mask = attention_mask
            num_image_tokens = 0

        return fused_embeddings, fused_attention_mask, num_image_tokens

    def forward(self, input_ids, attention_mask, labels=None,
                pixel_values_front=None, pixel_values_gripper=None):
        """
        Args:
            input_ids: [B, seq_len] instruction + action 토큰
            attention_mask: [B, seq_len]
            labels: [B, seq_len]
                - instruction 부분: -100
                - action 위치: 0~255 (top-256 index)
        Returns:
            training: {'loss', 'action_logits', 'fused_labels'}
            inference: {'action_logits'}
        """
        fused_embeddings, fused_attention_mask, num_image_tokens = \
            self._fuse_images_and_text(
                input_ids, attention_mask,
                pixel_values_front, pixel_values_gripper
            )

        # Labels에 이미지 패치 위치(-100) 삽입
        if labels is not None:
            image_labels = torch.full(
                (labels.shape[0], num_image_tokens), -100,
                dtype=labels.dtype, device=labels.device
            )
            # [img_labels(-100) | text_labels]
            fused_labels = torch.cat([
                image_labels,     # image patches (-100)
                labels,           # instruction(-100) + action(0~255)
            ], dim=1)
        else:
            fused_labels = None

        # LLM forward — lm_head logits 사용
        llm_outputs = self.vla.llm_backbone(
            input_ids=None,
            attention_mask=fused_attention_mask,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=fused_embeddings,
            labels=None,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )

        # 전체 vocab logits [B, total_seq, V]에서 action 256개만 추출
        action_logits = self._select_action_logits(llm_outputs.logits)

        if fused_labels is not None:
            # Causal LM shift: position t의 출력이 t+1 토큰 예측
            shift_logits = action_logits[:, :-1, :].contiguous()
            shift_labels = fused_labels[:, 1:].contiguous()

            loss = self.ce_loss(
                shift_logits.view(-1, self.config.num_action_classes),
                shift_labels.view(-1)
            )
            return {
                'loss': loss,
                'action_logits': action_logits,
                'fused_labels': fused_labels,
            }
        else:
            return {'action_logits': action_logits}

    @torch.no_grad()
    def generate_action(self, input_ids, attention_mask,
                        pixel_values_front=None, pixel_values_gripper=None,
                        num_action_tokens=8):
        """
        VQ-VAE action code autoregressive 생성 (inference용)
        Returns: [B, num_action_tokens] 원본 VQ-VAE codes (0~1023)
        """
        self.eval()
        device = input_ids.device

        # lookup tensor를 device로 이동
        qwen_id_lookup = self._qwen_id_lookup.to(device)
        vqvae_code_lookup = self._vqvae_code_lookup.to(device)

        fused_embeddings, current_mask, _ = self._fuse_images_and_text(
            input_ids, attention_mask,
            pixel_values_front, pixel_values_gripper
        )
        current_embeds = fused_embeddings

        predicted_indices = []
        for _ in range(num_action_tokens):
            outputs = self.vla.llm_backbone(
                input_ids=None,
                attention_mask=current_mask,
                inputs_embeds=current_embeds,
                use_cache=False,
                output_hidden_states=False,
                return_dict=True,
            )

            # 마지막 위치 vocab logits에서 action 256개만 추출
            last_vocab_logit = outputs.logits[:, -1, :]        # [B, V]
            action_logit = self._select_action_logits(last_vocab_logit)  # [B, 256]
            idx = torch.argmax(action_logit, dim=-1)            # [B] (0~255)
            predicted_indices.append(idx)

            # 예측 인덱스 → Qwen token ID → 임베딩
            token_ids = qwen_id_lookup[idx]                     # [B]
            next_embed = self.vla.llm_backbone.embed_input_ids(
                token_ids.unsqueeze(1)                          # [B, 1]
            )
            current_embeds = torch.cat([current_embeds, next_embed], dim=1)
            current_mask = torch.cat([
                current_mask,
                torch.ones(current_mask.shape[0], 1,
                           dtype=current_mask.dtype, device=current_mask.device)
            ], dim=1)

        # 인덱스(0~255) → 원본 VQ-VAE 코드(0~1023)
        pred_indices = torch.stack(predicted_indices, dim=1)  # [B, 8]
        pred_vq_codes = vqvae_code_lookup[pred_indices]       # [B, 8]
        return pred_vq_codes


if __name__ == "__main__":
    config = NoCotConfig()
    model = VLANoCotModel(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    print(f"\nImage transform type: {type(model.image_transform)}")
    print(f"Action classes: {model.config.num_action_classes}")
    print(f"Model on: {device}")
