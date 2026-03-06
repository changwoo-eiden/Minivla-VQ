#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Vision-Language-Action CoT 모델
PrismaticVLM (DinoSigLIP + Qwen2.5-0.5B) + LoRA + CoT Decoder

구조:
  이미지 (Front+Gripper concat) → DinoSigLIP → Projector → visual tokens
  텍스트 (instruction) → Qwen2.5-0.5B → text tokens
  [visual + text tokens] → LLM → hidden states → CoT Decoder → CoT + action
"""

import os
import sys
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


class CoTConfig:
    """CoT VLA 설정"""

    def __init__(self):
        # VLA 모델 체크포인트 경로 (load_vla는 .pt 파일을 기대)
        self.base_model_path = "/root/minivla_tg/minivla-libero90-prismatic/checkpoints/latest-checkpoint.pt"

        # LoRA 설정
        self.lora_r = 64
        self.lora_alpha = 128  # alpha = 2*r
        self.lora_dropout = 0.05
        self.target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                               "gate_proj", "up_proj", "down_proj"]

        # 모델 설정
        self.hidden_size = 896  # Qwen2.5-0.5B hidden size
        self.vocab_size = 151643  # Qwen base vocab (updated after adding special tokens)
        self.input_max_length = 256    # instruction은 ~50 토큰
        self.output_max_length = 1024  # CoT 출력 ~630 토큰 + VQ-VAE 여유
        self.max_length = 1024          # generate_cot용 (VQ-VAE action 포함)

        # CoT Decoder 설정
        self.cot_hidden_dim = 1024
        self.num_cot_layers = 6

        # Loss 가중치
        self.loss_weights = {
            'action': 1.0,
        }

        # 체크포인트
        self.checkpoint_dir = "/root/minivla_tg/checkpoints/vla_cot"


class ComponentLoss(nn.Module):
    """컴포넌트별 손실 계산 (진짜 가중치 적용)"""

    def __init__(self, loss_weights, tokenizer):
        super().__init__()
        self.loss_weights = loss_weights
        self.tokenizer = tokenizer
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=-100, reduction='none')

        # Special token IDs 미리 계산
        self.action_start_id = tokenizer.convert_tokens_to_ids('<action>')
        self.action_end_id = tokenizer.convert_tokens_to_ids('</action>')

    def forward(self, logits, labels, component_masks=None):
        """
        Args:
            logits: [B, seq_len, vocab_size]
            labels: [B, seq_len]
        """
        batch_size, seq_len = labels.shape

        # Per-token loss 계산
        loss_per_token = self.ce_loss(
            logits.view(-1, logits.size(-1)),
            labels.view(-1)
        ).view(batch_size, seq_len)  # [B, seq_len]

        # Action 토큰 마스크 생성
        # <action>과 </action> 사이의 토큰들 찾기
        action_mask = torch.zeros_like(labels, dtype=torch.bool)
        for b in range(batch_size):
            in_action = False
            for t in range(seq_len):
                token_id = labels[b, t].item()
                if token_id == self.action_start_id:
                    in_action = True
                elif token_id == self.action_end_id:
                    in_action = False
                elif in_action and token_id != -100:
                    action_mask[b, t] = True

        # 가중치 적용
        action_weight = self.loss_weights.get('action', 1.0)
        weights = torch.ones_like(loss_per_token)
        weights[action_mask] = action_weight

        # Weighted loss
        weighted_loss = (loss_per_token * weights).sum() / (labels != -100).sum()

        # Component별 loss (로그용)
        component_losses = {
            'action': (loss_per_token[action_mask].mean()
                      if action_mask.any() else torch.tensor(0.0)),
            'other': (loss_per_token[~action_mask & (labels != -100)].mean()
                     if (~action_mask & (labels != -100)).any() else torch.tensor(0.0))
        }

        return weighted_loss, component_losses


class CoTDecoder(nn.Module):
    """CoT Transformer Decoder"""

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.input_projection = nn.Linear(config.hidden_size, config.cot_hidden_dim)
        self.encoder_ln = nn.LayerNorm(config.cot_hidden_dim)
        self.decoder_embedding = nn.Embedding(config.vocab_size, config.cot_hidden_dim)
        self.position_embedding = nn.Embedding(config.output_max_length, config.cot_hidden_dim)
        self.embed_ln = nn.LayerNorm(config.cot_hidden_dim)

        # 각 레이어를 독립적으로 생성 (weight-sharing 방지)
        self.decoder_layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=config.cot_hidden_dim,
                nhead=8,
                dim_feedforward=config.cot_hidden_dim * 4,
                dropout=0.15,  # 0.1→0.15: 큰 모델 (84M) → regularization 강화
                batch_first=True
            )
            for _ in range(config.num_cot_layers)
        ])

        self.output_projection = nn.Linear(config.cot_hidden_dim, config.vocab_size, bias=False)
        # Weight tying 제거: embedding과 output projection을 독립적으로 학습
        # vocab size가 ~152k로 크기 때문에 weight tying 시 gradient 충돌 발생 가능
        bound = (6.0 / config.cot_hidden_dim) ** 0.5
        nn.init.uniform_(self.decoder_embedding.weight, -bound, bound)
        nn.init.uniform_(self.position_embedding.weight, -bound, bound)
        nn.init.uniform_(self.output_projection.weight, -bound, bound)

    def forward(self, encoder_hidden_states, decoder_input_ids, attention_mask=None):
        encoder_proj = self.encoder_ln(self.input_projection(encoder_hidden_states))
        decoder_embed = self.decoder_embedding(decoder_input_ids)
        seq_len = decoder_input_ids.size(1)

        # positional encoding 추가
        position_ids = torch.arange(seq_len, device=decoder_input_ids.device).unsqueeze(0)
        hidden_states = self.embed_ln(decoder_embed + self.position_embedding(position_ids))
        causal_mask = self._generate_causal_mask(seq_len).to(hidden_states.device)

        # encoder padding mask: attention_mask==0인 위치를 True로 (masked)
        memory_key_padding_mask = None
        if attention_mask is not None:
            memory_key_padding_mask = (attention_mask == 0)

        for decoder_layer in self.decoder_layers:
            hidden_states = decoder_layer(
                hidden_states,
                encoder_proj,
                tgt_mask=causal_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )

        main_output = self.output_projection(hidden_states)
        return {'main': main_output, 'hidden_states': hidden_states}

    def _generate_causal_mask(self, seq_len):
        return torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()


class VLACoTModel(nn.Module):
    """PrismaticVLM (Vision + LLM) + LoRA + CoT Decoder"""

    def __init__(self, config):
        super().__init__()
        self.config = config

        # 1. PrismaticVLM 로드 (DinoSigLIP + Projector + Qwen2.5-0.5B)
        print(f"Loading PrismaticVLM from {config.base_model_path}...")
        self.vla = load_vla(config.base_model_path, load_for_training=True)

        # 2. 토크나이저 (VLA LLM 백본에서 가져옴)
        self.tokenizer = self.vla.llm_backbone.tokenizer

        # 2.5. 원래 vocab 크기 저장 (기존 VLA의 마지막 256개가 action token)
        self._orig_vocab_len = len(self.tokenizer)
        print(f"  Original vocab size: {self._orig_vocab_len}")

        # 3. CoT special tokens 추가 (16 CoT tags + 1024 VQ-VAE = 1040 tokens)
        self.add_cot_special_tokens()

        # 4. LLM embedding 크기 조정
        self.vla.llm_backbone.llm.resize_token_embeddings(len(self.tokenizer))
        print(f"  Resized LLM embeddings to {len(self.tokenizer)}")

        # 5. pad_token 재설정 (특수 토큰 추가 후 범위 내로 조정)
        #    Qwen tokenizer는 pad_token이 없거나 eos_token을 가리키므로, 이를 그대로 사용
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            print(f"  Set pad_token to eos_token")
        print(f"  Final special tokens: pad={self.tokenizer.pad_token_id}, bos={self.tokenizer.bos_token_id}, eos={self.tokenizer.eos_token_id}")

        # 4.5. Logit mask 생성: 기존 256개 action token을 -inf로 차단
        orig_action_start = self._orig_vocab_len - 256
        orig_action_end = self._orig_vocab_len
        logit_mask = torch.zeros(self.config.vocab_size)
        logit_mask[orig_action_start:orig_action_end] = -1e9
        self.register_buffer("logit_mask", logit_mask)
        print(f"  Logit mask: blocked original 256 action tokens (IDs {orig_action_start}~{orig_action_end - 1})")

        # 5. 이미지 transform (DinoSigLIP: DINO + SigLIP 별도 normalize)
        self.image_transform = self.vla.vision_backbone.get_image_transform()

        # 6. VLA 전체 동결 (vision + projector + LLM)
        self._freeze_backbone()

        # 7. LoRA 추가 (LLM 부분에만)
        self._add_lora_adapters()

        # 8. CoT Decoder (새로 학습)
        self.cot_decoder = CoTDecoder(config)

        # 8.5. Qwen embedding → CoT decoder embedding 초기화
        self._init_decoder_embedding_from_qwen()

        # 9. 손실 함수 (tokenizer 전달)
        self.criterion = ComponentLoss(config.loss_weights, self.tokenizer)

        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Model: {total_params:,} total, {trainable_params:,} trainable")

    def add_cot_special_tokens(self):
        """CoT 태그 + VQ-VAE 토큰을 tokenizer에 추가 (중복 방지)"""
        cot_special_tokens = [
            '<bboxes>', '</bboxes>', '<task>', '</task>',
            '<plan>', '</plan>', '<subtask>', '</subtask>',
            '<subtask_reason>', '</subtask_reason>',
            '<move>', '</move>', '<move_reason>', '</move_reason>',
            '<action>', '</action>',
        ]
        vqvae_tokens = [f'<vqvae_{i}>' for i in range(1024)]
        cot_special_tokens.extend(vqvae_tokens)

        # 이미 추가된 토큰 필터링
        print(f"  Current vocab size before adding: {len(self.tokenizer)}")
        existing_tokens = set(self.tokenizer.get_vocab().keys())
        new_tokens = [t for t in cot_special_tokens if t not in existing_tokens]
        print(f"  Tokens to add: {len(new_tokens)} (CoT + VQ-VAE = {len(cot_special_tokens)} total)")

        if new_tokens:
            # 기존 additional_special_tokens 가져오기 (None일 수 있음)
            existing_additional = self.tokenizer.additional_special_tokens or []
            print(f"  Existing additional_special_tokens: {len(existing_additional)}")
            num_added = self.tokenizer.add_special_tokens({
                'additional_special_tokens': existing_additional + new_tokens
            })
            print(f"  ✓ Added {num_added} new special tokens")
        else:
            print(f"  ✓ All {len(cot_special_tokens)} special tokens already exist, skipping addition")

        print(f"  Final vocab size: {len(self.tokenizer)}")
        self.config.vocab_size = len(self.tokenizer)

    @torch.no_grad()
    def _init_decoder_embedding_from_qwen(self):
        """Qwen LLM embedding(896d) → CoT decoder embedding(1024d) 초기화

        Zero-padding 방식: 앞 896차원은 Qwen embedding 그대로 복사,
        나머지 128차원은 0. Qwen의 학습된 표현을 완전히 보존.
        추가된 special tokens(CoT tags, VQ-VAE)은 랜덤 초기화 유지.
        """
        qwen_embed_weight = self.vla.llm_backbone.llm.get_input_embeddings().weight  # [vocab, 896]
        qwen_vocab_size, qwen_dim = qwen_embed_weight.shape
        cot_dim = self.config.cot_hidden_dim  # 1024

        print(f"  Initializing CoT decoder embedding from Qwen: [{qwen_vocab_size}, {qwen_dim}] → [{qwen_vocab_size}, {cot_dim}]")

        # Zero-padding: 앞 896차원은 Qwen 그대로, 나머지 128차원은 0
        projected = torch.zeros(qwen_vocab_size, cot_dim, dtype=qwen_embed_weight.dtype)
        projected[:, :qwen_dim] = qwen_embed_weight

        # CoT decoder embedding에 복사 (Qwen vocab 범위만)
        copy_size = min(qwen_vocab_size, self.config.vocab_size)
        self.cot_decoder.decoder_embedding.weight[:copy_size].copy_(projected[:copy_size])
        print(f"  Copied {copy_size:,} token embeddings ({qwen_dim}d + {cot_dim - qwen_dim}d zero-padded)")

        # output_projection에도 동일하게 복사
        self.cot_decoder.output_projection.weight[:copy_size].copy_(projected[:copy_size])
        print(f"  Copied {copy_size:,} token projections")

        # 추가 토큰 (CoT tags + VQ-VAE)은 이미 랜덤 초기화 상태 유지
        num_new_tokens = self.config.vocab_size - copy_size
        if num_new_tokens > 0:
            print(f"  {num_new_tokens} new tokens (CoT tags + VQ-VAE) remain randomly initialized")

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

    def _encode_images_and_text(self, input_ids, attention_mask,
                                pixel_values_front=None, pixel_values_gripper=None):
        """
        2장의 이미지를 개별 토큰화하여 LLM에 통과시키고 hidden states를 반환.
        시퀀스: [BOS | front_patches(256) | gripper_patches(256) | text_tokens]

        Returns:
            encoder_hidden_states: [B, total_seq_len, hidden_size]
            encoder_attention_mask: [B, total_seq_len]
        """
        has_images = pixel_values_front is not None and pixel_values_gripper is not None

        if has_images:
            # Vision backbone: 각 이미지를 개별 처리
            with torch.set_grad_enabled(self.vla.vision_backbone_requires_grad):
                if isinstance(pixel_values_front, dict):
                    front_patches = self.vla.vision_backbone(pixel_values_front)
                    gripper_patches = self.vla.vision_backbone(pixel_values_gripper)
                else:
                    front_patches = self.vla.vision_backbone(pixel_values_front)
                    gripper_patches = self.vla.vision_backbone(pixel_values_gripper)

            # Projector: vision dim → LLM embedding dim
            front_embeds = self.vla.projector(front_patches)    # [B, 256, llm_dim]
            gripper_embeds = self.vla.projector(gripper_patches) # [B, 256, llm_dim]

            # Text embeddings
            input_embeddings = self.vla.llm_backbone.embed_input_ids(input_ids)  # [B, seq_len, llm_dim]

            # [BOS | front_patches | gripper_patches | text_tokens(BOS 제외)]
            fused_embeddings = torch.cat([
                input_embeddings[:, :1, :],   # BOS token
                front_embeds,                  # front image patches (256)
                gripper_embeds,                # gripper image patches (256)
                input_embeddings[:, 1:, :],   # text tokens (BOS 제외)
            ], dim=1)

            # Attention mask: image patches는 항상 유효
            num_image_tokens = front_embeds.shape[1] + gripper_embeds.shape[1]  # 512
            image_attn = torch.ones(
                attention_mask.shape[0], num_image_tokens,
                dtype=attention_mask.dtype, device=attention_mask.device
            )
            fused_attention_mask = torch.cat([
                attention_mask[:, :1],   # BOS
                image_attn,              # image patches
                attention_mask[:, 1:],   # text
            ], dim=1)
        else:
            # 이미지 없는 경우: 기존과 동일
            fused_embeddings = self.vla.llm_backbone.embed_input_ids(input_ids)
            fused_attention_mask = attention_mask

        # LLM forward (hidden states 반환)
        llm_outputs = self.vla.llm_backbone(
            input_ids=None,
            attention_mask=fused_attention_mask,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=fused_embeddings,
            labels=None,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )

        encoder_hidden_states = llm_outputs.hidden_states[-1]
        return encoder_hidden_states, fused_attention_mask

    def forward(self, input_ids, attention_mask, decoder_input_ids,
               labels=None, component_info=None,
               pixel_values_front=None, pixel_values_gripper=None):
        """
        Args:
            input_ids: [B, seq_len] 텍스트 토큰
            attention_mask: [B, seq_len]
            decoder_input_ids: [B, dec_seq_len] CoT 디코더 입력
            labels: [B, dec_seq_len] 정답 토큰
            component_info: 컴포넌트 마스크용
            pixel_values_front: Dict{"dino": [B,3,224,224], "siglip": [B,3,224,224]} or None
            pixel_values_gripper: Dict{"dino": [B,3,224,224], "siglip": [B,3,224,224]} or None
        """
        # 2장의 이미지를 개별 토큰화하여 LLM 통과
        encoder_hidden_states, encoder_attention_mask = self._encode_images_and_text(
            input_ids, attention_mask, pixel_values_front, pixel_values_gripper
        )

        # CoT Decoder: cross-attention으로 encoder 출력 참조
        cot_outputs = self.cot_decoder(
            encoder_hidden_states=encoder_hidden_states,
            decoder_input_ids=decoder_input_ids,
            attention_mask=encoder_attention_mask
        )

        logits = cot_outputs['main']

        # Logit mask는 inference 시에만 적용
        if labels is None:
            logits = logits + self.logit_mask.view(1, 1, -1)

        if labels is not None:
            component_masks = self._create_component_masks(labels, component_info)
            total_loss, component_losses = self.criterion(
                logits, labels, component_masks
            )
            return {
                'loss': total_loss,
                'component_losses': component_losses,
                'logits': logits,
                'cot_outputs': cot_outputs
            }
        else:
            return {
                'logits': logits,
                'cot_outputs': cot_outputs
            }

    def _create_component_masks(self, labels, component_info):
        """컴포넌트별 마스크 생성"""
        batch_size, seq_len = labels.shape
        component_masks = {}
        for component in self.config.loss_weights.keys():
            mask = (labels != -100)
            component_masks[component] = mask
        return component_masks

    def generate_cot(self, input_ids, attention_mask,
                     pixel_values_front=None, pixel_values_gripper=None, max_length=2048):
        """CoT autoregressive 생성 (inference용)"""
        self.eval()
        with torch.no_grad():
            # 1. 2장 이미지 + 텍스트 → LLM hidden states (한 번만 실행)
            encoder_hidden_states, encoder_attention_mask = self._encode_images_and_text(
                input_ids, attention_mask, pixel_values_front, pixel_values_gripper
            )

            # 2. CoT Decoder autoregressive 생성
            batch_size = input_ids.shape[0]
            bos_id = self.tokenizer.bos_token_id or self.tokenizer.pad_token_id
            generated_ids = torch.full(
                (batch_size, 1), bos_id,
                device=input_ids.device, dtype=torch.long
            )

            eos_count = 0
            for _ in range(max_length - 1):
                cot_outputs = self.cot_decoder(
                    encoder_hidden_states=encoder_hidden_states,
                    decoder_input_ids=generated_ids,
                    attention_mask=encoder_attention_mask
                )

                logits = cot_outputs['main'][:, -1, :]
                logits = logits + self.logit_mask
                next_token_id = torch.argmax(logits, dim=-1, keepdim=True)
                generated_ids = torch.cat([generated_ids, next_token_id], dim=1)

                token_str = self.tokenizer.decode([next_token_id[0].item()])
                # </action> 태그 확인 시 더 관대적으로 처리
                if '</action>' in token_str:
                    # action이 완전히 생성되었는지 확인 (최소 4개 토큰)
                    action_tokens = self.tokenizer.decode(generated_ids[0], skip_special_tokens=False)
                    action_match = re.search(r'<action>(.*?)</action>', action_tokens)
                    if action_match:
                        action_content = action_match.group(1)
                        vqvae_count = len(re.findall(r'<vqvae_\d+>', action_content))
                        if vqvae_count >= 4:  # 최소 4개 이상이면 중단
                            break
                    else:
                        break  # action 태그가 없으면 중단

                if next_token_id[0].item() == self.tokenizer.eos_token_id:
                    eos_count += 1
                    if eos_count >= 3:
                        break
                else:
                    eos_count = 0

            return self.tokenizer.decode(generated_ids[0], skip_special_tokens=False)


if __name__ == "__main__":
    config = CoTConfig()
    model = VLACoTModel(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    print(f"\nImage transform type: {type(model.image_transform)}")
    print(f"Vocab size: {model.config.vocab_size}")
    print(f"Model on: {device}")
