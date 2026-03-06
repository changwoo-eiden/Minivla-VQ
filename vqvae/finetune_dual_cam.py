#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
finetune_dual_cam.py
- finetune_final_official.py 기반, 2장 이미지(front + gripper) 개별 임베딩 방식
- Episode PKL 파일에서 image_front, image_gripper를 각각 vision backbone에 넣음
- 시퀀스: [BOS | front_patches(256) | gripper_patches(256) | text_tokens | action_tokens]
- VQ-VAE action tokenization은 학습 시 online으로 수행

실행 방법:
  python finetune_dual_cam.py --epochs 300 --batch_size 256
  python finetune_dual_cam.py --resume_from_checkpoint checkpoints_dual_cam/epoch_0100
"""

import os
import sys

# =========================================================================
# 환경 변수 설정 (Import보다 먼저)
# =========================================================================
PROJECT_ROOT = "/root/minivla_tg"
PRISMATIC_ROOT = os.path.join(PROJECT_ROOT, "prismatic")

os.environ["PRISMATIC_DATA_ROOT"] = PRISMATIC_ROOT
os.environ["PEFT_DISABLE_BNB"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import shutil
import argparse
import pickle
import importlib.util
from pathlib import Path
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch.utils.tensorboard import SummaryWriter
from PIL import Image

from peft import LoraConfig, get_peft_model, PeftModel
from prismatic.models.load import load as load_vla
from prismatic.extern.hf.processing_prismatic import PrismaticProcessor

# Bitsandbytes Mock
class MockBnBSubmodule: pass
class MockBnB:
    def __init__(self):
        self.nn = MockBnBSubmodule()
        self.__spec__ = importlib.util.spec_from_loader("bitsandbytes", loader=None)

if "bitsandbytes" not in sys.modules:
    sys.modules["bitsandbytes"] = MockBnB()
    sys.modules["bitsandbytes.nn"] = sys.modules["bitsandbytes"].nn

# =========================================================================
# [Helper Classes] VQ-VAE & Normalizer
# =========================================================================
@dataclass
class ActionNormalizer:
    mean6: np.ndarray
    std6: np.ndarray

    @staticmethod
    def from_dict(d: Dict) -> "ActionNormalizer":
        return ActionNormalizer(np.asarray(d["mean6"], dtype=np.float32), np.asarray(d["std6"], dtype=np.float32))

    def normalize(self, actions: np.ndarray) -> np.ndarray:
        a = actions.copy()
        a[..., :6] = (a[..., :6] - self.mean6) / (self.std6 + 1e-12)
        return a

    def denormalize(self, actions: torch.Tensor) -> torch.Tensor:
        device = actions.device
        mean = torch.tensor(self.mean6, device=device, dtype=actions.dtype)
        std = torch.tensor(self.std6, device=device, dtype=actions.dtype)
        a = actions.clone()
        a[..., :6] = (a[..., :6] * (std + 1e-12)) + mean
        return a

class VectorQuantizer(nn.Module):
    def __init__(self, n_embed, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(n_embed, embed_dim)

class VqVaeMini(nn.Module):
    def __init__(self, chunk_len=8, embed_dim=256, vqvae_n_embed=1024, vqvae_groups=8, action_dim=7, hidden_dim=512, beta=0.25):
        super().__init__()
        self.chunk_len = chunk_len
        self.embed_dim = embed_dim
        self.vqvae_groups = vqvae_groups
        self.vqvae_n_embed = vqvae_n_embed
        self.beta = beta

        self.encoder = nn.Sequential(
            nn.Linear(action_dim * chunk_len, hidden_dim), nn.ReLU(True),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(True),
            nn.Linear(hidden_dim, vqvae_groups * embed_dim),
        )
        self.vq = VectorQuantizer(n_embed=vqvae_n_embed, embed_dim=embed_dim)
        self.decoder = nn.Sequential(
            nn.Linear(vqvae_groups * embed_dim, 512), nn.ReLU(True),
            nn.Linear(512, 512), nn.ReLU(True),
            nn.Linear(512, chunk_len * action_dim),
        )

    @torch.no_grad()
    def encode_to_codes(self, x):
        B, T, D = x.shape
        x_flat = x.view(B, -1)
        z_e = self.encoder(x_flat)
        z_e = z_e.view(B, self.vqvae_groups, self.embed_dim)
        codes = []
        for g in range(self.vqvae_groups):
            z_g = z_e[:, g, :]
            distances = torch.cdist(z_g, self.vq.embedding.weight)
            code_idx = torch.argmin(distances, dim=1)
            codes.append(code_idx)
        return torch.stack(codes, dim=1)

    @torch.no_grad()
    def decode_from_global_ids(self, global_ids):
        B, S = global_ids.shape
        flat_ids = global_ids.view(-1)
        local_codes = flat_ids % self.vqvae_n_embed
        z_q = self.vq.embedding(local_codes).view(B, -1)
        return self.decoder(z_q).view(B, self.chunk_len, 7)

# =========================================================================
# [Wrapper] Dual Camera Loss & Metrics
# =========================================================================
class DualCamVLALossWrapper(nn.Module):
    """
    2장 이미지 (front + gripper) 개별 임베딩 방식의 Loss Wrapper.
    시퀀스: [BOS | front_patches(256) | gripper_patches(256) | text_tokens(BOS제외) | action_tokens]
    """
    def __init__(self, vla_model, mask, action_len, vq_model=None, normalizer=None):
        super().__init__()
        self.vla_model = vla_model
        self.action_len = action_len
        self.vq_model = vq_model
        self.normalizer = normalizer

        if mask is not None:
            self.register_buffer("logit_mask", mask)
        else:
            self.logit_mask = None

    def forward(self, input_ids, attention_mask, pixel_values_front, pixel_values_gripper, labels):
        """
        2장의 이미지를 각각 vision backbone으로 처리하여 개별 임베딩 후 LLM에 입력.

        Args:
            input_ids: [B, text_len] 텍스트+액션 토큰
            attention_mask: [B, text_len]
            pixel_values_front: Dict{"dino": [B,3,H,W], "siglip": [B,3,H,W]}
            pixel_values_gripper: Dict{"dino": [B,3,H,W], "siglip": [B,3,H,W]}
            labels: [B, text_len] (-100 for non-action)
        """
        vla = self.vla_model

        # 1. Vision backbone: front/gripper 각각 처리
        with torch.no_grad():
            front_patches = vla.vision_backbone(pixel_values_front)    # [B, 256, vision_dim]
            gripper_patches = vla.vision_backbone(pixel_values_gripper) # [B, 256, vision_dim]

        # 2. Projector: vision_dim → LLM embedding dim
        front_embeds = vla.projector(front_patches)    # [B, 256, llm_dim]
        gripper_embeds = vla.projector(gripper_patches) # [B, 256, llm_dim]

        # 3. Text + action embeddings
        input_embeddings = vla.llm_backbone.embed_input_ids(input_ids)  # [B, text_len, llm_dim]

        # 4. 시퀀스 구성: [BOS | front(256) | gripper(256) | text(BOS제외) | action]
        fused_embeddings = torch.cat([
            input_embeddings[:, :1, :],   # BOS token
            front_embeds,                  # front image patches (256)
            gripper_embeds,                # gripper image patches (256)
            input_embeddings[:, 1:, :],   # text + action tokens (BOS 제외)
        ], dim=1)

        # 5. Attention mask 확장 (image patches는 항상 유효)
        num_image_tokens = front_embeds.shape[1] + gripper_embeds.shape[1]  # 512
        image_attn = torch.ones(
            attention_mask.shape[0], num_image_tokens,
            dtype=attention_mask.dtype, device=attention_mask.device
        )
        fused_attention_mask = torch.cat([
            attention_mask[:, :1],   # BOS
            image_attn,              # image patches (512)
            attention_mask[:, 1:],   # text + action
        ], dim=1)

        # 6. Labels도 image tokens 위치에 -100 삽입 (image는 예측 대상 아님)
        image_labels = torch.full(
            (labels.shape[0], num_image_tokens),
            -100, dtype=labels.dtype, device=labels.device
        )
        fused_labels = torch.cat([
            labels[:, :1],     # BOS label (-100)
            image_labels,      # image patches (-100)
            labels[:, 1:],     # text (-100) + action (actual labels)
        ], dim=1)

        # 7. LLM forward
        outputs = vla(
            input_ids=None,
            attention_mask=fused_attention_mask,
            pixel_values=None,  # 이미 embedding으로 넣었으므로 None
            labels=fused_labels,
            inputs_embeds=fused_embeddings,
        )
        logits = outputs.logits

        # Masking
        if self.logit_mask is not None:
            logits = logits + self.logit_mask.view(1, 1, -1)

        # Action 부분만 loss 계산
        # fused_labels에서 action 위치: 마지막 action_len 토큰
        pred_logits = logits[:, -self.action_len-1 : -1, :]
        target_labels = fused_labels[:, -self.action_len:]

        loss = F.cross_entropy(
            pred_logits.reshape(-1, logits.size(-1)),
            target_labels.reshape(-1),
            ignore_index=-100
        )

        # Metrics
        token_acc = torch.tensor(0.0, device=loss.device)
        act_match = torch.tensor(0.0, device=loss.device)
        l1_loss = torch.tensor(0.0, device=loss.device)
        avg_confidence = torch.tensor(0.0, device=loss.device)

        with torch.no_grad():
            pred_ids = torch.argmax(pred_logits, dim=-1)
            valid_mask = target_labels != -100

            valid_sum = valid_mask.sum().float()
            if valid_sum > 0:
                token_acc = ((pred_ids == target_labels) & valid_mask).sum().float() / valid_sum
                avg_confidence = torch.max(F.softmax(pred_logits, dim=-1), dim=-1)[0][valid_mask].mean()

            row_match = (pred_ids == target_labels) | (~valid_mask)
            act_match = row_match.all(dim=1).float().mean()

            if self.vq_model is not None and self.normalizer is not None:
                pred_phys = self.vq_model.decode_from_global_ids(pred_ids)
                pred_phys = self.normalizer.denormalize(pred_phys)

                safe_targets = target_labels.clone()
                safe_targets[~valid_mask] = 0
                gt_phys = self.vq_model.decode_from_global_ids(safe_targets)
                gt_phys = self.normalizer.denormalize(gt_phys)

                l1_dist = torch.abs(pred_phys - gt_phys)
                l1_loss = l1_dist.mean()

        return loss, token_acc, act_match, l1_loss, avg_confidence

# =========================================================================
# Dataset (Episode PKL with dual images)
# =========================================================================
class DualCamDataset(Dataset):
    """Episode PKL 파일에서 image_front + image_gripper + action을 로드"""

    def __init__(self, data_root, vq_model, normalizer, device="cuda"):
        self.files = sorted(Path(data_root).glob("*.pkl"))
        self.vq_model = vq_model
        self.normalizer = normalizer
        self.device = device
        self.chunk_len = 8
        self.index = []

        if not self.files:
            raise FileNotFoundError(f"No .pkl files in {data_root}")

        print(f"[Dataset] Found {len(self.files)} files. Indexing...")
        for fi, fp in enumerate(self.files):
            with open(fp, "rb") as f:
                ep = pickle.load(f)
            num_steps = len(ep)
            for si in range(num_steps):
                # action_tokens가 이미 있으면 그대로 사용, 없으면 online tokenize 가능 여부 체크
                has_action_tokens = ep[si].get("action_tokens") is not None
                has_enough_actions = (si + self.chunk_len <= num_steps)
                has_front = ep[si].get("image_front") is not None
                has_gripper = ep[si].get("image_gripper") is not None

                if (has_action_tokens or has_enough_actions) and has_front and has_gripper:
                    self.index.append((fi, si))

        print(f"[Dataset] Total samples (with dual images): {len(self.index)}")

    def _tokenize_action_online(self, episode, step_idx):
        """action_tokens가 없는 경우 online으로 VQ-VAE 토큰화"""
        actions = []
        for i in range(step_idx, step_idx + self.chunk_len):
            actions.append(episode[i]["action"])
        actions = np.array(actions)  # (8, 7)
        actions_norm = self.normalizer.normalize(actions)
        actions_tensor = torch.from_numpy(actions_norm).float().to(self.device).unsqueeze(0)  # (1, 8, 7)

        with torch.no_grad():
            codes = self.vq_model.encode_to_codes(actions_tensor)
        return codes.cpu().numpy()[0].tolist()  # List[int] of length 8

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        fi, si = self.index[idx]
        with open(self.files[fi], "rb") as f:
            ep = pickle.load(f)

        step = ep[si]

        # Action tokens
        action_tokens = step.get("action_tokens")
        if action_tokens is None:
            action_tokens = self._tokenize_action_online(ep, si)

        # Front image
        front_img = step["image_front"]
        if isinstance(front_img, np.ndarray):
            front_img = Image.fromarray(front_img)
        front_img = front_img.convert('RGB')

        # Gripper image
        gripper_img = step["image_gripper"]
        if isinstance(gripper_img, np.ndarray):
            gripper_img = Image.fromarray(gripper_img)
        gripper_img = gripper_img.convert('RGB')

        # Instruction
        instruction = step.get("text", step.get("instruction", "do task"))

        return {
            "front_img": front_img,
            "gripper_img": gripper_img,
            "instruction": instruction,
            "action_tokens": action_tokens,
        }

# =========================================================================
# Collate Function
# =========================================================================
def make_collate_fn(processor, act_token_id_map, vqvae_n_embed):
    """2장 이미지를 개별 처리하는 collate function"""

    def collate(batch):
        front_images, gripper_images, texts, act_ids = [], [], [], []

        # 디버그 출력 (1회만)
        if not hasattr(collate, "has_printed"):
            print(f"\n{'='*50}")
            print(f"[DEBUG] Dual Camera Training:")
            print(f"  Instruction: '{batch[0]['instruction']}\\nAction:'")
            print(f"  Front image: {type(batch[0]['front_img']).__name__}")
            print(f"  Gripper image: {type(batch[0]['gripper_img']).__name__}")
            print(f"{'='*50}\n")
            collate.has_printed = True

        for s in batch:
            front_images.append(s["front_img"])
            gripper_images.append(s["gripper_img"])
            texts.append(f"{s['instruction']}\nAction:")

            local = s["action_tokens"]
            gids = [act_token_id_map[g * vqvae_n_embed + int(code)] for g, code in enumerate(local)]
            act_ids.append(torch.tensor(gids))

        input_ids_list, labels_list = [], []
        pv_front_list, pv_gripper_list = [], []

        for i in range(len(batch)):
            # 텍스트만 processor로 토크나이즈 (이미지는 별도 처리)
            text_out = processor(images=front_images[i], text=texts[i], return_tensors="pt")
            prompt_ids = text_out["input_ids"][0]

            full_input = torch.cat([prompt_ids, act_ids[i]])
            full_label = torch.cat([torch.full_like(prompt_ids, -100), act_ids[i]])
            input_ids_list.append(full_input)
            labels_list.append(full_label)

            # Front image pixel values
            pv_f = processor(images=front_images[i], text="dummy", return_tensors="pt")["pixel_values"]
            pv_g = processor(images=gripper_images[i], text="dummy", return_tensors="pt")["pixel_values"]
            pv_front_list.append(pv_f)
            pv_gripper_list.append(pv_g)

        pad = processor.tokenizer.pad_token_id or 0
        input_ids_padded = pad_sequence(input_ids_list, batch_first=True, padding_value=pad)
        labels_padded = pad_sequence(labels_list, batch_first=True, padding_value=-100)
        attention_mask = (input_ids_padded != pad).long()

        # Front pixel values: stack
        pv0 = pv_front_list[0]
        if isinstance(pv0, Mapping):
            pv_front = {k: torch.cat([x[k] for x in pv_front_list]) for k in pv0}
            pv_gripper = {k: torch.cat([x[k] for x in pv_gripper_list]) for k in pv0}
        else:
            pv_front = torch.cat(pv_front_list)
            pv_front = {"dino": pv_front, "siglip": pv_front}
            pv_gripper = torch.cat(pv_gripper_list)
            pv_gripper = {"dino": pv_gripper, "siglip": pv_gripper}

        return {
            "input_ids": input_ids_padded,
            "labels": labels_padded,
            "attention_mask": attention_mask,
            "pixel_values_front": pv_front,
            "pixel_values_gripper": pv_gripper,
        }

    return collate

# =========================================================================
# Main
# =========================================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--base_model_dir", type=str, default=os.path.join(PROJECT_ROOT, "minivla-libero90-prismatic"))
    parser.add_argument("--data_root", type=str, default=os.path.join(PROJECT_ROOT, "VLA_C2/episodes"))

    CKPT_ROOT = os.path.join(PROJECT_ROOT, "vla-scripts/vqvae_ckpts_final_0116")
    parser.add_argument("--vqvae_ckpt", type=str, default=os.path.join(CKPT_ROOT, "vqvae_final.pt"))
    parser.add_argument("--normalizer_path", type=str, default=os.path.join(CKPT_ROOT, "normalizer.json"))
    parser.add_argument("--used_codes_path", type=str, default=os.path.join(CKPT_ROOT, "used_codes.json"))

    parser.add_argument("--run_name", type=str, default="vla_dual_cam_v1")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)

    args = parser.parse_args()

    num_gpus = torch.cuda.device_count()
    MICRO_BATCH_SIZE = 32  # 2장 이미지로 VRAM 사용량 증가 → 64에서 32로 줄임
    accum_steps = max(1, args.batch_size // (MICRO_BATCH_SIZE * max(1, num_gpus)))

    print(f"\n[Config] Base Model: {args.base_model_dir}")
    print(f"[Config] Data Root (Episodes): {args.data_root}")
    print(f"[Config] Dual Camera Mode: ON (front + gripper)")
    print(f"[Config] Batch Size: {args.batch_size} (Micro: {MICRO_BATCH_SIZE}, Accum: {accum_steps})")
    print(f"[Config] Epochs: {args.epochs}")

    RUN_DIR = os.path.join(PROJECT_ROOT, "runs", args.run_name)
    CKPT_DIR = os.path.join(PROJECT_ROOT, f"checkpoints_{args.run_name}")
    os.makedirs(RUN_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    writer = SummaryWriter(log_dir=RUN_DIR)

    # 1. Base Model Load
    print("Loading Base VLA Model...")
    vla = load_vla(args.base_model_dir)
    vla.to(device, dtype=torch.bfloat16)
    vla.vision_backbone.to(dtype=torch.float32)

    tokenizer = vla.llm_backbone.tokenizer
    processor = PrismaticProcessor.from_pretrained(args.base_model_dir)
    processor.tokenizer = tokenizer

    # 2. Token Expansion
    VQVAE_GROUPS, VQVAE_N_EMBED = 8, 1024
    new_tokens = [f"<act_{i:04d}>" for i in range(VQVAE_GROUPS * VQVAE_N_EMBED)]

    print(f"[Token] Attempting to add {len(new_tokens)} action tokens...")
    num_added = tokenizer.add_tokens(new_tokens)
    if num_added > 0:
        print(f"[Token] Added {num_added} new tokens. Resizing embeddings.")
        vla.llm_backbone.llm.resize_token_embeddings(len(tokenizer))
    else:
        print(f"[Token] Tokens already present. Skipping resize.")

    act_token_id_map = [tokenizer.convert_tokens_to_ids(t) for t in new_tokens]

    # 3. Create Mask
    mask = None
    if args.used_codes_path and os.path.exists(args.used_codes_path):
        print(f"Creating Mask from {args.used_codes_path}...")
        with open(args.used_codes_path, "r") as f: used = json.load(f)
        allow = set()
        for g in range(VQVAE_GROUPS):
            for c in used:
                allow.add(act_token_id_map[g * VQVAE_N_EMBED + int(c)])

        mask = torch.zeros(len(tokenizer), device=device)
        for tid in act_token_id_map:
            if tid not in allow:
                mask[tid] = float("-inf")
        print(f"Mask Created! {len(used)} unique codes used per group.")
    else:
        print("No used_codes.json found. Proceeding without mask.")

    # 4. Load VQ-VAE
    print("Loading VQ-VAE & Normalizer...")
    with open(args.normalizer_path, "r") as f: normalizer = ActionNormalizer.from_dict(json.load(f))
    vq_ckpt = torch.load(args.vqvae_ckpt, map_location="cpu")
    vq_model = VqVaeMini().to(device)
    vq_model.load_state_dict(vq_ckpt["model"], strict=False)
    vq_model.eval()

    # 5. LoRA Config
    print("Using LoRA (Rank 32, Alpha 16)")
    lora_config = LoraConfig(
        r=32,
        lora_alpha=16,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
        modules_to_save=["embed_tokens", "lm_head"],
        lora_dropout=0.0
    )

    if args.resume_from_checkpoint:
        vla.llm_backbone.llm = PeftModel.from_pretrained(vla.llm_backbone.llm, args.resume_from_checkpoint, is_trainable=True)
    else:
        vla.llm_backbone.llm = get_peft_model(vla.llm_backbone.llm, lora_config)

    start_epoch = 1
    if args.resume_from_checkpoint:
        ckpt_name = os.path.basename(args.resume_from_checkpoint)
        if ckpt_name.startswith("epoch_"):
            try: start_epoch = int(ckpt_name.split("_")[1]) + 1
            except: pass

    if num_gpus > 1:
        vla.llm_backbone.llm = torch.nn.DataParallel(vla.llm_backbone.llm)

    # 6. Loss Wrapper (Dual Camera)
    wrapped_model = DualCamVLALossWrapper(vla, mask, VQVAE_GROUPS, vq_model=vq_model, normalizer=normalizer).to(device)

    # 7. Dataset & DataLoader
    ds = DualCamDataset(args.data_root, vq_model, normalizer, device=device)
    collate = make_collate_fn(processor, act_token_id_map, VQVAE_N_EMBED)
    dl = DataLoader(ds, batch_size=MICRO_BATCH_SIZE, shuffle=True, collate_fn=collate, num_workers=8, pin_memory=True, persistent_workers=True)

    optimizer = torch.optim.AdamW(vla.llm_backbone.llm.parameters(), lr=args.lr)

    if args.resume_from_checkpoint:
        opt_path = os.path.join(args.resume_from_checkpoint, "optimizer.pt")
        if os.path.exists(opt_path): optimizer.load_state_dict(torch.load(opt_path, map_location='cpu'))

    global_step = (len(dl) // accum_steps) * (start_epoch - 1)

    vla.train()
    print("\nTraining Start! (Dual Camera Mode)")
    optimizer.zero_grad()

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_loss = 0.0
        steps_in_epoch = 0
        current_accum_steps = 0
        accum_loss = 0.0

        for step, batch in enumerate(dl):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pv_front = {k: v.to(device) for k, v in batch["pixel_values_front"].items()}
            pv_gripper = {k: v.to(device) for k, v in batch["pixel_values_gripper"].items()}

            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, token_acc, act_match, l1_loss, avg_confidence = wrapped_model(
                    input_ids, attention_mask, pv_front, pv_gripper, labels
                )
                loss = loss / accum_steps

            loss.backward()
            accum_loss += loss.item() * accum_steps
            current_accum_steps += 1

            if current_accum_steps >= accum_steps:
                optimizer.step()
                optimizer.zero_grad()

                writer.add_scalar("Train/Loss", accum_loss / accum_steps, global_step)
                writer.add_scalar("Train/Act_Match", act_match.item(), global_step)
                writer.add_scalar("Train/L1_Loss", l1_loss.item(), global_step)
                writer.add_scalar("Train/Confidence", avg_confidence.item(), global_step)

                epoch_loss += accum_loss / accum_steps
                steps_in_epoch += 1
                global_step += 1

                if steps_in_epoch % 10 == 0:
                     print(f"[E{epoch} S{steps_in_epoch}] Loss: {accum_loss/accum_steps:.4f} | L1: {l1_loss:.4f} | Conf: {avg_confidence:.2f}")

                current_accum_steps = 0
                accum_loss = 0.0

        avg_loss = epoch_loss / max(steps_in_epoch, 1)
        writer.add_scalar("Train/Epoch_Loss", avg_loss, epoch)
        print(f" >> Epoch {epoch} Done. Avg Loss: {avg_loss:.4f}")

        # Checkpoint Saving
        try:
            all_ckpts = sorted([d for d in os.listdir(CKPT_DIR) if d.startswith("epoch_")])
            if len(all_ckpts) >= 3:
                for old_ckpt in all_ckpts[:-2]:
                    if int(old_ckpt.split("_")[1]) % 10 != 0:
                         shutil.rmtree(os.path.join(CKPT_DIR, old_ckpt))
        except: pass

        save_path = os.path.join(CKPT_DIR, f"epoch_{epoch:04d}")
        llm_to_save = vla.llm_backbone.llm
        if isinstance(llm_to_save, torch.nn.DataParallel): llm_to_save = llm_to_save.module
        llm_to_save.save_pretrained(save_path)
        torch.save(optimizer.state_dict(), os.path.join(save_path, "optimizer.pt"))
        print(f" [CKPT] Saved to {save_path}")

    writer.close()
    print(f"\nTraining Complete! (Dual Camera)")

if __name__ == "__main__":
    main()
