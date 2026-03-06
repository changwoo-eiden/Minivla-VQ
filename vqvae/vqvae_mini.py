#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
vqvae_mini.py
VQ-VAE Mini 모델과 ActionNormalizer 클래스
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict


@dataclass
class ActionNormalizer:
    mean6: np.ndarray
    std6: np.ndarray

    @staticmethod
    def from_dict(d: Dict) -> "ActionNormalizer":
        return ActionNormalizer(np.asarray(d["mean6"], dtype=np.float32), np.asarray(d["std6"], dtype=np.float32))

    def normalize(self, actions: np.ndarray) -> np.ndarray:
        """
        actions: (T, 7) numpy array
        returns: normalized actions
        """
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
        
        # Encoder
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

    def forward(self, x):
        """
        Forward pass of VQ-VAE
        x: (B, chunk_len, action_dim)
        returns: reconstructed_x, vq_loss
        """
        B, T, D = x.shape
        x_flat = x.view(B, -1)  # (B, T*D)
        z_e = self.encoder(x_flat)  # (B, vqvae_groups * embed_dim)
        z_e = z_e.view(B, self.vqvae_groups, self.embed_dim)  # (B, groups, embed_dim)
        
        # Quantize each group
        codes = []
        q_losses = []
        z_q_flat_parts = []
        
        for g in range(self.vqvae_groups):
            z_g = z_e[:, g, :]  # (B, embed_dim)
            # Compute distances to codebook
            distances = torch.cdist(z_g, self.vq.embedding.weight)  # (B, n_embed)
            code_idx = torch.argmin(distances, dim=1)  # (B,)
            codes.append(code_idx)
            
            # Get quantized vector
            z_q = self.vq.embedding(code_idx)  # (B, embed_dim)
            q_losses.append(F.mse_loss(z_g, z_q.detach()))
            z_q_flat_parts.append(z_q)
        
        codes = torch.stack(codes, dim=1)  # (B, groups)
        z_q_flat = torch.cat(z_q_flat_parts, dim=1)  # (B, groups * embed_dim)
        
        # Decode
        reconstructed = self.decoder(z_q_flat).view(B, T, D)
        
        # VQ loss
        vq_loss = sum(q_losses) / self.vqvae_groups
        
        # Commitment loss
        z_e_flat = z_e.view(B, -1)  # (B, groups * embed_dim)
        commit_loss = F.mse_loss(z_q_flat, z_e_flat.detach())
        
        total_loss = vq_loss + self.beta * commit_loss
        
        return reconstructed, total_loss

    @torch.no_grad()
    def encode_to_codes(self, x):
        """
        x: (B, chunk_len, action_dim)
        returns: (B, chunk_len) - quantized codes
        """
        B, T, D = x.shape
        x_flat = x.view(B, -1)  # (B, T*D)
        z_e = self.encoder(x_flat)  # (B, vqvae_groups * embed_dim)
        z_e = z_e.view(B, self.vqvae_groups, self.embed_dim)  # (B, groups, embed_dim)
        
        # Quantize each group
        codes = []
        for g in range(self.vqvae_groups):
            z_g = z_e[:, g, :]  # (B, embed_dim)
            # Compute distances to codebook
            distances = torch.cdist(z_g, self.vq.embedding.weight)  # (B, n_embed)
            code_idx = torch.argmin(distances, dim=1)  # (B,)
            codes.append(code_idx)
        
        codes = torch.stack(codes, dim=1)  # (B, groups)
        return codes

    @torch.no_grad()
    def decode_from_global_ids(self, global_ids):
        B, S = global_ids.shape
        flat_ids = global_ids.view(-1)
        local_codes = flat_ids % self.vqvae_n_embed
        z_q = self.vq.embedding(local_codes).view(B, -1)
        return self.decoder(z_q).view(B, self.chunk_len, 7)
