#!/usr/bin/env python3
"""
vqvae.py

VQ-VAE implementation compatible with VQActionTokenizer interface.
Drop-in replacement that matches the vq_bet_official VqVae API used by
prismatic/vla/action_tokenizer.py and vla-scripts/pretrain_vq.py.

Anti-collapse measures:
  1. EMA codebook update (no gradient on codebook)
  2. Dead-code reset: reinitialize codes unused for N steps
  3. Encoder commitment loss to keep encoder close to codebook
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class VqVae(nn.Module):
    """
    VQ-VAE for robot action chunking with EMA codebook + dead-code reset.

    Key params:
        input_dim_w  : action dimension (e.g. 7)
        input_dim_h  : chunk length = future_action_horizon + 1 (e.g. 8)
        n_latent_dims: total latent dimension, split across groups
        vqvae_n_embed: codebook size per group (use 256 for extra-token Qwen2.5)
        vqvae_groups : number of parallel quantization groups (= # output tokens)
    """

    def __init__(
        self,
        input_dim_w: int = 7,
        input_dim_h: int = 8,
        n_latent_dims: int = 512,
        vqvae_n_embed: int = 256,
        vqvae_groups: Optional[int] = None,
        eval: bool = False,
        device: str = "cpu",
        load_dir: Optional[str] = None,
        encoder_loss_multiplier: float = 1.0,
        act_scale: float = 1.0,
        # EMA / anti-collapse params
        ema_decay: float = 0.99,
        dead_code_threshold: int = 20,
    ):
        super().__init__()

        if vqvae_groups is None:
            vqvae_groups = input_dim_w

        self.input_dim_w = input_dim_w
        self.input_dim_h = input_dim_h
        self.vqvae_groups = vqvae_groups
        self.vqvae_n_embed = vqvae_n_embed
        self.encoder_loss_multiplier = encoder_loss_multiplier
        self.act_scale = act_scale
        self._device = device
        self.ema_decay = ema_decay
        self.dead_code_threshold = dead_code_threshold

        # embed_dim per group (floor division)
        self.embed_dim = n_latent_dims // vqvae_groups

        in_dim = input_dim_h * input_dim_w
        lat_dim = n_latent_dims

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, lat_dim), nn.ReLU(True),
            nn.Linear(lat_dim, lat_dim), nn.ReLU(True),
            nn.Linear(lat_dim, vqvae_groups * self.embed_dim),
        )

        # Codebook as a plain buffer (EMA-updated, not gradient-updated)
        self.register_buffer(
            "codebook_weight",
            torch.randn(vqvae_n_embed, self.embed_dim),
        )
        # EMA cluster size & sum for codebook updates
        self.register_buffer("ema_count", torch.zeros(vqvae_n_embed))
        self.register_buffer("ema_weight_sum", torch.randn(vqvae_n_embed, self.embed_dim))
        # Steps since each code was last used (for dead-code reset)
        self.register_buffer("code_age", torch.zeros(vqvae_n_embed, dtype=torch.long))

        # Also keep nn.Embedding wrapper for inference compatibility
        self.codebook = nn.Embedding(vqvae_n_embed, self.embed_dim)
        self.codebook.weight.requires_grad_(False)

        self.decoder = nn.Sequential(
            nn.Linear(vqvae_groups * self.embed_dim, lat_dim), nn.ReLU(True),
            nn.Linear(lat_dim, lat_dim), nn.ReLU(True),
            nn.Linear(lat_dim, in_dim),
        )

        self.to(device)

        # Internal optimizer (encoder + decoder only, NOT codebook)
        self._optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=1e-4,
        )

        if load_dir is not None:
            ckpt = torch.load(load_dir, map_location=device)
            state = ckpt["model"] if (isinstance(ckpt, dict) and "model" in ckpt) else ckpt
            self.load_state_dict(state, strict=False)
            # Sync nn.Embedding from buffer
            self.codebook.weight.data.copy_(self.codebook_weight)

        if eval:
            self.eval()

    def _sync_codebook_embedding(self):
        """Keep nn.Embedding in sync with the EMA buffer."""
        self.codebook.weight.data.copy_(self.codebook_weight)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _encode_to_latent(self, act: torch.Tensor) -> torch.Tensor:
        """act: (B, input_dim_h, input_dim_w) → z_e: (B, groups, embed_dim)"""
        B = act.shape[0]
        x = (act * self.act_scale).view(B, -1)
        return self.encoder(x).view(B, self.vqvae_groups, self.embed_dim)

    def _quantize(self, z_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        z_e: (B, groups, embed_dim)
        Returns z_q: (B, groups, embed_dim), codes: (B, groups) int64
        """
        B, G, D = z_e.shape
        z_flat = z_e.reshape(B * G, D)
        dist = torch.cdist(z_flat, self.codebook_weight)  # (B*G, n_embed)
        codes = torch.argmin(dist, dim=1).view(B, G)
        z_q = F.embedding(codes, self.codebook_weight)  # (B, G, embed_dim)
        return z_q, codes

    def _ema_update(self, z_e: torch.Tensor, codes: torch.Tensor):
        """Update codebook via EMA and reset dead codes."""
        B, G, D = z_e.shape
        z_flat = z_e.detach().reshape(B * G, D)       # (B*G, D)
        codes_flat = codes.reshape(B * G)               # (B*G,)

        # One-hot assignment
        onehot = F.one_hot(codes_flat, self.vqvae_n_embed).float()  # (B*G, n_embed)

        # EMA counts
        batch_count = onehot.sum(0)                     # (n_embed,)
        batch_sum = onehot.T @ z_flat                   # (n_embed, D)

        self.ema_count.mul_(self.ema_decay).add_(batch_count, alpha=1 - self.ema_decay)
        self.ema_weight_sum.mul_(self.ema_decay).add_(batch_sum, alpha=1 - self.ema_decay)

        # Laplace smoothing to avoid division by zero
        n = self.ema_count.sum()
        count_smooth = (self.ema_count + 1e-5) / (n + self.vqvae_n_embed * 1e-5) * n

        self.codebook_weight.copy_(self.ema_weight_sum / count_smooth.unsqueeze(1))

        # Dead-code reset
        self.code_age += 1
        used_mask = batch_count > 0
        self.code_age[used_mask] = 0

        dead_mask = self.code_age > self.dead_code_threshold
        n_dead = dead_mask.sum().item()
        if n_dead > 0:
            # Replace dead codes with random encoder outputs from this batch
            rand_idx = torch.randint(0, z_flat.shape[0], (n_dead,), device=z_flat.device)
            self.codebook_weight[dead_mask] = z_flat[rand_idx]
            self.ema_count[dead_mask] = 1.0
            self.ema_weight_sum[dead_mask] = z_flat[rand_idx]
            self.code_age[dead_mask] = 0

        # Sync nn.Embedding
        self._sync_codebook_embedding()

    # ------------------------------------------------------------------
    # Training interface (called by pretrain_vq.py and train_vq_pkl.py)
    # ------------------------------------------------------------------

    def vqvae_update(self, act: torch.Tensor):
        """
        One gradient step on act.
        act: (B, input_dim_h, input_dim_w) – already on self._device

        Returns:
            encoder_loss (float), vq_loss (float), codes (Tensor), recon_loss (float)
        """
        self._optimizer.zero_grad()

        z_e = self._encode_to_latent(act)           # (B, G, D)
        z_q, codes = self._quantize(z_e)            # (B, G, D), (B, G)

        # Straight-through estimator (gradient flows to encoder, not codebook)
        z_q_st = z_e + (z_q - z_e).detach()

        B = act.shape[0]
        recon = self.decoder(z_q_st.view(B, -1)).view(B, self.input_dim_h, self.input_dim_w)
        recon_loss = F.mse_loss(recon, act * self.act_scale)

        # Commitment loss: push encoder output toward codebook entries
        encoder_loss = F.mse_loss(z_e, z_q.detach()) * self.encoder_loss_multiplier

        total_loss = recon_loss + encoder_loss
        total_loss.backward()
        self._optimizer.step()

        # EMA codebook update (no gradient involved)
        self._ema_update(z_e, codes)

        # vq_loss is reported for logging compatibility
        vq_loss = F.mse_loss(z_q, z_e.detach()).item()

        return encoder_loss.item(), vq_loss, codes, recon_loss.item()

    # ------------------------------------------------------------------
    # Inference interface (called by VQActionTokenizer)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_code(self, action: torch.Tensor) -> Tuple[None, torch.Tensor]:
        """
        action: (1, input_dim_h, input_dim_w)
        Returns (None, codes) where codes: (1, vqvae_groups) int64
        """
        z_e = self._encode_to_latent(action)
        _, codes = self._quantize(z_e)
        return None, codes

    def draw_code_forward(self, action_token_ids: torch.Tensor) -> torch.Tensor:
        """
        action_token_ids: (B, vqvae_groups) int64 codes
        Returns latent: (B, vqvae_groups * embed_dim)
        """
        B = action_token_ids.shape[0]
        z_q = F.embedding(action_token_ids, self.codebook_weight)  # (B, G, embed_dim)
        return z_q.view(B, -1)

    def get_action_from_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """
        latent: (B, vqvae_groups * embed_dim)
        Returns actions: (B, input_dim_h, input_dim_w)
        """
        B = latent.shape[0]
        return self.decoder(latent).view(B, self.input_dim_h, self.input_dim_w) / self.act_scale

    # ------------------------------------------------------------------
    # Legacy compatibility
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode_to_codes(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, input_dim_h, input_dim_w) → codes: (B, vqvae_groups)"""
        _, codes = self.get_code(x)
        return codes

    @torch.no_grad()
    def decode_from_global_ids(self, global_ids: torch.Tensor) -> torch.Tensor:
        """global_ids: (B, vqvae_groups) → actions: (B, input_dim_h, input_dim_w)"""
        latent = self.draw_code_forward(global_ids)
        return self.get_action_from_latent(latent)
