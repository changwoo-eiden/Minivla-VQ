import torch
import torch.nn as nn
import torch.nn.functional as F
from .quantizer import GroupVectorQuantizer


class VqVae(nn.Module):
    """
    Action chunk (L, action_dim) -> encoder -> (G,D) -> VQ -> decoder -> reconstruct (L, action_dim)

    - L = future_action_horizon + 1 (miniVLA 논문 스타일)
    - action_dim = 8 (7 joint + gripper)
    """
    def __init__(
        self,
        action_dim: int = 8,
        chunk_len: int = 8,
        hidden_dim: int = 512,
        vqvae_n_embed: int = 256,
        vqvae_groups: int = 8,
        embed_dim: int = 16,
        beta: float = 0.25,
    ):
        super().__init__()
        self.action_dim = int(action_dim)
        self.chunk_len = int(chunk_len)
        self.hidden_dim = int(hidden_dim)
        self.vqvae_n_embed = int(vqvae_n_embed)
        self.vqvae_groups = int(vqvae_groups)
        self.embed_dim = int(embed_dim)

        in_dim = self.chunk_len * self.action_dim
        z_dim = self.vqvae_groups * self.embed_dim

        # Encoder: (B, L*A) -> (B, z_dim) -> reshape (B,G,D)
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, z_dim),
        )

        self.quantizer = GroupVectorQuantizer(
            n_embed=self.vqvae_n_embed,
            embed_dim=self.embed_dim,
            groups=self.vqvae_groups,
            beta=beta,
        )

        # Decoder: (B, z_dim) -> (B, L*A) -> reshape (B,L,A)
        self.decoder = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dim),
        )

    def encode(self, actions: torch.Tensor):
        """
        actions: (B, L, A)
        return z_q: (B,G,D), codes: (B,G), vq_loss, perplexity
        """
        assert actions.dim() == 3, f"Expected (B,L,A) got {tuple(actions.shape)}"
        B, L, A = actions.shape
        assert L == self.chunk_len and A == self.action_dim, f"Expected L={self.chunk_len},A={self.action_dim}"

        x = actions.reshape(B, -1)
        z = self.encoder(x)  # (B, G*D)
        z = z.view(B, self.vqvae_groups, self.embed_dim)
        z_q, codes, vq_loss, perplexity = self.quantizer(z)
        return z_q, codes, vq_loss, perplexity

    def decode(self, z_q: torch.Tensor):
        """
        z_q: (B,G,D) -> reconstruct (B,L,A)
        """
        B, G, D = z_q.shape
        assert G == self.vqvae_groups and D == self.embed_dim
        x = z_q.reshape(B, -1)
        out = self.decoder(x)
        out = out.view(B, self.chunk_len, self.action_dim)
        return out

    def forward(self, actions: torch.Tensor):
        """
        actions: (B,L,A)
        returns dict with recon, losses, codes
        """
        z_q, codes, vq_loss, perplexity = self.encode(actions)
        recon = self.decode(z_q)

        recon_loss = F.mse_loss(recon, actions)
        loss = recon_loss + vq_loss

        return {
            "loss": loss,
            "recon_loss": recon_loss.detach(),
            "vq_loss": vq_loss.detach(),
            "perplexity": perplexity.detach(),
            "codes": codes.detach(),
            "recon": recon,
        }

    @torch.no_grad()
    def encode_to_codes(self, actions: torch.Tensor) -> torch.Tensor:
        """
        actions: (B,L,A) -> codes: (B,G)
        """
        self.eval()
        _, codes, _, _ = self.encode(actions)
        return codes

    @torch.no_grad()
    def codes_to_actions(self, codes: torch.Tensor) -> torch.Tensor:
        """
        codes: (B,G) -> actions: (B,L,A)
        """
        self.eval()
        B, G = codes.shape
        assert G == self.vqvae_groups

        # reconstruct z_q from codebook lookup
        z_q = []
        for g in range(self.vqvae_groups):
            z_q.append(self.quantizer.codebook[g, codes[:, g], :])  # (B,D)
        z_q = torch.stack(z_q, dim=1)  # (B,G,D)
        return self.decode(z_q)
