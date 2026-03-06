import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupVectorQuantizer(nn.Module):
    """
    입력 z: (B, G, D)
    - G: groups
    - D: embed_dim
    각 그룹별로 별도 codebook(embedding table)을 두고 nearest neighbor로 quantize.
    """
    def __init__(self, n_embed: int, embed_dim: int, groups: int, beta: float = 0.25):
        super().__init__()
        self.n_embed = int(n_embed)
        self.embed_dim = int(embed_dim)
        self.groups = int(groups)
        self.beta = float(beta)

        # (G, n_embed, D)
        self.codebook = nn.Parameter(torch.randn(self.groups, self.n_embed, self.embed_dim) * 0.02)

    def forward(self, z: torch.Tensor):
        """
        z: (B, G, D)
        return:
          z_q: (B, G, D) quantized
          codes: (B, G) indices
          loss: scalar (codebook + commitment)
          perplexity: scalar
        """
        assert z.dim() == 3, f"Expected (B,G,D) but got {tuple(z.shape)}"
        B, G, D = z.shape
        assert G == self.groups and D == self.embed_dim, f"Got G={G},D={D} expected {self.groups},{self.embed_dim}"

        # 거리 계산: ||z - e||^2 = z^2 + e^2 - 2 z·e
        # z: (B,G,D) -> (B,G,1,D)
        z_exp = z.unsqueeze(2)  # (B,G,1,D)
        e = self.codebook.unsqueeze(0)  # (1,G,n_embed,D)

        z2 = (z_exp ** 2).sum(dim=-1)                # (B,G,1)
        e2 = (e ** 2).sum(dim=-1)                    # (1,G,n_embed)
        ze = (z_exp * e).sum(dim=-1)                 # (B,G,n_embed)

        dist = z2 + e2 - 2 * ze                      # (B,G,n_embed)
        codes = torch.argmin(dist, dim=-1)           # (B,G)

        # gather quantized
        # codebook: (G,n_embed,D)
        # codes: (B,G) -> gather by group
        z_q = []
        for g in range(self.groups):
            z_q.append(self.codebook[g, codes[:, g], :])  # (B,D)
        z_q = torch.stack(z_q, dim=1)  # (B,G,D)

        # VQ loss
        # stopgrad tricks
        z_detach = z.detach()
        z_q_detach = z_q.detach()

        codebook_loss = F.mse_loss(z_q, z_detach)
        commit_loss = F.mse_loss(z, z_q_detach)
        loss = codebook_loss + self.beta * commit_loss

        # straight-through estimator
        z_q_st = z + (z_q - z).detach()

        # perplexity
        # codes one-hot: (B,G,n_embed)
        one_hot = F.one_hot(codes, num_classes=self.n_embed).float()
        avg_probs = one_hot.mean(dim=0)  # (G,n_embed)
        entropy = -(avg_probs * (avg_probs + 1e-10).log()).sum(dim=-1)  # (G,)
        perplexity = torch.exp(entropy).mean()

        return z_q_st, codes, loss, perplexity
