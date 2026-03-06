#!/usr/bin/env python3
"""
train_vq_pkl.py

VQ-VAE pretraining for pkl-format robot data.
Saves output in the vq/<exp_name>/ structure expected by VQActionTokenizer.

Usage:
    python train_vq_pkl.py \
        --data_dir dataset/data_eef \
        --data_mix my_wrist_data \
        --action_dim 7 \
        --future_action_horizon 7 \
        --vqvae_n_embed 256

Output:
    vq/pretrain_vq+mx-<data_mix>+fach-<fach>+ng-<groups>+nemb-<embed>+nlatent-<latent>/
    ├── config.json
    └── checkpoints/
        └── model.pt
"""

import argparse
import glob
import json
import os
import pickle
import shutil
from pathlib import Path

import numpy as np
import torch
import tqdm

from vqvae.vqvae import VqVae


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_actions_from_pkl(data_dir: str, ep_start: int = 0, ep_end: int = 59) -> np.ndarray:
    """
    Load action sequences from episode pkl files.

    File naming: episode_000000.pkl ~ episode_000059.pkl
    Keys per step: image_front (480,640,3), image_gripper (480,640,3),
                   action (7,), instruction (str)
    """
    all_files = sorted(glob.glob(os.path.join(data_dir, "episode_*.pkl")))
    # Filter by episode index range
    pkl_files = []
    for f in all_files:
        stem = os.path.splitext(os.path.basename(f))[0]  # e.g. "episode_000042"
        try:
            idx = int(stem.split("_")[-1])
        except ValueError:
            continue
        if ep_start <= idx <= ep_end:
            pkl_files.append(f)
    pkl_files = sorted(pkl_files)

    if not pkl_files:
        raise FileNotFoundError(
            f"No episode pkl files found in {data_dir} for range [{ep_start}, {ep_end}]"
        )

    print(f"[INFO] Loading {len(pkl_files)} episodes (ep {ep_start}~{ep_end})")
    all_actions = []
    for fpath in tqdm.tqdm(pkl_files, desc="Loading pkl"):
        with open(fpath, "rb") as f:
            episode = pickle.load(f)
        actions = np.array([step["action"] for step in episode], dtype=np.float32)
        all_actions.append(actions)

    combined = np.concatenate(all_actions, axis=0)  # (N, action_dim)
    print(f"[INFO] Total steps: {combined.shape[0]}, action_dim: {combined.shape[1]}")
    return combined


def make_chunks(actions: np.ndarray, chunk_len: int) -> np.ndarray:
    """Slice actions into non-overlapping chunks of length chunk_len."""
    T, D = actions.shape
    # Compute per-dim mean/std for normalisation (exclude gripper dim)
    mean = np.mean(actions[:, :-1], axis=0)
    std = np.std(actions[:, :-1], axis=0) + 1e-8
    norm = actions.copy()
    norm[:, :-1] = (norm[:, :-1] - mean) / std

    chunks = [norm[i : i + chunk_len] for i in range(0, T - chunk_len + 1, chunk_len)]
    chunks = np.stack(chunks, axis=0).astype(np.float32)  # (N, chunk_len, D)
    print(f"[INFO] Created {len(chunks)} chunks of length {chunk_len}")
    return chunks, mean, std


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="VLA_C2/episodes",
                   help="Directory containing episode pkl files")
    p.add_argument("--data_mix", default="my_wrist_data",
                   help="Name for this data mix (used in output folder)")
    p.add_argument("--ep_start", type=int, default=0, help="First episode index (inclusive)")
    p.add_argument("--ep_end",   type=int, default=59, help="Last episode index (inclusive)")
    p.add_argument("--save_folder", default="vq/", help="Root folder for saving vq models")
    p.add_argument("--action_dim", type=int, default=7)
    p.add_argument("--future_action_horizon", type=int, default=7,
                   help="Number of future actions; chunk_len = future_action_horizon + 1")
    p.add_argument("--n_latent_dims", type=int, default=512)
    p.add_argument("--vqvae_n_embed", type=int, default=256,
                   help="Codebook size per group. Use 256 for Qwen2.5 extra-token VLA.")
    p.add_argument("--vqvae_groups", type=int, default=None,
                   help="Number of groups (default = action_dim)")
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--save_every_n_epochs", type=int, default=20)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if args.vqvae_groups is None:
        args.vqvae_groups = args.action_dim

    chunk_len = args.future_action_horizon + 1

    exp_name = (
        f"pretrain_vq+mx-{args.data_mix}"
        f"+fach-{args.future_action_horizon}"
        f"+ng-{args.vqvae_groups}"
        f"+nemb-{args.vqvae_n_embed}"
        f"+nlatent-{args.n_latent_dims}"
    )

    save_path = Path(args.save_folder) / exp_name
    save_path.mkdir(parents=True, exist_ok=True)
    (save_path / "checkpoints").mkdir(exist_ok=True)

    # --- data ---
    actions = load_actions_from_pkl(args.data_dir, args.ep_start, args.ep_end)
    chunks, norm_mean, norm_std = make_chunks(actions, chunk_len)

    # Save normaliser alongside the vq model for later reference
    norm_info = {"mean": norm_mean.tolist(), "std": norm_std.tolist(), "chunk_len": chunk_len}
    with open(save_path / "normalizer.json", "w") as f:
        json.dump(norm_info, f, indent=2)

    # --- model config ---
    vq_config = {
        "input_dim_w": args.action_dim,
        "input_dim_h": chunk_len,
        "n_latent_dims": args.n_latent_dims,
        "vqvae_n_embed": args.vqvae_n_embed,
        "vqvae_groups": args.vqvae_groups,
        "eval": False,
        "device": args.device,
        "load_dir": None,
        "encoder_loss_multiplier": 1.0,
        "act_scale": 1.0,
    }

    # config.json saved without runtime fields (load_dir / eval / device)
    saved_config = {k: v for k, v in vq_config.items() if k not in ("eval", "device", "load_dir")}
    with open(save_path / "config.json", "w") as f:
        json.dump(saved_config, f, indent=4)
    print(f"[INFO] Config saved to {save_path / 'config.json'}")

    model = VqVae(**vq_config)

    # --- dataloader ---
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(chunks))
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    step_count = 0
    for epoch in tqdm.trange(1, args.epochs + 1, desc="Epochs"):
        enc_losses, vq_losses, recon_losses = [], [], []

        for (act_batch,) in loader:
            act_batch = act_batch.to(args.device)
            enc_l, vq_l, codes, recon_l = model.vqvae_update(act_batch)
            enc_losses.append(enc_l)
            vq_losses.append(vq_l)
            recon_losses.append(recon_l)
            step_count += 1

        avg_recon = sum(recon_losses) / len(recon_losses)
        avg_enc   = sum(enc_losses)   / len(enc_losses)
        n_unique  = len(torch.unique(codes))
        print(
            f"[Epoch {epoch:>4}] recon={avg_recon:.4f}  enc={avg_enc:.4f}"
            f"  unique_codes={n_unique}/{args.vqvae_n_embed}"
        )

        if epoch % args.save_every_n_epochs == 0:
            ckpt_path = save_path / "checkpoints" / "model.pt"
            torch.save(model.state_dict(), ckpt_path)
            shutil.copy(ckpt_path, save_path / "checkpoints" / f"step-{step_count}-epoch-{epoch}.pt")
            print(f"[INFO] Checkpoint saved → {ckpt_path}")

    # Final save
    torch.save(model.state_dict(), save_path / "checkpoints" / "model.pt")
    print(f"\n[DONE] Model saved to {save_path}")
    print(f"       Use this path in ACTION_TOKENIZERS:")
    print(f"       vq_vae_path=\"{save_path}\"")


if __name__ == "__main__":
    main()
