#!/usr/bin/env python3
"""
eval_vla_pkl.py

Evaluate a fine-tuned MiniVLA checkpoint (best.pt) on validation episodes.

Metrics:
  1) Teacher-forcing CE loss (val loss)
  2) Autoregressive generation → VQ decode → denormalize → compare with GT
     - L1 / MSE (overall)
     - Per-dimension MAE (x, y, z, roll, pitch, yaw, gripper)
  3) VQ token accuracy (teacher-forcing argmax vs GT tokens)

Usage:
  python eval_vla_pkl.py
  python eval_vla_pkl.py --checkpoint /path/to/best.pt
  python eval_vla_pkl.py --num_samples 200
  python eval_vla_pkl.py --debug   # 빠른 테스트 (5 samples)
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from prismatic.models import load_vla
from prismatic.models.vlms.prismatic import PrismaticVLM
from prismatic.util.data_utils import IGNORE_INDEX, PaddedCollatorForActionPrediction
from prismatic.vla.action_tokenizer import ACTION_TOKENIZERS
from train_vla_pkl import PklWristDataset, split_by_episode, move_batch


DIM_NAMES = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]


# ---------------------------------------------------------------------------
# Teacher-forcing validation loss
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_val_loss(vlm, val_loader, device):
    """Average CE loss over val set (teacher-forcing)."""
    vlm.eval()
    total_loss, n = 0.0, 0
    for batch in tqdm(val_loader, desc="Val loss"):
        batch = move_batch(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = vlm(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                pixel_values=batch["pixel_values"],
                labels=batch["labels"],
            )
        total_loss += output.loss.item()
        n += 1
    return total_loss / max(n, 1)


# ---------------------------------------------------------------------------
# Teacher-forcing token accuracy
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_token_accuracy(vlm, val_loader, device):
    """Token-level accuracy for action positions (teacher-forcing argmax).

    The VLA model expands image placeholder tokens into visual features,
    so output.logits has a longer sequence than the original labels.
    We align from the right: action tokens sit at the end of the real
    (non-pad) sequence in both the original and expanded representations.
    """
    vlm.eval()
    correct, total = 0, 0
    for batch in tqdm(val_loader, desc="Token acc"):
        batch = move_batch(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = vlm(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                pixel_values=batch["pixel_values"],
                labels=batch["labels"],
            )

        logits = output.logits          # (B, L_expanded, vocab)
        labels = batch["labels"]        # (B, L_orig)
        attn_mask = batch["attention_mask"]  # (B, L_orig)

        B = labels.size(0)
        L_expanded = logits.size(1)

        for b in range(B):
            lab = labels[b]                          # (L_orig,)
            action_mask = lab != IGNORE_INDEX
            if not action_mask.any():
                continue
            gt_tokens = lab[action_mask]             # (n_action,)
            n_action = gt_tokens.size(0)

            # Number of pad tokens (same in original and expanded)
            orig_real_len = int(attn_mask[b].sum().item())
            orig_pad_len = lab.size(0) - orig_real_len
            expanded_real_len = L_expanded - orig_pad_len

            # Action tokens occupy the last n_action positions of real tokens.
            # Causal shift: logits[t] predicts token[t+1], so the logits
            # that predict action tokens are one position earlier.
            start = expanded_real_len - n_action - 1
            end = expanded_real_len - 1
            preds = logits[b, start:end, :].argmax(dim=-1)  # (n_action,)

            correct += (preds == gt_tokens.to(preds.device)).sum().item()
            total += n_action

    return correct / max(total, 1) * 100, total


# ---------------------------------------------------------------------------
# Autoregressive evaluation (sample by sample)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_autoregressive(
    vlm, dataset, val_indices, action_tokenizer,
    norm_mean, norm_std, device, num_samples=100,
):
    """
    Generate actions autoregressively and compare with ground truth.
    Returns dict of aggregated metrics + per-sample details.
    """
    vlm.eval()
    # Newer transformers checks _is_stateful on the class; OpenVLA doesn't define it.
    if not hasattr(vlm.__class__, "_is_stateful"):
        vlm.__class__._is_stateful = False

    image_transform = vlm.vision_backbone.get_image_transform()
    tokenizer = vlm.llm_backbone.get_tokenizer()
    prompt_builder_fn = vlm.llm_backbone.prompt_builder_fn

    n_groups = action_tokenizer.vq_vae.vqvae_groups  # number of VQ tokens to generate
    action_tok_begin = action_tokenizer.action_token_begin_idx
    action_tok_end = action_tokenizer.action_token_end_idx

    results = []
    # Shuffle val indices for diverse episode coverage
    rng = np.random.RandomState(42)
    shuffled = rng.permutation(val_indices).tolist()
    indices = shuffled[:num_samples]

    for idx in tqdm(indices, desc="AR eval"):
        sample = dataset.samples[idx]
        front_pil = Image.fromarray(sample["front"])
        wrist_pil = Image.fromarray(sample["wrist"])
        instruction = sample["instruction"]
        gt_action = sample["action"][0].copy()  # first step of chunk (raw)

        # Build prompt
        prompt_builder = prompt_builder_fn("openvla")
        prompt_builder.add_turn(
            "human", f"What action should the robot take to {instruction}?"
        )
        prompt_text = prompt_builder.get_prompt()

        # Tokenize text
        input_ids = tokenizer(
            prompt_text, truncation=True, return_tensors="pt"
        ).input_ids.to(device)

        # Image transform
        pixel_values = image_transform([front_pil, wrist_pil])
        if isinstance(pixel_values, torch.Tensor):
            pixel_values = pixel_values[None, ...].to(device)
        elif isinstance(pixel_values, dict):
            pixel_values = {k: v[None, ...].to(device) for k, v in pixel_values.items()}

        # Generate token IDs via HF GenerationMixin path (not PrismaticVLM.generate wrapper).
        # min_new_tokens prevents early EOS termination before all action tokens are generated.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            generated_ids = super(PrismaticVLM, vlm).generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                max_new_tokens=n_groups,
                min_new_tokens=n_groups,
                do_sample=False,
            )

        # Verify actual generation length
        n_generated = generated_ids.shape[1] - input_ids.shape[1]
        pred_token_ids = generated_ids[0, input_ids.shape[1]:input_ids.shape[1] + n_groups].cpu().numpy()

        # Check if generated tokens are in valid action token range
        in_range = ((pred_token_ids >= action_tok_begin) &
                    (pred_token_ids < action_tok_end))
        valid_ratio = in_range.mean()
        pred_norm = action_tokenizer.decode_token_ids_to_actions(pred_token_ids)
        if isinstance(pred_norm, torch.Tensor):
            pred_norm = pred_norm.cpu().numpy()
        pred_norm = np.array(pred_norm, dtype=np.float32).flatten()

        # Denormalize: first 6 dims with mean/std, gripper (last) stays raw
        pred_raw = pred_norm.copy()
        n_cont = min(len(norm_mean), len(pred_raw) - 1)
        pred_raw[:n_cont] = pred_norm[:n_cont] * norm_std[:n_cont] + norm_mean[:n_cont]

        # Per-dim errors
        n_dim = min(len(pred_raw), len(gt_action))
        abs_err = np.abs(pred_raw[:n_dim] - gt_action[:n_dim])

        results.append({
            "idx": int(idx),
            "ep_idx": sample["ep_idx"],
            "instruction": instruction,
            "pred_raw": pred_raw[:n_dim].tolist(),
            "gt_raw": gt_action[:n_dim].tolist(),
            "abs_err": abs_err.tolist(),
            "l1": float(abs_err.mean()),
            "mse": float(((pred_raw[:n_dim] - gt_action[:n_dim]) ** 2).mean()),
            "pred_token_ids": pred_token_ids.tolist(),
            "valid_token_ratio": float(valid_ratio),
            "n_generated": int(n_generated),
        })

    # Aggregate
    all_l1 = [r["l1"] for r in results]
    all_mse = [r["mse"] for r in results]
    per_dim_mae = {}
    for d in range(min(7, n_dim)):
        vals = [r["abs_err"][d] for r in results if d < len(r["abs_err"])]
        per_dim_mae[DIM_NAMES[d]] = float(np.mean(vals)) if vals else 0.0

    return {
        "num_samples": len(results),
        "n_groups": n_groups,
        "action_tok_begin": action_tok_begin,
        "action_tok_end": action_tok_end,
        "l1_mean": float(np.mean(all_l1)),
        "l1_std": float(np.std(all_l1)),
        "mse_mean": float(np.mean(all_mse)),
        "mse_std": float(np.std(all_mse)),
        "per_dim_mae": per_dim_mae,
        "samples": results,
    }


# ---------------------------------------------------------------------------
# Pretty print
# ---------------------------------------------------------------------------

def print_results(val_loss, token_acc, token_total, ar):
    print("\n" + "=" * 70)
    print("  Evaluation Results")
    print("=" * 70)

    print(f"\n  [Teacher-Forcing]")
    print(f"    Val CE Loss:    {val_loss:.6f}")
    print(f"    Token Accuracy: {token_acc:.2f}%  ({token_total} positions)")

    print(f"\n  [Autoregressive] ({ar['num_samples']} samples)")
    print(f"    L1  (mean±std): {ar['l1_mean']:.6f} ± {ar['l1_std']:.6f}")
    print(f"    MSE (mean±std): {ar['mse_mean']:.6f} ± {ar['mse_std']:.6f}")
    print(f"    Per-dim MAE:")
    for dim, mae in ar["per_dim_mae"].items():
        print(f"      {dim:8s}: {mae:.6f}")

    # ── Generation validity check ──
    samples = ar["samples"]
    if samples:
        valid_ratios = [s.get("valid_token_ratio", 0) for s in samples]
        mean_valid = np.mean(valid_ratios)
        n_full_gen = sum(1 for s in samples if s.get("n_generated", 0) >= ar.get("n_groups", 7))
        print(f"\n  [Generation Check]")
        print(f"    Valid action token ratio: {mean_valid:.1%}  "
              f"(expected range [{ar.get('action_tok_begin', '?')}, {ar.get('action_tok_end', '?')}))")
        if mean_valid < 0.5:
            print(f"    ⚠ Most generated tokens are OUTSIDE the VQ action token range!")
            print(f"      → Model is generating EOS/text tokens instead of action tokens.")

    # ── Collapse detection ──
    if samples:
        pred_set = set(tuple(round(x, 5) for x in s["pred_raw"]) for s in samples)
        token_set = set(tuple(s.get("pred_token_ids", [])) for s in samples)
        n_unique_preds = len(pred_set)
        n_unique_tokens = len(token_set)
        collapse_ratio = n_unique_preds / len(samples)
        print(f"\n  [Collapse Check]")
        print(f"    Unique predictions: {n_unique_preds}/{len(samples)} "
              f"({collapse_ratio:.1%})")
        print(f"    Unique token seqs:  {n_unique_tokens}/{len(samples)}")
        if collapse_ratio < 0.1:
            print(f"    ⚠ MODEL COLLAPSE DETECTED — model outputs nearly identical "
                  f"predictions regardless of input!")

    # ── Per-episode breakdown ──
    ep_errors = {}
    for s in samples:
        ep = s["ep_idx"]
        if ep not in ep_errors:
            ep_errors[ep] = []
        ep_errors[ep].append(s["l1"])
    if ep_errors:
        print(f"\n  [Per-Episode L1] ({len(ep_errors)} episodes)")
        for ep in sorted(ep_errors.keys()):
            errs = ep_errors[ep]
            print(f"    ep={ep:3d}: L1={np.mean(errs):.6f} ± {np.std(errs):.6f}  "
                  f"(n={len(errs)})")

    # ── Diverse sample predictions (pick from different episodes) ──
    shown_eps = set()
    show_samples = []
    for s in samples:
        if s["ep_idx"] not in shown_eps and len(show_samples) < 5:
            show_samples.append(s)
            shown_eps.add(s["ep_idx"])
    # Fill remaining slots if < 5 episodes
    if len(show_samples) < 5:
        for s in samples:
            if s not in show_samples and len(show_samples) < 5:
                show_samples.append(s)

    print(f"\n  Sample Predictions (diverse episodes):")
    fmt = lambda v: [f"{x:.5f}" for x in v]
    for s in show_samples:
        print(f"\n  {'─' * 60}")
        print(f"  ep={s['ep_idx']}  instruction: {s['instruction'][:50]}")
        print(f"    GT:   {fmt(s['gt_raw'])}")
        print(f"    Pred: {fmt(s['pred_raw'])}")
        print(f"    Err:  {fmt(s['abs_err'])}")
        print(f"    L1={s['l1']:.6f}  MSE={s['mse']:.6f}")
        if "pred_token_ids" in s:
            print(f"    Token IDs: {s['pred_token_ids']}")
    print("=" * 70)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Evaluate fine-tuned MiniVLA (best.pt)")
    # Model
    p.add_argument("--pretrained_checkpoint",
                   default="minivla-libero90-prismatic/checkpoints/latest-checkpoint.pt")
    p.add_argument("--checkpoint",
                   default="runs/vla-wrist-vq/checkpoints/best.pt",
                   help="Fine-tuned state_dict (.pt)")
    p.add_argument("--hf_token", default=".hf_token")
    p.add_argument("--image_sequence_len", type=int, default=2)
    # Data
    p.add_argument("--data_dir", default="VLA_C2/episodes")
    p.add_argument("--ep_start", type=int, default=0)
    p.add_argument("--ep_end",   type=int, default=59)
    p.add_argument("--chunk_len", type=int, default=8)
    p.add_argument("--val_ratio", type=float, default=0.2)
    # Action tokenizer
    p.add_argument("--action_tokenizer", default="wrist_vq_extra_action_tokenizer")
    p.add_argument("--normalizer_path",
                   default="vq/pretrain_vq+mx-my_wrist_data+fach-7+ng-7+nemb-256+nlatent-512/normalizer.json")
    # Eval
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--num_samples", type=int, default=100,
                   help="Max samples for autoregressive eval")
    p.add_argument("--output", default=None,
                   help="Save results JSON (default: <checkpoint_dir>/eval_results.json)")
    p.add_argument("--debug", action="store_true",
                   help="Quick test with 5 samples")
    args = p.parse_args()

    if args.debug:
        args.num_samples = 5

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── HF token ──
    hf_token_path = Path(args.hf_token)
    if hf_token_path.exists():
        hf_token = hf_token_path.read_text().strip()
    elif args.hf_token in os.environ:
        hf_token = os.environ[args.hf_token]
    else:
        hf_token = None

    # ── Load base model ──
    print(f"[INFO] Loading base VLA from {args.pretrained_checkpoint}")
    vlm = load_vla(
        args.pretrained_checkpoint,
        hf_token=hf_token,
        load_for_training=False,
        image_sequence_len=args.image_sequence_len,
    )

    # ── Load fine-tuned weights ──
    print(f"[INFO] Loading fine-tuned weights from {args.checkpoint}")
    state_dict = torch.load(args.checkpoint, map_location="cpu")
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]

    missing_keys, unexpected_keys = vlm.load_state_dict(state_dict, strict=False)
    print(
        f"[INFO] load_state_dict: missing={len(missing_keys)}, unexpected={len(unexpected_keys)}"
    )
    if missing_keys:
        print(f"[INFO] missing sample: {missing_keys[:8]}")
    if unexpected_keys:
        print(f"[INFO] unexpected sample: {unexpected_keys[:8]}")
    vlm = vlm.to(device).eval()

    # ── Tokenizer / Transform ──
    tokenizer = vlm.llm_backbone.get_tokenizer()
    image_transform = vlm.vision_backbone.get_image_transform()
    prompt_builder_fn = vlm.llm_backbone.prompt_builder_fn
    action_tokenizer = ACTION_TOKENIZERS[args.action_tokenizer](tokenizer)
    print(f"[INFO] Action tokenizer: {args.action_tokenizer}")

    # ── Normalizer (mean / std) ──
    with open(args.normalizer_path, "r") as f:
        norm = json.load(f)
    # support both "mean"/"std" and "mean6"/"std6" keys
    norm_mean = np.array(norm.get("mean", norm.get("mean6")), dtype=np.float32)
    norm_std = np.array(norm.get("std", norm.get("std6")), dtype=np.float32)
    print(f"[INFO] Normalizer: mean shape={norm_mean.shape}, std shape={norm_std.shape}")

    # ── Dataset (no augmentation for eval) ──
    print(f"[INFO] Loading dataset from {args.data_dir}")
    full_dataset = PklWristDataset(
        data_dir=args.data_dir,
        action_tokenizer=action_tokenizer,
        image_transform=image_transform,
        tokenizer=tokenizer,
        prompt_builder_fn=prompt_builder_fn,
        normalizer_path=args.normalizer_path,
        chunk_len=args.chunk_len,
        ep_start=args.ep_start,
        ep_end=args.ep_end,
        augment=False,
    )

    # ── Val split (same seed as training) ──
    train_idx, val_idx, val_eps = split_by_episode(full_dataset, args.val_ratio)
    val_dataset = Subset(full_dataset, val_idx)
    print(f"[Split] train={len(train_idx)}, val={len(val_idx)} (val eps: {sorted(val_eps)})")

    collator = PaddedCollatorForActionPrediction(
        model_max_length=tokenizer.model_max_length,
        pad_token_id=tokenizer.pad_token_id,
        padding_side="right",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    # ── 1) Teacher-forcing val loss ──
    print("\n[EVAL] Computing teacher-forcing val loss...")
    val_loss = compute_val_loss(vlm, val_loader, device)

    # ── 2) Token accuracy ──
    print("[EVAL] Computing token accuracy...")
    token_acc, token_total = compute_token_accuracy(vlm, val_loader, device)

    # ── 3) Autoregressive generation ──
    print(f"[EVAL] Running autoregressive eval ({args.num_samples} samples)...")
    ar_results = evaluate_autoregressive(
        vlm, full_dataset, val_idx, action_tokenizer,
        norm_mean, norm_std, device,
        num_samples=args.num_samples,
    )

    # ── Print results ──
    print_results(val_loss, token_acc, token_total, ar_results)

    # ── Save JSON ──
    if args.output is None:
        ckpt_dir = Path(args.checkpoint).parent
        args.output = str(ckpt_dir / "eval_results.json")

    save_data = {
        "checkpoint": args.checkpoint,
        "val_loss": val_loss,
        "token_accuracy": token_acc,
        "token_positions": token_total,
        "ar_l1_mean": ar_results["l1_mean"],
        "ar_l1_std": ar_results["l1_std"],
        "ar_mse_mean": ar_results["mse_mean"],
        "ar_mse_std": ar_results["mse_std"],
        "ar_per_dim_mae": ar_results["per_dim_mae"],
        "ar_num_samples": ar_results["num_samples"],
        "samples": ar_results["samples"][:20],
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\n[SAVED] {args.output}")


if __name__ == "__main__":
    main()
