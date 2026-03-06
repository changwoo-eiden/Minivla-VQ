#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Patch vqvae_code_mapping.json token IDs:
  default: index -> ((vocab_size - 1) - index)

Usage:
  python3 fix_token_mapping.py
  python3 fix_token_mapping.py --path /path/to/vqvae_code_mapping.json
  python3 fix_token_mapping.py --target-end 151920
  python3 fix_token_mapping.py --dry-run
"""

import argparse
import json
from pathlib import Path


def _ensure_top_k_entries(mapping: dict, top_k: int) -> tuple[dict, int]:
    """index/vq 매핑이 top_k 개수를 만족하도록 보정"""
    idx_to_vq = {int(k): int(v) for k, v in mapping.get("index_to_vqvae", {}).items()}
    vq_to_idx = {int(k): int(v) for k, v in mapping.get("vqvae_to_index", {}).items()}
    freq = {int(k): int(v) for k, v in mapping.get("frequency", {}).items()}

    target_indices = set(range(top_k))
    current_indices = set(idx_to_vq.keys())
    missing_indices = sorted(target_indices - current_indices)
    used_vq_codes = set(idx_to_vq.values())

    # 빈도 높은 순으로 후보 선택
    freq_candidates = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    candidates = [code for code, _ in freq_candidates if code not in used_vq_codes]
    # 부족하면 codebook 전체(0~1023)에서 채움
    candidates.extend([c for c in range(1024) if c not in used_vq_codes and c not in candidates])

    added = 0
    for idx, code in zip(missing_indices, candidates):
        idx_to_vq[idx] = int(code)
        vq_to_idx[int(code)] = idx
        used_vq_codes.add(int(code))
        added += 1

    # top_k 범위 밖 인덱스는 제거
    idx_to_vq = {k: v for k, v in idx_to_vq.items() if 0 <= k < top_k}
    vq_to_idx = {v: k for k, v in idx_to_vq.items()}

    mapping["index_to_vqvae"] = {str(k): v for k, v in sorted(idx_to_vq.items())}
    mapping["vqvae_to_index"] = {str(k): v for k, v in sorted(vq_to_idx.items())}
    return mapping, added


def patch_mapping(mapping: dict, target_end: int) -> tuple[dict, int]:
    index_to_qwen = mapping.get("index_to_qwen_token_id")
    if not isinstance(index_to_qwen, dict):
        raise ValueError("Missing or invalid 'index_to_qwen_token_id'")

    top_k = int(mapping.get("top_k", 256))
    mapping, added = _ensure_top_k_entries(mapping, top_k)

    keys = sorted(int(k) for k in mapping["index_to_vqvae"].keys())
    if not keys:
        raise ValueError("'index_to_qwen_token_id' is empty")

    patched = {}
    changed = 0
    for idx in keys:
        new_id = target_end - idx
        old_id = int(index_to_qwen.get(str(idx), new_id))
        patched[str(idx)] = new_id
        if old_id != new_id:
            changed += 1

    mapping["index_to_qwen_token_id"] = patched
    mapping["qwen_token_id_start"] = min(patched.values())
    mapping["qwen_token_id_end"] = max(patched.values())
    mapping["top_k"] = len(patched)
    return mapping, changed + added


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--path",
        default="vqvae_code_mapping.json",
        help="Path to mapping json",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print summary without writing file",
    )
    parser.add_argument(
        "--target-end",
        type=int,
        default=None,
        help="Highest token id to use for index 0 (default: qwen_vocab_size-1 from mapping, else 151920)",
    )
    args = parser.parse_args()

    path = Path(args.path)
    if not path.exists():
        raise FileNotFoundError(f"Not found: {path}")

    mapping = json.loads(path.read_text())
    if args.target_end is not None:
        target_end = int(args.target_end)
    elif "qwen_vocab_size" in mapping:
        target_end = int(mapping["qwen_vocab_size"]) - 1
    else:
        target_end = 151920

    mapping, changed = patch_mapping(mapping, target_end)

    new_start = mapping["qwen_token_id_start"]
    new_end = mapping["qwen_token_id_end"]
    print(f"Patched entries: {changed}")
    print(f"New token ID range: {new_start} ~ {new_end}")

    if args.dry_run:
        print("Dry run: no file written")
        return

    path.write_text(json.dumps(mapping, indent=2) + "\n")
    print(f"Updated: {path}")


if __name__ == "__main__":
    main()
