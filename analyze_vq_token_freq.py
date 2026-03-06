import argparse, glob, json, pickle
from collections import Counter
import numpy as np
import torch
from vqvae.vqvae import VqVae

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vq_dir", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--normalizer", required=True)
    ap.add_argument("--chunk_len", type=int, default=8)
    ap.add_argument("--ep_start", type=int, default=0)
    ap.add_argument("--ep_end", type=int, default=59)
    args = ap.parse_args()

    cfg = json.load(open(f"{args.vq_dir}/config.json"))
    cfg["load_dir"] = f"{args.vq_dir}/checkpoints/model.pt"
    cfg["eval"] = True
    cfg["device"] = "cpu"
    vq = VqVae(**cfg)

    norm = json.load(open(args.normalizer))
    mean = np.array(norm["mean"], dtype=np.float32)
    std = np.array(norm["std"], dtype=np.float32)

    total = 0
    all_ctr = Counter()
    group_ctrs = [Counter() for _ in range(vq.vqvae_groups)]

    for fp in sorted(glob.glob(f"{args.data_dir}/episode_*.pkl")):
        ep_idx = int(fp.split("_")[-1].split(".")[0])
        if not (args.ep_start <= ep_idx <= args.ep_end):
            continue
        ep = pickle.load(open(fp, "rb"))
        for t in range(len(ep) - args.chunk_len + 1):
            chunk = np.array([ep[t+k]["action"] for k in range(args.chunk_len)], dtype=np.float32)
            chunk[:, :-1] = (chunk[:, :-1] - mean) / std
            x = torch.from_numpy(chunk).reshape(1, vq.input_dim_h, vq.input_dim_w)
            with torch.no_grad():
                _, code = vq.get_code(x)
            code = code[0].cpu().numpy().tolist()
            all_ctr.update(code)
            for g, c in enumerate(code):
                group_ctrs[g][c] += 1
            total += 1

    print(f"windows={total}, groups={vq.vqvae_groups}, n_embed={vq.vqvae_n_embed}")
    print(f"unique_global={len(all_ctr)}/{vq.vqvae_n_embed}")
    tot_codes = sum(all_ctr.values())
    print("Top-20 global:")
    for i, (k,v) in enumerate(all_ctr.most_common(20), 1):
        print(f"{i:2d}. code={k:3d} count={v:8d} ratio={100*v/max(1,tot_codes):6.3f}%")

    print("\\nPer-group top-10:")
    for g, ctr in enumerate(group_ctrs):
        print(f"[group {g}] unique={len(ctr)}")
        for i, (k,v) in enumerate(ctr.most_common(10), 1):
            print(f"  {i:2d}. code={k:3d} count={v:8d}")

if __name__ == "__main__":
    main()