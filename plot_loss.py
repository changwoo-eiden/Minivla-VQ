#!/usr/bin/env python3
"""
VLA CoT Training Loss 시각화 스크립트

지원하는 로그 형식:
  1) JSON 파일:    loss_history.json (train_cot.py에서 생성)
  2) tqdm 진행바:  loss=11.6692, lr=0.000005, step=53
  3) Step 로그:    [Step 50] avg_loss=1.2345, lr=0.000123
  4) Epoch 결과:   Train Loss: 0.8453 / Val Loss: 0.9123
  5) Action L1:    Avg Action L1: 0.123456
  6) VQVAE 로그:   [Epoch 0] Average Loss: 0.1234

사용법:
  python plot_loss.py <log_file>                    # 기본 (loss_curve.png 저장)
  python plot_loss.py <log_file> -o my_plot.png     # 출력 파일명 지정
  python plot_loss.py <log_file> --smooth 20        # 이동평균 윈도우 크기

  # JSON 파일 예시
  python plot_loss.py checkpoints/vla_cot/loss_history.json
"""

import re
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_json(json_path):
    """JSON 파일에서 loss history 로드 (train_cot.py 형식)"""
    with open(json_path, 'r') as f:
        data = json.load(f)

    # JSON 형식: [{"step": 1, "epoch": 0, "loss": 2.34, "lr": 0.00005}, ...]
    step_losses = [(item['step'], item['loss']) for item in data]
    step_lrs = [(item['step'], item['lr']) for item in data]

    return {
        "step_losses": step_losses,
        "step_lrs": step_lrs,
        "epoch_train": [],
        "epoch_val": [],
        "epoch_l1": [],
        "vqvae_losses": [],
    }


def parse_log(log_path):
    """로그 파일을 파싱하여 step/epoch 별 메트릭 추출"""
    # JSON 파일인 경우 전용 파서 사용
    if log_path.endswith('.json'):
        return parse_json(log_path)

    # Step-level 메트릭 (tqdm + [Step N] 로그)
    step_losses = []   # (step, loss)
    step_lrs = []      # (step, lr)

    # Epoch-level 메트릭
    epoch_train = []   # (epoch, loss)
    epoch_val = []     # (epoch, loss)
    epoch_l1 = []      # (epoch, l1)

    # VQVAE epoch 로그
    vqvae_losses = []  # (epoch, loss)

    current_epoch = 0

    with open(log_path, "r") as f:
        for line in f:
            # --- tqdm 진행바에서 loss/lr/step 추출 ---
            # 형식: loss=11.6692, lr=0.000005, step=53]
            # 또는: Training Epoch N: ... loss=11.6692, lr=0.000005, step=53]
            tqdm_match = re.search(
                r"loss=([0-9.]+).*?lr=([0-9.eE+-]+).*?step=(\d+)", line
            )
            if tqdm_match:
                loss = float(tqdm_match.group(1))
                lr = float(tqdm_match.group(2))
                step = int(tqdm_match.group(3))
                step_losses.append((step, loss))
                step_lrs.append((step, lr))
                continue

            # --- [Step N] avg_loss=X 또는 [step N] loss=X ---
            step_match = re.search(
                r"\[(?:S|s)tep\s+(\d+)\]\s*(?:avg_)?loss=([0-9.]+)(?:.*?lr=([0-9.]+))?", line
            )
            if step_match:
                step = int(step_match.group(1))
                loss = float(step_match.group(2))
                step_losses.append((step, loss))
                if step_match.group(3):
                    step_lrs.append((step, float(step_match.group(3))))
                continue

            # --- Epoch N/M 또는 Epoch N Results ---
            epoch_header = re.search(r"Epoch\s+(\d+)(?:/\d+)?", line)
            if epoch_header:
                current_epoch = int(epoch_header.group(1))

            # --- Train Loss: X.XXXX ---
            train_match = re.search(r"Train Loss:\s+([0-9.]+)", line)
            if train_match:
                epoch_train.append((current_epoch, float(train_match.group(1))))
                continue

            # --- Val Loss: X.XXXX ---
            val_match = re.search(r"Val Loss:\s+([0-9.]+)", line)
            if val_match:
                epoch_val.append((current_epoch, float(val_match.group(1))))
                continue

            # --- Avg Action L1: X.XXXXXX ---
            l1_match = re.search(r"Avg Action L1:\s+([0-9.]+)", line)
            if l1_match:
                epoch_l1.append((current_epoch, float(l1_match.group(1))))
                continue

            # --- VQVAE: [Epoch N] Average Loss: X.XXXX ---
            vqvae_match = re.search(
                r"\[Epoch\s+(\d+)\]\s*Average Loss:\s+([0-9.]+)", line
            )
            if vqvae_match:
                vqvae_losses.append(
                    (int(vqvae_match.group(1)), float(vqvae_match.group(2)))
                )
                continue

    return {
        "step_losses": step_losses,
        "step_lrs": step_lrs,
        "epoch_train": epoch_train,
        "epoch_val": epoch_val,
        "epoch_l1": epoch_l1,
        "vqvae_losses": vqvae_losses,
    }


def moving_average(values, window):
    """이동평균 계산"""
    if window <= 1 or len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot(data, output_path, smooth_window):
    has_steps = len(data["step_losses"]) > 0
    has_epochs = len(data["epoch_train"]) > 0 or len(data["epoch_val"]) > 0
    has_l1 = len(data["epoch_l1"]) > 0
    has_vqvae = len(data["vqvae_losses"]) > 0
    has_lr = len(data["step_lrs"]) > 0

    if not any([has_steps, has_epochs, has_vqvae]):
        print("로그에서 loss 데이터를 찾을 수 없습니다.")
        sys.exit(1)

    # 서브플롯 개수 결정
    n_plots = 0
    if has_steps:
        n_plots += 1
    if has_epochs or has_vqvae:
        n_plots += 1
    if has_l1:
        n_plots += 1
    if has_lr:
        n_plots += 1
    n_plots = max(n_plots, 1)

    fig, axes = plt.subplots(n_plots, 1, figsize=(12, 4 * n_plots), squeeze=False)
    axes = axes.flatten()
    ax_idx = 0

    # ── 1. Step-level Loss ──
    if has_steps:
        ax = axes[ax_idx]; ax_idx += 1
        steps = [s for s, _ in data["step_losses"]]
        losses = [l for _, l in data["step_losses"]]

        ax.plot(steps, losses, alpha=0.3, color="C0", linewidth=0.5, label="Raw Loss")
        if smooth_window > 1 and len(losses) >= smooth_window:
            smoothed = moving_average(losses, smooth_window)
            offset = smooth_window // 2
            ax.plot(
                steps[offset : offset + len(smoothed)],
                smoothed,
                color="C0",
                linewidth=1.5,
                label=f"Smoothed (window={smooth_window})",
            )
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.set_title("Step-level Training Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # ── 2. Epoch-level Loss ──
    if has_epochs or has_vqvae:
        ax = axes[ax_idx]; ax_idx += 1

        if has_epochs:
            if data["epoch_train"]:
                epochs_t = [e for e, _ in data["epoch_train"]]
                losses_t = [l for _, l in data["epoch_train"]]
                ax.plot(epochs_t, losses_t, "o-", color="C0", label="Train Loss")
            if data["epoch_val"]:
                epochs_v = [e for e, _ in data["epoch_val"]]
                losses_v = [l for _, l in data["epoch_val"]]
                ax.plot(epochs_v, losses_v, "s-", color="C1", label="Val Loss")
        elif has_vqvae:
            epochs_vq = [e for e, _ in data["vqvae_losses"]]
            losses_vq = [l for _, l in data["vqvae_losses"]]
            ax.plot(epochs_vq, losses_vq, "o-", color="C2", label="VQVAE Loss")

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Epoch-level Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # ── 3. Action L1 ──
    if has_l1:
        ax = axes[ax_idx]; ax_idx += 1
        epochs_l1 = [e for e, _ in data["epoch_l1"]]
        values_l1 = [v for _, v in data["epoch_l1"]]
        ax.plot(epochs_l1, values_l1, "^-", color="C3", label="Avg Action L1")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("L1 Distance")
        ax.set_title("Action L1 Distance")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # ── 4. Learning Rate ──
    if has_lr:
        ax = axes[ax_idx]; ax_idx += 1
        lr_steps = [s for s, _ in data["step_lrs"]]
        lr_vals = [v for _, v in data["step_lrs"]]
        ax.plot(lr_steps, lr_vals, color="C4", linewidth=1)
        ax.set_xlabel("Step")
        ax.set_ylabel("Learning Rate")
        ax.set_title("Learning Rate Schedule")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved to {output_path}")

    # 요약 출력
    if has_steps:
        print(f"  Step losses: {len(data['step_losses'])} points "
              f"(step {steps[0]}~{steps[-1]})")
        print(f"  Final loss: {losses[-1]:.4f}")
    if data["epoch_train"]:
        print(f"  Epoch train losses: {[f'{l:.4f}' for _, l in data['epoch_train']]}")
    if data["epoch_val"]:
        print(f"  Epoch val losses:   {[f'{l:.4f}' for _, l in data['epoch_val']]}")
    if data["epoch_l1"]:
        print(f"  Epoch action L1:    {[f'{v:.6f}' for _, v in data['epoch_l1']]}")


def merge_data(data_list):
    """여러 로그 파일의 파싱 결과를 병합"""
    merged = {k: [] for k in data_list[0]}
    for d in data_list:
        for k in merged:
            merged[k].extend(d[k])
    return merged


def main():
    parser = argparse.ArgumentParser(description="VLA CoT Training Loss 시각화")
    parser.add_argument("log_files", nargs="+", help="학습 로그 파일 경로 (여러 개 가능)")
    parser.add_argument("-o", "--output", default="loss_curve.png",
                        help="출력 이미지 파일명 (default: loss_curve.png)")
    parser.add_argument("--smooth", type=int, default=10,
                        help="이동평균 윈도우 크기 (default: 10)")
    args = parser.parse_args()

    data_list = [parse_log(f) for f in args.log_files]
    data = merge_data(data_list) if len(data_list) > 1 else data_list[0]
    print(f"Parsed {len(args.log_files)} log file(s)")
    plot(data, args.output, args.smooth)


if __name__ == "__main__":
    main()
