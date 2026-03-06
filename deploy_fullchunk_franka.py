#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
deploy_fullchunk_franka.py

Fine-tuned MiniVLA (train_vla_pkl.py best.pt) → Franka EEF delta 제어
핵심: 8-step 액션 청크를 전부 순차 실행 (기존 스크립트는 첫 스텝만 사용)

Usage:
    python deploy_fullchunk_franka.py
    python deploy_fullchunk_franka.py --instruction "pick up the red block"
"""

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import argparse
import copy
import json
import threading
import time
import types
import importlib.util

import cv2
import numpy as np
import torch
from dataclasses import dataclass
from PIL import Image
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ROS 2
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup
from sensor_msgs.msg import Image as RosImage
from geometry_msgs.msg import PoseStamped
from franka_msgs.action import Move, Grasp
from cv_bridge import CvBridge

from scipy.spatial.transform import Rotation as R

# ========================= SETTINGS =============================
PROJECT_ROOT = os.path.expanduser("~/minivla_tg")

# 모델 체크포인트
BASE_CKPT = os.path.join(
    PROJECT_ROOT,
    "minivla-libero90-prismatic/checkpoints/latest-checkpoint.pt",
)
FINETUNED_CKPT = os.path.join(
    PROJECT_ROOT,
    "checkpoints/minivla_ck/best.pt",
)

# VQ-VAE (train_vq_pkl.py 학습 결과 경로)
VQ_PATH = os.path.join(
    PROJECT_ROOT,
    "vq/pretrain_vq+mx-my_wrist_data+fach-7+ng-7+nemb-256+nlatent-512",
)
NORMALIZER_PATH = os.path.join(VQ_PATH, "normalizer.json")

# HF token
HF_TOKEN_PATH = os.path.join(PROJECT_ROOT, ".hf_token")

# ROS2 토픽
FRONT_CAM_TOPIC = "/camera1/color/image_raw"
WRIST_CAM_TOPIC = "/camera4/color/image_raw"
ROBOT_CMD_TOPIC = "/ee_pose_cmd"
CURRENT_POSE_TOPIC = "/franka_robot_state_broadcaster/current_pose"

# 제어 파라미터
CONTROL_HZ = 100.0
MAX_STEP_LINEAR = 0.001       # 1mm per micro-step
MAX_STEP_ANGULAR = 0.005      # rad per micro-step

# 액션 청크 실행 타이밍
CHUNK_LEN = 8
INTER_STEP_SETTLE = 0.10      # 스텝 간 100ms
FINAL_SETTLE = 0.15           # 청크 완료 후 150ms
GRIPPER_FREEZE = 1.0          # 그리퍼 동작 후 1초

# 안전 제한
MAX_SINGLE_DELTA_LINEAR = 0.03    # 30mm (단일 스텝 상한)
MAX_SINGLE_DELTA_ANGULAR = 0.15   # rad (단일 스텝 상한)
MAX_CUMULATIVE_DISP = 0.2         # 200mm (청크 전체 상한)

# 그리퍼 임계값
GRIPPER_CLOSE_THRESH = 5.0
GRIPPER_OPEN_THRESH = -0.5

# GPU
if not torch.cuda.is_available():
    print("[ERROR] GPU not found.")
    sys.exit(1)
DEVICE = "cuda"

os.environ["PRISMATIC_DATA_ROOT"] = os.path.join(PROJECT_ROOT, "prismatic")

# bitsandbytes dummy (불필요한 의존성 회피)
def _install_bnb_dummy():
    if "bitsandbytes" in sys.modules and getattr(
        sys.modules["bitsandbytes"], "__spec__", None
    ) is not None:
        return
    bnb = types.ModuleType("bitsandbytes")
    bnb.__spec__ = importlib.util.spec_from_loader("bitsandbytes", loader=None)
    bnb.nn = types.ModuleType("bitsandbytes.nn")
    sys.modules["bitsandbytes"] = bnb
    sys.modules["bitsandbytes.nn"] = bnb.nn

_install_bnb_dummy()

from prismatic.models import load_vla


# ========================= HELPERS =============================


@dataclass
class ActionNormalizer:
    mean: np.ndarray  # (6,)
    std: np.ndarray   # (6,)

    @staticmethod
    def from_json(path: str) -> "ActionNormalizer":
        with open(path, "r") as f:
            d = json.load(f)
        # train_vq_pkl.py: "mean"/"std", 구 버전: "mean6"/"std6"
        mean = np.asarray(d.get("mean", d.get("mean6")), dtype=np.float32)
        std = np.asarray(d.get("std", d.get("std6")), dtype=np.float32)
        return ActionNormalizer(mean=mean, std=std)

    def denormalize(self, actions: np.ndarray) -> np.ndarray:
        """actions: (..., 7). 처음 6차원만 역정규화, gripper(7번째)는 그대로."""
        a = actions.astype(np.float32).copy()
        n = min(len(self.mean), a.shape[-1] - 1)
        a[..., :n] = a[..., :n] * (self.std[:n] + 1e-12) + self.mean[:n]
        return a


# ========================= CONTROLLER =============================


class FullChunkController(Node):
    def __init__(self, instruction: str):
        super().__init__("fullchunk_franka_controller")
        self.get_logger().info("Initializing FullChunkController...")
        self.cb_group = ReentrantCallbackGroup()
        self.bridge = CvBridge()
        self.instruction = instruction

        # ── Load normalizer ──
        self.normalizer = ActionNormalizer.from_json(NORMALIZER_PATH)
        self.get_logger().info(
            f"Normalizer loaded: mean shape={self.normalizer.mean.shape}"
        )

        # ── Load VLA (base + action tokenizer + VQ-VAE) ──
        hf_token = None
        if os.path.exists(HF_TOKEN_PATH):
            hf_token = open(HF_TOKEN_PATH).read().strip()

        self.get_logger().info(f"Loading base VLA from {BASE_CKPT}")
        self.vlm = load_vla(
            BASE_CKPT,
            hf_token=hf_token,
            load_for_training=False,
            image_sequence_len=2,
        )

        # ── Load fine-tuned weights ──
        self.get_logger().info(f"Loading fine-tuned weights from {FINETUNED_CKPT}")
        state_dict = torch.load(FINETUNED_CKPT, map_location="cpu")
        missing, unexpected = self.vlm.load_state_dict(state_dict, strict=False)
        if missing:
            self.get_logger().warn(f"Missing keys: {len(missing)}")
        if unexpected:
            self.get_logger().warn(f"Unexpected keys: {len(unexpected)}")

        self.vlm.to(DEVICE, dtype=torch.bfloat16)
        self.vlm.eval()

        # ── Tokenizer / image transform ──
        self.tokenizer = self.vlm.llm_backbone.get_tokenizer()
        self.image_transform = self.vlm.vision_backbone.get_image_transform()
        self.prompt_builder_fn = self.vlm.llm_backbone.prompt_builder_fn

        # ── VQ-VAE (action_tokenizer 내부에서 이미 로드됨) ──
        self.vq_vae = self.vlm.action_tokenizer.vq_vae
        self.n_groups = self.vq_vae.vqvae_groups    # 7
        self.n_embed = self.vq_vae.vqvae_n_embed    # 256
        self.tokenizer_len = len(self.tokenizer)     # use_extra=True
        self.get_logger().info(
            f"VQ-VAE: groups={self.n_groups}, codebook={self.n_embed}, "
            f"tokenizer_len={self.tokenizer_len}"
        )

        # ── ROS2 Setup ──
        self.sub_front = self.create_subscription(
            RosImage, FRONT_CAM_TOPIC, self.front_img_callback, 1,
            callback_group=self.cb_group,
        )
        self.sub_wrist = self.create_subscription(
            RosImage, WRIST_CAM_TOPIC, self.wrist_img_callback, 1,
            callback_group=self.cb_group,
        )
        self.pose_sub = self.create_subscription(
            PoseStamped, CURRENT_POSE_TOPIC, self.pose_callback, 10,
            callback_group=self.cb_group,
        )
        self.pub = self.create_publisher(PoseStamped, ROBOT_CMD_TOPIC, 1)
        self.move_cli = ActionClient(
            self, Move, "/fr3_gripper/move", callback_group=self.cb_group
        )
        self.grasp_cli = ActionClient(
            self, Grasp, "/fr3_gripper/grasp", callback_group=self.cb_group
        )

        # ── State ──
        self.current_pose = None
        self.target_pose_msg = None
        self.initial_pose_received = False
        self.gripper_closed = False
        self.running = True
        self.visual_debug_img = None

        self.latest_front_img = None
        self.latest_wrist_img = None

        self.history_dx, self.history_dy, self.history_dz = [], [], []
        self.plot_saved = False

        # ── Threads ──
        threading.Thread(target=self.publish_loop, daemon=True).start()
        threading.Thread(target=self.main_process_loop, daemon=True).start()

        self.get_logger().info(
            f"Ready. instruction=\"{self.instruction}\" | "
            f"Executing all {CHUNK_LEN} steps per chunk."
        )

    # ── ROS2 callbacks ──

    def pose_callback(self, msg: PoseStamped):
        self.current_pose = msg
        if not self.initial_pose_received:
            self.target_pose_msg = copy.deepcopy(msg)
            self.initial_pose_received = True
            self.get_logger().info("Robot pose received. Locked initial pose.")

    def front_img_callback(self, msg):
        self.latest_front_img = msg

    def wrist_img_callback(self, msg):
        self.latest_wrist_img = msg

    # ── 100Hz publish loop ──

    def publish_loop(self):
        period = 1.0 / CONTROL_HZ
        while rclpy.ok() and self.running:
            t0 = time.time()
            if self.initial_pose_received and self.target_pose_msg is not None:
                self.target_pose_msg.header.stamp = self.get_clock().now().to_msg()
                self.target_pose_msg.header.frame_id = "fr3_link0"
                self.pub.publish(self.target_pose_msg)
            elapsed = time.time() - t0
            if elapsed < period:
                time.sleep(period - elapsed)

    # ── Pose update ──

    def update_target_pose(self, delta_pos: np.ndarray, delta_euler: np.ndarray):
        if self.target_pose_msg is None:
            return
        p = self.target_pose_msg.pose.position
        q = self.target_pose_msg.pose.orientation

        curr_pos = np.array([p.x, p.y, p.z])
        curr_rot = R.from_quat([q.x, q.y, q.z, q.w])

        new_pos = curr_pos + delta_pos
        new_rot = R.from_euler("xyz", delta_euler) * curr_rot

        p.x, p.y, p.z = float(new_pos[0]), float(new_pos[1]), float(new_pos[2])
        nq = new_rot.as_quat()
        q.x, q.y, q.z, q.w = float(nq[0]), float(nq[1]), float(nq[2]), float(nq[3])

    # ── Image processing (분리 방식, concat 아님) ──

    def get_images(self):
        """Front/wrist 이미지 → pixel_values dict + debug_img."""
        front_msg = self.latest_front_img
        wrist_msg = self.latest_wrist_img
        if front_msg is None or wrist_msg is None:
            return None, None

        cv_front = self.bridge.imgmsg_to_cv2(front_msg, "bgr8")
        cv_wrist = self.bridge.imgmsg_to_cv2(wrist_msg, "bgr8")
        pil_front = Image.fromarray(cv2.cvtColor(cv_front, cv2.COLOR_BGR2RGB))
        pil_wrist = Image.fromarray(cv2.cvtColor(cv_wrist, cv2.COLOR_BGR2RGB))

        # image_transform: WrapSequenceImageTransform → {dino: (2,C,H,W), siglip: (2,C,H,W)}
        pixel_values = self.image_transform([pil_front, pil_wrist])
        if isinstance(pixel_values, torch.Tensor):
            pixel_values = pixel_values.unsqueeze(0).to(DEVICE, dtype=torch.bfloat16)
        elif isinstance(pixel_values, dict):
            pixel_values = {
                k: v.unsqueeze(0).to(DEVICE, dtype=torch.bfloat16)
                for k, v in pixel_values.items()
            }

        # Debug view
        debug_img = np.hstack([
            cv2.resize(cv_front, (320, 240)),
            cv2.resize(cv_wrist, (320, 240)),
        ])
        return pixel_values, debug_img

    # ── VLA Inference → 전체 8-step 액션 청크 ──

    @torch.no_grad()
    def run_inference(self, pixel_values) -> np.ndarray:
        """
        7 VQ 토큰 생성 → VQ-VAE 디코드 → (8, 7) 액션 청크 반환.
        역정규화 포함.
        """
        # 프롬프트 (학습과 동일한 형식)
        prompt_builder = self.prompt_builder_fn("openvla")
        prompt_builder.add_turn(
            "human",
            f"What action should the robot take to {self.instruction}?",
        )
        prompt_text = prompt_builder.get_prompt()

        input_ids = self.tokenizer(
            prompt_text, truncation=True, return_tensors="pt"
        ).input_ids.to(DEVICE)

        # Qwen2에서는 특별한 토큰 처리 불필요
        attention_mask = torch.ones_like(input_ids)

        # Autoregressive: 7 VQ 토큰 생성
        generated_token_ids = []
        past_key_values = None

        for _ in range(self.n_groups):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = self.vlm(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
            logits = outputs.logits[:, -1, :]
            past_key_values = outputs.past_key_values

            # 유효한 액션 토큰만 허용 (tokenizer_len-256 ~ tokenizer_len-1)
            mask = torch.full_like(logits, float("-inf"))
            start_tid = self.tokenizer_len - self.n_embed
            end_tid = self.tokenizer_len
            mask[0, start_tid:end_tid] = logits[0, start_tid:end_tid]

            next_token = torch.argmax(mask, dim=-1, keepdim=True)  # (1, 1)
            generated_token_ids.append(next_token.item())

            input_ids = next_token.unsqueeze(0) if next_token.dim() == 1 else next_token
            attention_mask = torch.cat(
                [attention_mask, torch.ones((1, 1), device=DEVICE, dtype=attention_mask.dtype)],
                dim=1,
            )

        # 토큰 → VQ 코드 변환
        token_ids = np.array(generated_token_ids, dtype=np.int64)
        vq_codes = self.tokenizer_len - 1 - token_ids
        vq_codes = np.clip(vq_codes, 0, self.n_embed - 1)

        # VQ-VAE 디코드 → (1, 8, 7) 전체 청크
        vq_codes_tensor = torch.tensor(
            [vq_codes], device=self.vq_vae.device, dtype=torch.long
        )
        latent = self.vq_vae.draw_code_forward(vq_codes_tensor)
        action_chunk = self.vq_vae.get_action_from_latent(latent)  # (1, 8, 7)
        action_chunk = action_chunk[0].cpu().numpy()  # (8, 7)

        # 역정규화 (처음 6차원: mean/std, gripper: 그대로)
        action_chunk = self.normalizer.denormalize(action_chunk)

        return action_chunk

    # ── 안전 검사 ──

    def check_safety(self, action_chunk: np.ndarray) -> bool:
        # NaN / Inf
        if np.any(np.isnan(action_chunk)) or np.any(np.isinf(action_chunk)):
            self.get_logger().error("SAFETY: NaN/Inf detected. Skipping chunk.")
            return False

        # 누적 이동 거리
        total_disp = np.sum(np.linalg.norm(action_chunk[:, :3], axis=1))
        if total_disp > MAX_CUMULATIVE_DISP:
            self.get_logger().error(
                f"SAFETY: Cumulative displacement {total_disp:.4f}m > "
                f"{MAX_CUMULATIVE_DISP}m. Skipping."
            )
            return False

        return True

    # ── 8-step 전부 실행 ──

    def execute_action_chunk(self, action_chunk: np.ndarray):
        """8 스텝 순차 실행: 보간 → 그리퍼 → settle."""
        period = 1.0 / CONTROL_HZ

        for step_idx in range(CHUNK_LEN):
            step = action_chunk[step_idx]  # (7,)
            delta_xyz = step[:3].copy()
            delta_rpy = step[3:6].copy()
            gripper_val = step[6]

            # 안전: 단일 스텝 delta 클램핑
            lin_mag = np.linalg.norm(delta_xyz)
            ang_mag = np.linalg.norm(delta_rpy)
            if lin_mag > MAX_SINGLE_DELTA_LINEAR:
                delta_xyz *= MAX_SINGLE_DELTA_LINEAR / lin_mag
            if ang_mag > MAX_SINGLE_DELTA_ANGULAR:
                delta_rpy *= MAX_SINGLE_DELTA_ANGULAR / ang_mag

            # 보간 스텝 수 계산
            steps_needed = int(max(
                np.linalg.norm(delta_xyz) / MAX_STEP_LINEAR,
                np.linalg.norm(delta_rpy) / MAX_STEP_ANGULAR,
                1,
            ))
            micro_pos = delta_xyz / steps_needed
            micro_euler = delta_rpy / steps_needed

            # 100Hz 보간 실행
            for _ in range(steps_needed):
                t0 = time.time()
                self.update_target_pose(micro_pos, micro_euler)
                elapsed = time.time() - t0
                if elapsed < period:
                    time.sleep(period - elapsed)

            # 그리퍼 처리 (per-step)
            self._handle_gripper(gripper_val, step_idx)

            # 로깅
            self.history_dx.append(delta_xyz[0])
            self.history_dy.append(delta_xyz[1])
            self.history_dz.append(delta_xyz[2])

            # 스텝 간 settle (마지막 스텝 제외)
            if step_idx < CHUNK_LEN - 1:
                time.sleep(INTER_STEP_SETTLE)

        # 청크 완료 후 최종 settle
        time.sleep(FINAL_SETTLE)

    def _handle_gripper(self, gripper_val: float, step_idx: int):
        if not self.gripper_closed and gripper_val > GRIPPER_CLOSE_THRESH:
            self.get_logger().info(f"[GRIPPER] Closing at step {step_idx}")
            self.grasp_cli.send_goal_async(
                Grasp.Goal(width=0.01, force=40.0, speed=0.1)
            )
            self.gripper_closed = True
            time.sleep(GRIPPER_FREEZE)

        elif self.gripper_closed and gripper_val < GRIPPER_OPEN_THRESH:
            self.get_logger().info(f"[GRIPPER] Opening at step {step_idx}")
            self.move_cli.send_goal_async(Move.Goal(width=0.08, speed=0.1))
            self.gripper_closed = False
            time.sleep(GRIPPER_FREEZE)

    # ── Main loop ──

    def main_process_loop(self):
        while not self.initial_pose_received:
            time.sleep(0.1)

        chunk_count = 0
        self.get_logger().info("Main loop started. Executing full 8-step chunks.")

        while rclpy.ok() and self.running:
            pixel_values, debug_img = self.get_images()
            if pixel_values is None:
                time.sleep(0.01)
                continue

            try:
                chunk_count += 1
                self.visual_debug_img = debug_img
                if debug_img is not None:
                    cv2.putText(
                        self.visual_debug_img,
                        f"Chunk {chunk_count}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2,
                    )

                # 추론
                t0 = time.time()
                action_chunk = self.run_inference(pixel_values)
                inf_time = time.time() - t0

                # 로그
                print("-" * 60)
                print(
                    f"[Chunk {chunk_count:03d}] inference={inf_time:.3f}s"
                )
                for i in range(CHUNK_LEN):
                    a = action_chunk[i]
                    print(
                        f"  step {i}: xyz=[{a[0]:.5f},{a[1]:.5f},{a[2]:.5f}]  "
                        f"rpy=[{a[3]:.5f},{a[4]:.5f},{a[5]:.5f}]  "
                        f"grip={a[6]:.3f}"
                    )
                print("-" * 60)

                # 안전 검사
                if not self.check_safety(action_chunk):
                    continue

                # 8스텝 전부 실행
                self.execute_action_chunk(action_chunk)

                # 플롯 저장
                if not self.plot_saved and len(self.history_dx) >= 300:
                    self._save_delta_plot()
                    self.plot_saved = True

            except Exception as e:
                self.get_logger().error(f"Error in chunk {chunk_count}: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(1.0)

    def _save_delta_plot(self):
        try:
            plt.figure(figsize=(10, 10))
            steps = range(1, len(self.history_dx) + 1)
            plt.subplot(3, 1, 1); plt.plot(steps, self.history_dx, "r"); plt.ylabel("dX")
            plt.subplot(3, 1, 2); plt.plot(steps, self.history_dy, "g"); plt.ylabel("dY")
            plt.subplot(3, 1, 3); plt.plot(steps, self.history_dz, "b"); plt.ylabel("dZ")
            plt.savefig(os.path.join(PROJECT_ROOT, "fullchunk_delta_log.png"))
            plt.close()
            self.get_logger().info("Plot saved.")
        except Exception:
            pass


# ========================= MAIN =============================


def ros_spin_thread(executor):
    try:
        executor.spin()
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--instruction",
        default="pick up the red block to left pink cup",
        help="Task instruction for the robot",
    )
    args = parser.parse_args()

    rclpy.init()
    node = FullChunkController(instruction=args.instruction)
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=ros_spin_thread, args=(executor,), daemon=True).start()

    try:
        while rclpy.ok():
            if node.visual_debug_img is not None:
                cv2.imshow("FullChunk Deploy", node.visual_debug_img)
            if cv2.waitKey(10) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        node.running = False
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
