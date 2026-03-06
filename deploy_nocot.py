#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
deploy_nocot.py

train_nocot.py (VLANoCotModel) 체크포인트를 Franka 로봇에 배포하는 스크립트.
- VLANoCotModel: PrismaticVLM (frozen) + LoRA + 256-class action head
- Front/Gripper 이미지를 각각 별도 처리 (vision backbone 2회)
- generate_action()으로 8개 VQ-VAE 코드 autoregressive 생성
- VQ-VAE decoder로 연속 action 복원 후 EEF delta 제어

실행:
  python deploy_nocot.py
"""

import os
import sys

# GPU 0번 강제 할당
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PEFT_DISABLE_BNB"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import time
import json
import numpy as np
import torch
import torch.nn as nn
import cv2
import threading
import copy
from PIL import Image
from dataclasses import dataclass
from typing import Dict

import matplotlib
matplotlib.use('Agg')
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

# NoCot 체크포인트 경로 (train_nocot.py가 저장한 .pt 파일)
NOCOT_CHECKPOINT = os.path.join(PROJECT_ROOT, "checkpoints/vla_nocot/best_checkpoint.pt")

# VQ-VAE
VQVAE_CKPT      = os.path.join(PROJECT_ROOT, "vla-scripts/vqvae_ckpts_final_0116/vqvae_final.pt")
NORMALIZER_PATH  = os.path.join(PROJECT_ROOT, "vla-scripts/vqvae_ckpts_final_0116/normalizer.json")

# 카메라 토픽
FRONT_CAM_TOPIC   = "/camera1/color/image_raw"
GRIPPER_CAM_TOPIC = "/camera4/color/image_raw"

ROBOT_CMD_TOPIC    = "/ee_pose_cmd"
CURRENT_POSE_TOPIC = "/franka_robot_state_broadcaster/current_pose"

# 100Hz 제어 파라미터
CONTROL_HZ       = 100.0
MAX_STEP_LINEAR  = 0.001   # 1mm
MAX_STEP_ANGULAR = 0.005

# 이동 후 대기 시간 (초)
MOVE_SETTLE_TIME = 0.5

# GPU
if not torch.cuda.is_available():
    print("[CRITICAL] GPU not found!")
    sys.exit(1)
DEVICE = "cuda"

os.environ["PRISMATIC_DATA_ROOT"] = os.path.join(PROJECT_ROOT, "prismatic")

# ========================= VQ-VAE Decoder =============================
@dataclass
class ActionNormalizer:
    mean6: np.ndarray
    std6: np.ndarray

    @staticmethod
    def from_dict(d: Dict) -> "ActionNormalizer":
        return ActionNormalizer(
            np.asarray(d["mean6"], dtype=np.float32),
            np.asarray(d["std6"], dtype=np.float32),
        )

    def denormalize(self, actions: np.ndarray) -> np.ndarray:
        a = actions.astype(np.float32).copy()
        a[..., :6] = (a[..., :6] * (self.std6 + 1e-12)) + self.mean6
        return a


class VectorQuantizer(nn.Module):
    def __init__(self, n_embed, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(n_embed, embed_dim)


class VqVaeMini(nn.Module):
    def __init__(self, chunk_len=8, embed_dim=256, vqvae_n_embed=1024, vqvae_groups=8):
        super().__init__()
        self.chunk_len = chunk_len
        self.embed_dim = embed_dim
        self.vqvae_groups = vqvae_groups
        self.vqvae_n_embed = vqvae_n_embed
        self.vq = VectorQuantizer(n_embed=vqvae_n_embed, embed_dim=embed_dim)
        self.decoder = nn.Sequential(
            nn.Linear(vqvae_groups * embed_dim, 512), nn.ReLU(True),
            nn.Linear(512, 512), nn.ReLU(True),
            nn.Linear(512, chunk_len * 7),
        )

    @torch.no_grad()
    def decode_from_global_ids(self, global_ids):
        if isinstance(global_ids, list):
            global_ids = torch.tensor(global_ids, device=DEVICE, dtype=torch.long)
        local_codes = global_ids % self.vqvae_n_embed
        z_q = self.vq.embedding(local_codes).reshape(1, -1)
        return self.decoder(z_q).view(self.chunk_len, 7).detach().cpu().numpy()


# ========================= CONTROLLER =============================
class NoCotDeployController(Node):
    def __init__(self):
        super().__init__('nocot_deploy_controller')
        self.get_logger().info("Initializing NoCot Deploy Controller...")
        self.cb_group = ReentrantCallbackGroup()
        self.bridge = CvBridge()

        # ── VQ-VAE Decoder ──
        with open(NORMALIZER_PATH, "r") as f:
            self.normalizer = ActionNormalizer.from_dict(json.load(f))
        self.vq_model = VqVaeMini().to(DEVICE)
        self.vq_model.load_state_dict(
            torch.load(VQVAE_CKPT, map_location="cpu")["model"], strict=False
        )
        self.vq_model.eval()

        # ── VLANoCotModel 로드 ──
        self.get_logger().info(f"Loading VLANoCotModel from {NOCOT_CHECKPOINT}...")
        self._load_nocot_model()

        # ── ROS Setup ──
        self.sub_front = self.create_subscription(
            RosImage, FRONT_CAM_TOPIC, self.front_img_callback, 1,
            callback_group=self.cb_group,
        )
        self.sub_gripper = self.create_subscription(
            RosImage, GRIPPER_CAM_TOPIC, self.gripper_img_callback, 1,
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

        # ── Instruction ──
        self.text = "pick up the red block to left pink cup"

        # ── State ──
        self.current_pose = None
        self.target_pose_msg = None
        self.latest_front_img = None
        self.latest_gripper_img = None
        self.last_img_log_time = time.time()
        self.gripper_closed = False
        self.initial_pose_received = False
        self.running = True
        self.visual_debug_img = None

        self.history_dx, self.history_dy, self.history_dz = [], [], []
        self.plot_saved = False

        # ── Threads ──
        threading.Thread(target=self.publish_loop, daemon=True).start()
        threading.Thread(target=self.main_process_loop, daemon=True).start()

        self.get_logger().info("NoCot Controller ready!")

    # ────────────────────────────────────────────
    # Model Loading
    # ────────────────────────────────────────────

    def _load_nocot_model(self):
        """VLANoCotModel + 체크포인트 로드"""
        from vla_nocot_model import VLANoCotModel, NoCotConfig

        config = NoCotConfig()
        self.model = VLANoCotModel(config).to(DEVICE)

        # 체크포인트 로드
        checkpoint = torch.load(NOCOT_CHECKPOINT, map_location=DEVICE)
        model_state = self.model.state_dict()
        ckpt_state = checkpoint['model_state_dict']

        # shape가 맞는 파라미터만 로드
        filtered_state = {}
        for k, v in ckpt_state.items():
            if k in model_state and model_state[k].shape == v.shape:
                filtered_state[k] = v

        missing, unexpected = self.model.load_state_dict(filtered_state, strict=False)
        if missing:
            self.get_logger().info(f"  Missing keys: {len(missing)}")
        if unexpected:
            self.get_logger().info(f"  Unexpected keys: {len(unexpected)}")

        self.model.eval()
        self.tokenizer = self.model.tokenizer
        self.image_transform = self.model.image_transform

        self.get_logger().info(
            f"  Model loaded: {sum(p.numel() for p in self.model.parameters()):,} params"
        )
        self.get_logger().info(
            f"  Checkpoint epoch={checkpoint.get('epoch', '?')}, "
            f"step={checkpoint.get('global_step', '?')}, "
            f"val_loss={checkpoint.get('val_loss', '?')}"
        )

    # ────────────────────────────────────────────
    # ROS Callbacks
    # ────────────────────────────────────────────

    def pose_callback(self, msg: PoseStamped):
        self.current_pose = msg
        if not self.initial_pose_received:
            self.target_pose_msg = copy.deepcopy(msg)
            self.initial_pose_received = True
            self.get_logger().info("Robot Pose Received! Position Locked.")

    def front_img_callback(self, msg):
        self.latest_front_img = msg

    def gripper_img_callback(self, msg):
        self.latest_gripper_img = msg

    # ────────────────────────────────────────────
    # Control
    # ────────────────────────────────────────────

    def publish_loop(self):
        """100Hz Heartbeat"""
        period = 1.0 / CONTROL_HZ
        while rclpy.ok() and self.running:
            loop_start = time.time()
            if self.initial_pose_received and self.target_pose_msg is not None:
                self.target_pose_msg.header.stamp = self.get_clock().now().to_msg()
                self.target_pose_msg.header.frame_id = "fr3_link0"
                self.pub.publish(self.target_pose_msg)
            elapsed = time.time() - loop_start
            if elapsed < period:
                time.sleep(period - elapsed)

    def update_target_pose(self, delta_pos, delta_euler):
        """Micro-step update"""
        if self.target_pose_msg is None:
            return
        p = self.target_pose_msg.pose.position
        q = self.target_pose_msg.pose.orientation

        curr_pos = np.array([p.x, p.y, p.z])
        curr_rot = R.from_quat([q.x, q.y, q.z, q.w])

        new_pos = curr_pos + delta_pos
        new_rot = R.from_euler('xyz', delta_euler) * curr_rot

        self.target_pose_msg.pose.position.x = new_pos[0]
        self.target_pose_msg.pose.position.y = new_pos[1]
        self.target_pose_msg.pose.position.z = new_pos[2]

        nq = new_rot.as_quat()
        self.target_pose_msg.pose.orientation.x = nq[0]
        self.target_pose_msg.pose.orientation.y = nq[1]
        self.target_pose_msg.pose.orientation.z = nq[2]
        self.target_pose_msg.pose.orientation.w = nq[3]

    # ────────────────────────────────────────────
    # Image Processing
    # ────────────────────────────────────────────

    def get_processed_images(self):
        """Front/Gripper 이미지를 각각 image_transform 적용하여 반환

        Returns:
            pixel_values_front: dict{'dino': tensor, 'siglip': tensor} or None
            pixel_values_gripper: dict{'dino': tensor, 'siglip': tensor} or None
            debug_img: BGR numpy array for visualization
        """
        front_msg = self.latest_front_img
        grip_msg = self.latest_gripper_img

        if front_msg is None or grip_msg is None:
            return None, None, None

        # ROS Image → PIL
        cv_front = self.bridge.imgmsg_to_cv2(front_msg, "bgr8")
        cv_grip = self.bridge.imgmsg_to_cv2(grip_msg, "bgr8")
        rgb_front = cv2.cvtColor(cv_front, cv2.COLOR_BGR2RGB)
        rgb_grip = cv2.cvtColor(cv_grip, cv2.COLOR_BGR2RGB)

        pil_front = Image.fromarray(rgb_front).convert('RGB')
        pil_grip = Image.fromarray(rgb_grip).convert('RGB')

        # Debug 시각화용 (concat)
        debug_concat = np.hstack([
            cv2.resize(cv_front, (320, 240)),
            cv2.resize(cv_grip, (320, 240)),
        ])

        # image_transform 적용 (각각 별도 처리)
        pv_front = self.image_transform(pil_front)
        pv_grip = self.image_transform(pil_grip)

        # dict가 아닌 경우 fallback
        if not isinstance(pv_front, dict):
            import torchvision.transforms as T
            to_tensor = T.ToTensor()
            pv_front = {"dino": to_tensor(pil_front), "siglip": to_tensor(pil_front)}
            pv_grip = {"dino": to_tensor(pil_grip), "siglip": to_tensor(pil_grip)}

        # batch 차원 추가 + GPU
        pixel_values_front = {
            k: v.unsqueeze(0).to(DEVICE, dtype=torch.bfloat16) for k, v in pv_front.items()
        }
        pixel_values_gripper = {
            k: v.unsqueeze(0).to(DEVICE, dtype=torch.bfloat16) for k, v in pv_grip.items()
        }

        return pixel_values_front, pixel_values_gripper, debug_concat

    # ────────────────────────────────────────────
    # Inference
    # ────────────────────────────────────────────

    def run_inference(self, pixel_values_front, pixel_values_gripper):
        """NoCot 모델 inference → denormalized action chunk [8, 7]

        Returns:
            action_chunk: np.ndarray [8, 7] denormalized
            vq_codes: list[int] 8개 VQ-VAE 코드 (0~1023)
        """
        # 학습 시 prompt: "Instruction: {instruction}"
        prompt = f"Instruction: {self.text}"

        # 토크나이즈
        tokens = self.tokenizer(
            prompt,
            add_special_tokens=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"].to(DEVICE)
        attention_mask = tokens["attention_mask"].to(DEVICE)

        # generate_action: autoregressive 8-step → VQ-VAE codes [1, 8]
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred_vq_codes = self.model.generate_action(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values_front=pixel_values_front,
                pixel_values_gripper=pixel_values_gripper,
                num_action_tokens=8,
            )

        vq_codes = pred_vq_codes[0].cpu().tolist()  # [8]

        # VQ-VAE decode → normalized action → denormalize
        raw_action = self.vq_model.decode_from_global_ids(vq_codes)  # [8, 7]
        denorm_action = self.normalizer.denormalize(raw_action)      # [8, 7]

        return denorm_action, vq_codes

    # ────────────────────────────────────────────
    # Main Loop
    # ────────────────────────────────────────────

    def main_process_loop(self):
        while not self.initial_pose_received:
            time.sleep(0.1)

        step_count = 0
        period = 1.0 / CONTROL_HZ
        self.get_logger().info("Logic Loop Started.")

        while rclpy.ok() and self.running:
            pv_front, pv_grip, debug_img = self.get_processed_images()

            if pv_front is None:
                if time.time() - self.last_img_log_time > 1.0:
                    self.get_logger().warn("Waiting for images...")
                    self.last_img_log_time = time.time()
                time.sleep(0.01)
                continue

            try:
                step_count += 1

                # Debug View
                self.visual_debug_img = debug_img
                if self.visual_debug_img is not None:
                    cv2.putText(
                        self.visual_debug_img, f"Step {step_count}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
                    )

                # Inference
                action_chunk, vq_codes = self.run_inference(pv_front, pv_grip)

                # Action Parsing (첫 step 사용)
                current_action = action_chunk[0]
                full_d_xyz = current_action[:3]
                full_d_rpy = current_action[3:6]
                raw_vals = action_chunk[:, 6]

                # Logging
                print("-" * 50)
                print(f"[Step {step_count:03d}] VQ codes: {vq_codes}")
                print(f"  Gripper Raw (8 steps): {np.round(raw_vals, 3)}")

                binarized_vals = (raw_vals > 0.8).astype(float)
                gripper_val = np.mean(binarized_vals)

                state_str = "CLOSED" if self.gripper_closed else "OPEN"
                print(f"  State: {state_str} | Avg Score: {gripper_val:.4f}")
                print(f"  Move Delta: {np.round(full_d_xyz, 4)}")
                print("-" * 50)

                # Plot Logging
                self.history_dx.append(full_d_xyz[0])
                self.history_dy.append(full_d_xyz[1])
                self.history_dz.append(full_d_xyz[2])
                if not self.plot_saved and len(self.history_dx) >= 300:
                    self.save_delta_plot()
                    self.plot_saved = True

                # 1. Gripper
                self.handle_gripper_with_timing(raw_vals)

                # 2. Movement (Interpolation)
                dist = np.linalg.norm(full_d_xyz)
                rot_mag = np.linalg.norm(full_d_rpy)
                steps_needed = int(max(
                    dist / MAX_STEP_LINEAR,
                    rot_mag / MAX_STEP_ANGULAR,
                    1,
                ))

                chunk_pos = full_d_xyz / steps_needed
                chunk_euler = full_d_rpy / steps_needed

                for _ in range(steps_needed):
                    loop_start = time.time()
                    self.update_target_pose(chunk_pos, chunk_euler)
                    elapsed = time.time() - loop_start
                    if elapsed < period:
                        time.sleep(period - elapsed)

                # Settle
                time.sleep(MOVE_SETTLE_TIME)

            except Exception as e:
                print(f"Error: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(1.0)

    # ────────────────────────────────────────────
    # Gripper
    # ────────────────────────────────────────────

    def handle_gripper_with_timing(self, raw_vals):
        target_state = None
        wait_steps = 0
        detected = False

        if not self.gripper_closed:
            indices = np.where(raw_vals > 5.0)[0]
            if len(indices) > 0:
                wait_steps = indices[0]
                target_state = True
                detected = True
        else:
            indices = np.where(raw_vals < -0.5)[0]
            if len(indices) > 0:
                wait_steps = indices[0]
                target_state = False
                detected = True

        if detected:
            delay_time = wait_steps * 0.5
            if delay_time > 0:
                time.sleep(delay_time)

            if target_state is True:
                self.get_logger().info(
                    f"[GRIPPER] Closing (Index {wait_steps})... Freezing 1s."
                )
                self.grasp_cli.send_goal_async(
                    Grasp.Goal(width=0.01, force=40.0, speed=0.1)
                )
                self.gripper_closed = True
            elif target_state is False:
                self.get_logger().info(
                    f"[GRIPPER] Opening (Index {wait_steps})... Freezing 1s."
                )
                self.move_cli.send_goal_async(Move.Goal(width=0.08, speed=0.1))
                self.gripper_closed = False

            time.sleep(1.0)

    # ────────────────────────────────────────────
    # Utils
    # ────────────────────────────────────────────

    def save_delta_plot(self):
        try:
            plt.figure(figsize=(10, 10))
            steps = range(1, len(self.history_dx) + 1)
            plt.subplot(3, 1, 1); plt.plot(steps, self.history_dx, 'r'); plt.ylabel('X')
            plt.subplot(3, 1, 2); plt.plot(steps, self.history_dy, 'g'); plt.ylabel('Y')
            plt.subplot(3, 1, 3); plt.plot(steps, self.history_dz, 'b'); plt.ylabel('Z')
            plt.savefig(os.path.join(PROJECT_ROOT, "delta_log_nocot.png"))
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
    rclpy.init()
    node = NoCotDeployController()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=ros_spin_thread, args=(executor,), daemon=True).start()

    try:
        while rclpy.ok():
            if node.visual_debug_img is not None:
                cv2.imshow("NoCot Deploy", node.visual_debug_img)
            if cv2.waitKey(10) & 0xFF == ord('q'):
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
