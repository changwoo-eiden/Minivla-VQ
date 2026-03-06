#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
deploy_dual_cam_sync.py

[수정 요청 반영]
1. Sync Logic 적용: 
   - Inference -> Command Loop -> **Wait (Settle)** -> Next Inference
   - 명령을 다 보낸 후, 로봇이 실제로 도착할 때까지 잠시 대기(0.5초)하여 타이밍 엇박자 해결.
2. 나머지 로직(그리퍼, 모델 로딩 등)은 기존 유지.
"""

import os
import sys

# ★★★ [중요] GPU 0번 강제 할당 ★★★
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PEFT_DISABLE_BNB"] = "1"

import time
import json
import numpy as np
import torch
import cv2
import threading
import copy
import types
import importlib.util
from PIL import Image
from dataclasses import dataclass
from typing import Dict, List

# Matplotlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ROS 2 Libraries
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup
from sensor_msgs.msg import Image as RosImage
from geometry_msgs.msg import PoseStamped
from franka_msgs.action import Move, Grasp
from cv_bridge import CvBridge
from torch import nn

# Math
from scipy.spatial.transform import Rotation as R
from peft import PeftModel

# ========================= SETTINGS =============================
PROJECT_ROOT = os.path.expanduser("~/minivla_tg")
BASE_MODEL_DIR  = os.path.join(PROJECT_ROOT, "minivla-libero90-prismatic")

# ★ 학습시킨 체크포인트 경로
LORA_DIR        = os.path.join(PROJECT_ROOT, "epoch_0300") 

VQVAE_CKPT      = os.path.join(PROJECT_ROOT, "vla-scripts/vqvae_ckpts_final_0116/vqvae_final.pt")
NORMALIZER_PATH = os.path.join(PROJECT_ROOT, "vla-scripts/vqvae_ckpts_final_0116/normalizer.json")
USED_CODES_PATH = os.path.join(PROJECT_ROOT, "vla-scripts/vqvae_ckpts_final_0116/used_codes.json")

# 카메라 토픽
FRONT_CAM_TOPIC    = "/camera1/color/image_raw" 
GRIPPER_CAM_TOPIC  = "/camera4/color/image_raw" 

ROBOT_CMD_TOPIC    = "/ee_pose_cmd" 
CURRENT_POSE_TOPIC = "/franka_robot_state_broadcaster/current_pose"

# 100Hz 제어 파라미터
CONTROL_HZ       = 100.0   
MAX_STEP_LINEAR  = 0.001   # 1mm
MAX_STEP_ANGULAR = 0.005   

# ★★★ [NEW] 이동 후 대기 시간 (초) ★★★
# 이 시간이 너무 짧으면 명령이 씹히고, 너무 길면 동작이 끊겨 보입니다.
# 0.5초 정도면 로봇이 안정화되기에 충분합니다.
MOVE_SETTLE_TIME = 0.5

# GPU 체크
if not torch.cuda.is_available():
    print("❌ [CRITICAL ERROR] GPU not found! Check CUDA drivers.")
    sys.exit(1)
DEVICE = "cuda"

os.environ["PRISMATIC_DATA_ROOT"] = os.path.join(PROJECT_ROOT, "prismatic")

# Bitsandbytes Dummy Patch
def _install_bnb_dummy():
    if "bitsandbytes" in sys.modules and getattr(sys.modules["bitsandbytes"], "__spec__", None) is not None: return
    bnb = types.ModuleType("bitsandbytes")
    bnb.__spec__ = importlib.util.spec_from_loader("bitsandbytes", loader=None)
    bnb.nn = types.ModuleType("bitsandbytes.nn")
    sys.modules["bitsandbytes"] = bnb
    sys.modules["bitsandbytes.nn"] = bnb.nn
_install_bnb_dummy()

from prismatic.models.load import load as load_vla
from prismatic.extern.hf.processing_prismatic import PrismaticProcessor

# ========================= HELPERS =============================
@dataclass
class ActionNormalizer:
    mean6: np.ndarray
    std6: np.ndarray
    @staticmethod
    def from_dict(d: Dict) -> "ActionNormalizer":
        return ActionNormalizer(np.asarray(d["mean6"], dtype=np.float32), np.asarray(d["std6"], dtype=np.float32))
    def denormalize(self, actions: np.ndarray) -> np.ndarray:
        a = actions.astype(np.float32).copy()
        a[..., :6] = (a[..., :6] * (self.std6 + 1e-12)) + self.mean6
        return a

class VectorQuantizer(nn.Module):
    def __init__(self, n_embed, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(n_embed, embed_dim)

class VqVaeMini(nn.Module):
    def __init__(self, chunk_len=8, embed_dim=256, vqvae_n_embed=1024, vqvae_groups=8, **kwargs):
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
class MiniVLAContinuousController(Node):
    def __init__(self):
        super().__init__('minivla_dual_cam_controller')
        self.get_logger().info("🚀 Initializing [Dual Camera Controller]...")
        self.cb_group = ReentrantCallbackGroup()
        self.bridge = CvBridge()
        
        # Load Models
        with open(NORMALIZER_PATH, "r") as f: self.normalizer = ActionNormalizer.from_dict(json.load(f))
        self.vq_model = VqVaeMini().to(DEVICE)
        self.vq_model.load_state_dict(torch.load(VQVAE_CKPT, map_location="cpu")["model"], strict=False)
        self.vq_model.eval()

        self.get_logger().info(" -> Loading VLA Model...")
        self.vla = load_vla(BASE_MODEL_DIR)
        self.vla.to(DEVICE, dtype=torch.bfloat16)
        self.vla.vision_backbone.to(dtype=torch.bfloat16)
        self.vla.projector.to(dtype=torch.bfloat16)

        self.tokenizer = self.vla.llm_backbone.tokenizer
        if len(self.tokenizer) < 152000:
            self.tokenizer.add_tokens([f"<act_{i:04d}>" for i in range(8 * 1024)])
            self.vla.llm_backbone.llm.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)
        
        self.processor = PrismaticProcessor.from_pretrained(BASE_MODEL_DIR, trust_remote_code=True)
        self.processor.tokenizer = self.tokenizer 
        
        def unwrap_list_hook(module, input, output):
            if isinstance(output, (list, tuple)): return output[0]
            return output
        for name, child in self.vla.vision_backbone.named_children():
            if "dino" in name.lower() or "siglip" in name.lower():
                child.register_forward_hook(unwrap_list_hook)

        self.get_logger().info(f" -> Loading LoRA from {LORA_DIR}")
        self.vla.llm_backbone.llm = PeftModel.from_pretrained(self.vla.llm_backbone.llm, LORA_DIR)
        self.vla.eval()

        # Masking
        with open(USED_CODES_PATH, "r") as f: used_codes = json.load(f)
        allowed_ids = set()
        for g in range(8):
            for c in used_codes:
                tid = self.tokenizer.convert_tokens_to_ids(f"<act_{g * 1024 + int(c):04d}>")
                if isinstance(tid, int): allowed_ids.add(tid)
        self.allowed_tensor = torch.tensor(list(allowed_ids), device=DEVICE, dtype=torch.long)

        # ROS Setup
        self.sub_front = self.create_subscription(RosImage, FRONT_CAM_TOPIC, self.front_img_callback, 1, callback_group=self.cb_group)
        self.sub_gripper = self.create_subscription(RosImage, GRIPPER_CAM_TOPIC, self.gripper_img_callback, 1, callback_group=self.cb_group)
        
        self.pose_sub = self.create_subscription(PoseStamped, CURRENT_POSE_TOPIC, self.pose_callback, 10, callback_group=self.cb_group)
        self.pub = self.create_publisher(PoseStamped, ROBOT_CMD_TOPIC, 1)
        self.move_cli = ActionClient(self, Move, "/fr3_gripper/move", callback_group=self.cb_group)
        self.grasp_cli = ActionClient(self, Grasp, "/fr3_gripper/grasp", callback_group=self.cb_group)

        # ★★★ Instruction 설정 ★★★
        self.text = "pick up the red block to left pink cup" 
        
        # State
        self.current_pose = None
        self.target_pose_msg = None
        
        # Image Buffers
        self.latest_front_img = None
        self.latest_gripper_img = None
        self.last_img_log_time = time.time()
        
        self.gripper_closed = False
        self.initial_pose_received = False
        self.running = True
        self.visual_debug_img = None
        
        self.history_dx, self.history_dy, self.history_dz = [], [], []
        self.plot_saved = False
        
        # Threads
        threading.Thread(target=self.publish_loop, daemon=True).start()
        threading.Thread(target=self.main_process_loop, daemon=True).start()
        
        self.get_logger().info("✅ Ready to rock with DUAL CAMERAS!")

    def pose_callback(self, msg: PoseStamped):
        self.current_pose = msg
        if not self.initial_pose_received:
            self.target_pose_msg = copy.deepcopy(msg)
            self.initial_pose_received = True
            self.get_logger().info(f"✅ Robot Pose Received! Position Locked.")

    def front_img_callback(self, msg):
        self.latest_front_img = msg

    def gripper_img_callback(self, msg):
        self.latest_gripper_img = msg

    def publish_loop(self):
        """ 100Hz Heartbeat """
        period = 1.0 / CONTROL_HZ
        while rclpy.ok() and self.running:
            loop_start = time.time()
            if self.initial_pose_received and self.target_pose_msg is not None:
                self.target_pose_msg.header.stamp = self.get_clock().now().to_msg()
                self.target_pose_msg.header.frame_id = "fr3_link0"
                self.pub.publish(self.target_pose_msg)
            
            elapsed = time.time() - loop_start
            if elapsed < period: time.sleep(period - elapsed)

    def update_target_pose(self, delta_pos, delta_euler):
        """ Micro-step update """
        if self.target_pose_msg is None: return
        p, q = self.target_pose_msg.pose.position, self.target_pose_msg.pose.orientation
        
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

    def get_processed_input_image(self):
        front_msg = self.latest_front_img
        grip_msg = self.latest_gripper_img
        
        if front_msg is None or grip_msg is None:
            return None, None

        cv_front = self.bridge.imgmsg_to_cv2(front_msg, "bgr8")
        cv_grip  = self.bridge.imgmsg_to_cv2(grip_msg, "bgr8")
        rgb_front = cv2.cvtColor(cv_front, cv2.COLOR_BGR2RGB)
        rgb_grip  = cv2.cvtColor(cv_grip,  cv2.COLOR_BGR2RGB)

        pil_front = Image.fromarray(rgb_front)
        pil_grip  = Image.fromarray(rgb_grip)

        total_width = pil_front.width + pil_grip.width
        max_height = max(pil_front.height, pil_grip.height)
        concat_img = Image.new('RGB', (total_width, max_height))
        concat_img.paste(pil_front, (0, 0))
        concat_img.paste(pil_grip, (pil_front.width, 0))

        final_input_img = concat_img.resize((224, 224))
        debug_concat_cv = cv2.cvtColor(np.array(concat_img), cv2.COLOR_RGB2BGR)
        debug_concat_cv = cv2.resize(debug_concat_cv, (640, 240)) 

        return final_input_img, debug_concat_cv

    def main_process_loop(self):
        """ Logic Loop """
        while not self.initial_pose_received: time.sleep(0.1)
        
        step_count = 0
        period = 1.0 / CONTROL_HZ
        self.get_logger().info("🚀 Logic Loop Started.")

        while rclpy.ok() and self.running:
            pil_input, debug_img = self.get_processed_input_image()
            
            if pil_input is None:
                if time.time() - self.last_img_log_time > 1.0:
                    self.get_logger().warn("📷 Waiting for images...")
                    self.last_img_log_time = time.time()
                time.sleep(0.01)
                continue

            try:
                step_count += 1
                
                # Debug View
                self.visual_debug_img = debug_img
                cv2.putText(self.visual_debug_img, f"Step {step_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                # Inference
                action_chunk, action_tokens = self.run_inference(pil_input)
                
                # Action Parsing
                current_action = action_chunk[0]
                full_d_xyz = current_action[:3]
                full_d_rpy = current_action[3:6]
                
                raw_vals = action_chunk[:, 6]
                
                # Debugging Log
                print("-" * 50)
                print(f"🔎 [Gripper Raw (8 steps)]: {np.round(raw_vals, 3)}")
                
                binarized_vals = (raw_vals > 0.8).astype(float)
                gripper_val = np.mean(binarized_vals)

                state_str = "CLOSED" if self.gripper_closed else "OPEN"
                print(f"[Step {step_count:03d}] State: {state_str} | Avg Score: {gripper_val:.4f}")
                print(f"           🎯 Move Delta: {np.round(full_d_xyz, 4)}")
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
                steps_needed = int(max(dist / MAX_STEP_LINEAR, rot_mag / MAX_STEP_ANGULAR, 1))
                
                chunk_pos = full_d_xyz / steps_needed
                chunk_euler = full_d_rpy / steps_needed
                
                for _ in range(steps_needed):
                    loop_start = time.time()
                    self.update_target_pose(chunk_pos, chunk_euler)
                    elapsed = time.time() - loop_start
                    if elapsed < period: time.sleep(period - elapsed)
                
                # ★★★ [Sync Fix] 이동 명령이 끝난 후 대기 (Settle Time) ★★★
                # 로봇이 물리적으로 움직일 시간을 줌 (0.5초)
                time.sleep(MOVE_SETTLE_TIME)
            
            except Exception as e:
                print(f"❌ Error: {e}")
                import traceback; traceback.print_exc()
                time.sleep(1.0)

    def run_inference(self, pil_img):
        """
        Run VLA Inference
        """
        prompt = f"{self.text}\nAction:"
        
        inputs = self.processor(images=pil_img, text=prompt, return_tensors="pt")
        
        curr_input_ids = inputs["input_ids"].to(DEVICE)
        curr_attention_mask = inputs["attention_mask"].to(DEVICE)
        
        if curr_input_ids[0, -1] == self.tokenizer.eos_token_id:
            curr_input_ids = curr_input_ids[:, :-1]
            curr_attention_mask = curr_attention_mask[:, :-1]

        clean_pixel_values = {}
        if isinstance(inputs["pixel_values"], torch.Tensor):
            clean_pixel_values["dino"] = inputs["pixel_values"].to(DEVICE, dtype=torch.bfloat16)
            clean_pixel_values["siglip"] = inputs["pixel_values"].to(DEVICE, dtype=torch.bfloat16)
        else:
            for k, v in inputs["pixel_values"].items():
                clean_pixel_values[k] = v.to(DEVICE, dtype=torch.bfloat16)

        generated_ids = []
        past_key_values = None
        
        VQVAE_N_EMBED = 1024
        
        for step_idx in range(8): 
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = self.vla(
                    input_ids=curr_input_ids, attention_mask=curr_attention_mask,
                    pixel_values=clean_pixel_values, past_key_values=past_key_values, use_cache=True
                )
            next_token_logits = outputs.logits[:, -1, :]
            past_key_values = outputs.past_key_values
            
            mask_tensor = torch.full_like(next_token_logits, float("-inf"))
            
            start_id = step_idx * VQVAE_N_EMBED
            end_id   = (step_idx + 1) * VQVAE_N_EMBED
            
            for i in range(start_id, end_id):
                 tid = self.tokenizer.convert_tokens_to_ids(f"<act_{i:04d}>")
                 if isinstance(tid, int):
                     mask_tensor[0, tid] = next_token_logits[0, tid]

            next_token = torch.argmax(mask_tensor, dim=-1).unsqueeze(0)
            
            generated_ids.append(next_token.item())
            curr_input_ids = next_token
            curr_attention_mask = torch.cat([curr_attention_mask, torch.ones((1, 1), device=DEVICE)], dim=1)

        pred_globals = []
        for tid in generated_ids:
            t_str = self.tokenizer.convert_ids_to_tokens(tid)
            if t_str and t_str.startswith("<act_"):
                try: pred_globals.append(int(t_str[5:-1]))
                except: pass
        
        if not pred_globals: pred_globals = [0] * 8
        while len(pred_globals) < 8: pred_globals.append(pred_globals[-1])
        
        raw_action = self.vq_model.decode_from_global_ids(pred_globals[:8])
        denorm_action = self.normalizer.denormalize(raw_action)
        #denorm_action[:, 6] = torch.sigmoid(torch.tensor(denorm_action[:, 6])).numpy()

        return denorm_action, pred_globals

    def handle_gripper_with_timing(self, raw_vals):
        """
        [Threshold Update]
        - 0.8 초과: 확실한 Close 신호
        - 0.2 미만: 확실한 Open 신호
        - 0.2 ~ 0.8: 애매한 구간 -> 무시 (상태 유지)
        """
        target_state = None 
        wait_steps = 0
        detected = False

        # 현재 열려있다면 -> 확실히 닫으라는 신호(> 0.8)만 찾음
        if not self.gripper_closed: 
            indices = np.where(raw_vals > 5.0)[0]
            if len(indices) > 0:
                wait_steps = indices[0] # 가장 빠른 신호
                target_state = True     # 닫기
                detected = True

        # 현재 닫혀있다면 -> 확실히 열라는 신호(< 0.2)만 찾음
        else:
            indices = np.where(raw_vals < -0.5)[0]
            if len(indices) > 0:
                wait_steps = indices[0] # 가장 빠른 신호
                target_state = False    # 열기
                detected = True

        # 3. 감지되었다면 대기 후 실행
        if detected:
            # VLA 모델의 1 Step은 보통 0.1초 간격을 의미합니다.
            delay_time = wait_steps * 0.5
            
            if delay_time > 0:
                # 해당 스텝이 올 때까지 대기
                time.sleep(delay_time)

            if target_state == True: # Close
                self.get_logger().info(f"✊ [GRIPPER] Closing (Index {wait_steps})... Freezing 1s.")
                self.grasp_cli.send_goal_async(Grasp.Goal(width=0.01, force=40.0, speed=0.1))
                self.gripper_closed = True
                
            elif target_state == False: # Open
                self.get_logger().info(f"🖐 [GRIPPER] Opening (Index {wait_steps})... Freezing 1s.")
                self.move_cli.send_goal_async(Move.Goal(width=0.08, speed=0.1))
                self.gripper_closed = False
            
            # ★ 동작 후 1초 정지 (Inference 멈춤)
            time.sleep(1.0)

    def save_delta_plot(self):
        try:
            plt.figure(figsize=(10, 10))
            steps = range(1, len(self.history_dx) + 1)
            plt.subplot(3,1,1); plt.plot(steps, self.history_dx, 'r'); plt.ylabel('X')
            plt.subplot(3,1,2); plt.plot(steps, self.history_dy, 'g'); plt.ylabel('Y')
            plt.subplot(3,1,3); plt.plot(steps, self.history_dz, 'b'); plt.ylabel('Z')
            plt.savefig(os.path.join(PROJECT_ROOT, "delta_log.png")); plt.close()
            self.get_logger().info("📊 Plot saved.")
        except: pass

def ros_spin_thread(executor):
    try: executor.spin()
    except: pass

def main():
    rclpy.init()
    node = MiniVLAContinuousController()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=ros_spin_thread, args=(executor,), daemon=True).start()
    
    try:
        while rclpy.ok():
            if node.visual_debug_img is not None:
                cv2.imshow("MiniVLA Debug", node.visual_debug_img)
            if cv2.waitKey(10) & 0xFF == ord('q'): break
    except KeyboardInterrupt: pass
    finally:
        node.running = False; node.destroy_node(); rclpy.shutdown(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()