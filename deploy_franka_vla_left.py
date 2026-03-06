#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
import pickle
import numpy as np
import torch
import cv2
import importlib.util
import threading
from PIL import Image

# ROS 2 Libraries
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup
from sensor_msgs.msg import Image as RosImage
from sensor_msgs.msg import JointState
from franka_msgs.action import Move, Grasp
from cv_bridge import CvBridge

# =============================================================================
# [설정]
# =============================================================================
BASE_MODEL_PATH = "saved_models/minivla-qwen2.5-base"
LORA_PATH       = "runs/finetune-vq-minivla/epoch_322/lora_adapter"
VQVAE_CKPT      = "vqvae_ckpts/vqvae_best.pt"
STATS_PATH      = "vqvae_ckpts/dataset_stats.pkl"

VQVAE_N_EMBED = 1024 
VQVAE_HIDDEN_DIM = 512  
ACTION_DIM    = 8
CHUNK_LEN     = 8

CAMERA_TOPIC    = "/camera1/color/image_raw"
ROBOT_CMD_TOPIC = "/q_desired"
CURRENT_JOINT_TOPIC = "/joint_states"

JOINT_NAMES = [
    'fr3_joint1', 'fr3_joint2', 'fr3_joint3', 'fr3_joint4',
    'fr3_joint5', 'fr3_joint6', 'fr3_joint7'
]

# 🕹️ [튜닝]
CONTROL_HZ       = 50     
SMOOTHING_FACTOR = 0.15   
LOOK_AHEAD_IDX   = 4      
MAX_JOINT_DELTA  = 0.1    

# Stuck Breaker
STUCK_THRESHOLD  = 0.02   
STUCK_PATIENCE   = 3      
FORCE_STEP_IDX   = 7      

os.environ["PRISMATIC_DATA_ROOT"] = "data" 
os.environ["PEFT_DISABLE_BNB"] = "1"

class MockBnBSubmodule: pass
class MockBnB:
    def __init__(self):
        self.nn = MockBnBSubmodule()
        self.__spec__ = importlib.util.spec_from_loader("bitsandbytes", loader=None)
sys.modules["bitsandbytes"] = MockBnB()
sys.modules["bitsandbytes.nn"] = sys.modules["bitsandbytes"].nn

from peft import PeftModel
from prismatic.models.load import load as load_vla
from vqvae.vqvae import VqVae 

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

class MiniVLATokenDebugController(Node):
    def __init__(self):
        super().__init__('minivla_token_debug_controller')
        self.bridge = CvBridge()
        self.cb_group = ReentrantCallbackGroup()

        # 1. 모델 로드
        self.get_logger().info("Loading MiniVLA Models...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.vla = load_vla(BASE_MODEL_PATH)
        self.vla.__class__._is_stateful = False 
        self.tokenizer = self.vla.llm_backbone.tokenizer
        
        total_new_tokens = 8 * VQVAE_N_EMBED
        new_tokens = [f"<act_{i:04d}>" for i in range(total_new_tokens)]
        self.tokenizer.add_tokens(new_tokens)
        self.vla.llm_backbone.llm.resize_token_embeddings(len(self.tokenizer))
        self.vla.to(self.device, dtype=torch.float16)
        
        self.vla.llm_backbone.llm = PeftModel.from_pretrained(
            self.vla.llm_backbone.llm, LORA_PATH
        )
        
        self.vq_model = VqVae(ACTION_DIM, CHUNK_LEN, VQVAE_HIDDEN_DIM, VQVAE_N_EMBED).to(self.device)
        self.vq_model.load_state_dict(torch.load(VQVAE_CKPT, map_location=self.device))
        self.vq_model.eval()
        
        with open(STATS_PATH, "rb") as f:
            stats = pickle.load(f)
        self.action_min = stats['min']
        self.action_max = stats['max']
        
        # 2. ROS 연결
        self.sub = self.create_subscription(
            RosImage, CAMERA_TOPIC, self.img_callback, 1, callback_group=self.cb_group)
        
        self.joint_sub = self.create_subscription(
            JointState, CURRENT_JOINT_TOPIC, self.joint_callback, 10, callback_group=self.cb_group)
        
        self.pub = self.create_publisher(JointState, ROBOT_CMD_TOPIC, 1)
        self.move_cli = ActionClient(self, Move, "/fr3_gripper/move", callback_group=self.cb_group)
        self.grasp_cli = ActionClient(self, Grasp, "/fr3_gripper/grasp", callback_group=self.cb_group)
        
        self.instruction = "pick up the object to left" 
        self.current_joints = None
        self.target_joints = None
        self.gripper_closed = False
        self.is_processing = False 
        self.stuck_counter = 0
        
        self.visual_debug_img = None 
        
        self.timer = self.create_timer(1.0 / CONTROL_HZ, self.control_loop, callback_group=self.cb_group)
        
        self.get_logger().info("="*60)
        self.get_logger().info("🚀 [TOKEN DEBUG] Showing Generated Action Tokens")
        self.get_logger().info("   - Watch the 'Parsed Tokens' list!")
        self.check_connection()
        self.get_logger().info("="*60)

    def check_connection(self):
        time.sleep(1)
        if self.pub.get_subscription_count() > 0:
            print("✅ [Ready] 로봇 드라이버 연결됨.")
        else:
            print("❌ [Wait] 로봇 드라이버 없음.")

    def joint_callback(self, msg):
        if len(msg.position) >= 7:
            self.current_joints = np.array(msg.position[:7], dtype=np.float32)
            if self.target_joints is None:
                self.target_joints = self.current_joints.copy()

    def control_loop(self):
        if self.current_joints is None or self.target_joints is None:
            return

        error = self.target_joints - self.current_joints
        error = np.clip(error, -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
        cmd_pos = self.current_joints + (error * SMOOTHING_FACTOR)
        
        joint_msg = JointState()
        joint_msg.header.stamp = self.get_clock().now().to_msg()
        joint_msg.name = JOINT_NAMES
        joint_msg.position = cmd_pos.tolist()
        self.pub.publish(joint_msg)

    def img_callback(self, msg):
        if self.is_processing: return
        self.is_processing = True

        if self.current_joints is None:
            self.is_processing = False
            return

        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # 이미지 체크
            img_mean = np.mean(cv_img)
            
            debug_view = cv_img.copy()
            cv2.putText(debug_view, f"Stuck: {self.stuck_counter}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            self.visual_debug_img = debug_view 
            
            pil_img = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
            
        except Exception as e:
            print(f"\r[Error] Img Proc: {e}")
            self.is_processing = False
            return
        
        print("\r[Thinking] ...", end="", flush=True)
        
        with torch.no_grad():
            output = self.vla.generate(
                pil_img, self.instruction, max_new_tokens=15, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id
            )
            
        if isinstance(output, str): decoded = output
        elif isinstance(output, list): decoded = output[0]
        else: decoded = self.tokenizer.batch_decode(output, skip_special_tokens=False)[0]
        
        # [TOKEN DEBUG] Raw String 보기
        raw_decoded_string = decoded

        decoded = decoded.replace("><", "> <")
        tokens = []
        for s in decoded.split():
            if s.startswith("<act_") and s.endswith(">"):
                try: tokens.append(int(s[5:-1]) % VQVAE_N_EMBED)
                except: pass
        
        # ---------------------------------------------------------------------
        # 🔥 [여기가 요청하신 핵심 부분]
        # ---------------------------------------------------------------------
        print("\n" + "="*50)
        print(f"📸 Image Mean: {img_mean:.1f}")
        print(f"📜 [LLM Raw String] : \"{raw_decoded_string}\"")
        print(f"🎟️ [Parsed Tokens]  : {tokens}") 
        
        if len(tokens) < 8:
            print("⚠️ [WARNING] Not enough tokens generated! Robot will NOT move.")
            print("="*50 + "\n")
            self.is_processing = False
            return
        
        tokens = tokens[:8]
        # ---------------------------------------------------------------------
        
        with torch.no_grad():
            codes = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(self.device)
            quantized_list = [torch.nn.functional.embedding(codes[:, g], self.vq_model.quantizer.codebook[g]) for g in range(8)]
            concat = torch.cat(quantized_list, dim=1)
            pred_norm = self.vq_model.decoder(concat).view(8, 8).detach().cpu().numpy()
            
        pred_action_chunk = (pred_norm + 1) / 2 * (self.action_max - self.action_min) + self.action_min
        
        # --- Stuck Logic ---
        temp_target_idx = LOOK_AHEAD_IDX
        temp_target = pred_action_chunk[temp_target_idx][:7]
        
        delta_raw = np.max(np.abs(temp_target - self.current_joints))
        if delta_raw < STUCK_THRESHOLD:
            self.stuck_counter += 1
        else:
            self.stuck_counter = 0 
            
        is_stuck = False
        if self.stuck_counter >= STUCK_PATIENCE:
            temp_target_idx = FORCE_STEP_IDX
            temp_target = pred_action_chunk[temp_target_idx][:7]
            is_stuck = True
            self.stuck_counter = 0

        self.target_joints = temp_target 

        # Gripper
        raw_val = pred_action_chunk[temp_target_idx][7]
        sig_val = sigmoid(raw_val)
        bin_val = 1.0 if sig_val > 0.5 else 0.0
        self.control_gripper(bin_val)
        
        print(f"🦾 [Action] G_bin:{int(bin_val)} | Target Updated")
        print("="*50 + "\n")
        
        self.is_processing = False

    def control_gripper(self, val):
        threshold = 0.5 
        if val > threshold and not self.gripper_closed:
            goal = Grasp.Goal()
            goal.width = 0.01; goal.force = 40.0; goal.speed = 0.1
            self.grasp_cli.send_goal_async(goal)
            self.gripper_closed = True
        elif val <= threshold and self.gripper_closed:
            goal = Move.Goal()
            goal.width = 0.08; goal.speed = 0.1
            self.move_cli.send_goal_async(goal)
            self.gripper_closed = False

def ros_spin_thread(executor):
    try:
        executor.spin()
    except Exception as e:
        print(f"ROS Spin Error: {e}")

def main():
    rclpy.init()
    node = MiniVLATokenDebugController()
    
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    
    spin_thread = threading.Thread(target=ros_spin_thread, args=(executor,), daemon=True)
    spin_thread.start()
    
    try:
        while rclpy.ok():
            if node.visual_debug_img is not None:
                cv2.imshow("Robot View", node.visual_debug_img)
            
            key = cv2.waitKey(10) & 0xFF
            if key == ord('q'):
                break
            time.sleep(0.01)
            
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()