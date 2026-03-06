#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
deploy_cot_franka.py

VLA CoT 모델을 실물 Franka 로봇에 배포
- best_checkpoint.pt 로드 (VLACoTModel)
- ROS 2 카메라 2대 구독 (Front + Gripper)
- 키보드로 instruction 입력
- CoT 추론 → VQ-VAE action 디코딩 → EE pose 제어
- 전체 CoT 출력 실시간 표시
"""

import os
import sys
import time
import re
import threading
import copy
import types
import importlib.util
import numpy as np
import torch
import cv2
from PIL import Image
from torchvision import transforms
from scipy.spatial.transform import Rotation as R

# ========================= SETTINGS =============================
PROJECT_ROOT = os.path.expanduser("~/minivla_tg")

# CoT 모델 체크포인트 (train_cot.py로 학습된 것)
CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, "checkpoints/vla_cot/best_checkpoint.pt")

# VQ-VAE 디코더
VQVAE_CKPT = os.path.join(PROJECT_ROOT, "vla-scripts/vqvae_ckpts_final_0116/vqvae_final.pt")
NORMALIZER_PATH = os.path.join(PROJECT_ROOT, "vla-scripts/vqvae_ckpts_final_0116/normalizer.json")

# ROS 2 토픽
FRONT_CAM_TOPIC = "/camera1/color/image_raw"
GRIPPER_CAM_TOPIC = "/camera4/color/image_raw"
ROBOT_CMD_TOPIC = "/ee_pose_cmd"
CURRENT_POSE_TOPIC = "/franka_robot_state_broadcaster/current_pose"

# 제어 파라미터
CONTROL_HZ = 100.0
MAX_STEP_LINEAR = 0.001    # 1mm per step
MAX_STEP_ANGULAR = 0.005   # rad per step
MOVE_SETTLE_TIME = 0.3     # 이동 후 대기 시간 (초)

# CoT 생성 파라미터
MAX_GEN_LENGTH = 2048

# GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ========================= ROS 2 IMPORTS =============================
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup
from sensor_msgs.msg import Image as RosImage
from geometry_msgs.msg import PoseStamped
from franka_msgs.action import Move, Grasp
from cv_bridge import CvBridge

# ========================= MODEL IMPORTS =============================
from vla_cot_model import VLACoTModel, CoTConfig
from vqvae_action_decoder import VQVAEActionDecoder

# ========================= IMAGE TRANSFORM =============================
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# ========================= CoT INFERENCE =============================
class CoTInference:
    """VLACoTModel을 이용한 CoT 추론"""

    def __init__(self, checkpoint_path, vqvae_path, normalizer_path, device):
        self.device = device

        # 1. 모델 로드
        print("Loading CoT model...")
        checkpoint = torch.load(checkpoint_path, map_location=device)

        config = CoTConfig()
        if 'config' in checkpoint:
            for key, value in checkpoint['config'].items():
                if hasattr(config, key):
                    setattr(config, key, value)

        self.model = VLACoTModel(config).to(device)
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        self.model.eval()

        epoch = checkpoint.get('epoch', '?')
        step = checkpoint.get('global_step', '?')
        val_loss = checkpoint.get('best_val_loss', '?')
        print(f"  Model loaded: epoch={epoch}, step={step}, val_loss={val_loss}")

        self.tokenizer = self.model.tokenizer

        # 2. VQ-VAE 디코더 로드
        print("Loading VQ-VAE decoder...")
        self.vqvae_decoder = VQVAEActionDecoder(vqvae_path, normalizer_path, device)
        print("  VQ-VAE decoder loaded")

        # VQ-VAE 토큰 ID 범위
        self.VQ_VAE_TOKEN_START = 151681  # 151643 + 22 + 16

    def generate_cot(self, instruction, pixel_values=None, max_length=MAX_GEN_LENGTH):
        """
        Autoregressive CoT 생성

        Args:
            instruction: 태스크 명령어 텍스트
            pixel_values: [2, 3, 224, 224] 이미지 텐서 (optional)
            max_length: 최대 생성 길이

        Returns:
            cot_text: 전체 CoT 출력 텍스트
            action_tokens: 파싱된 VQ-VAE 토큰 ID 리스트 (8개)
        """
        # 입력 토크나이징
        input_text = f"Instruction: {instruction}"
        input_encoding = self.tokenizer(
            input_text,
            max_length=2048,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        input_ids = input_encoding['input_ids'].to(self.device)
        attention_mask = input_encoding['attention_mask'].to(self.device)

        if pixel_values is not None:
            pixel_values = pixel_values.unsqueeze(0).to(self.device)  # [1, 2, 3, 224, 224]

        with torch.no_grad():
            # 인코더 통과
            encoder_outputs = self.model.vla_backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                output_hidden_states=True
            )
            encoder_hidden_states = encoder_outputs.last_hidden_state

            # 시작 토큰
            bos_id = self.tokenizer.bos_token_id or self.tokenizer.pad_token_id
            generated_ids = torch.full((1, 1), bos_id, device=self.device, dtype=torch.long)

            eos_count = 0
            for _ in range(max_length - 1):
                cot_outputs = self.model.cot_decoder(
                    encoder_hidden_states=encoder_hidden_states,
                    decoder_input_ids=generated_ids,
                    attention_mask=attention_mask
                )
                logits = cot_outputs['main'][:, -1, :]
                next_id = torch.argmax(logits, dim=-1, keepdim=True)

                generated_ids = torch.cat([generated_ids, next_id], dim=1)

                # </action> 태그 → 종료
                token_str = self.tokenizer.decode([next_id.item()])
                if '</action>' in token_str:
                    break

                # EOS 연속 3회 → 종료
                if next_id.item() == self.tokenizer.eos_token_id:
                    eos_count += 1
                    if eos_count >= 3:
                        break
                else:
                    eos_count = 0

        cot_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=False)
        action_tokens = self._parse_action_tokens(cot_text)

        return cot_text, action_tokens

    def _parse_action_tokens(self, cot_text):
        """CoT 출력에서 VQ-VAE action 토큰 8개 추출"""
        # <action>...<vqvae_X>...</action> 패턴
        action_match = re.search(r'<action>(.*?)</action>', cot_text, re.DOTALL)
        if not action_match:
            return None

        action_content = action_match.group(1)

        # <vqvae_N> 토큰 추출
        vqvae_matches = re.findall(r'<vqvae_(\d+)>', action_content)
        if len(vqvae_matches) < 8:
            print(f"  Warning: Expected 8 vqvae tokens, got {len(vqvae_matches)}")
            return None

        # VQ-VAE code → Qwen token ID
        vq_codes = [int(m) for m in vqvae_matches[:8]]
        token_ids = [code + self.VQ_VAE_TOKEN_START for code in vq_codes]

        return token_ids

    def decode_actions(self, token_ids):
        """VQ-VAE 토큰 ID → 연속 action [8, 7]"""
        token_tensor = torch.tensor([token_ids], dtype=torch.long).to(self.device)
        actions = self.vqvae_decoder.decode_tokens_to_actions(token_tensor)  # [1, 8, 7]
        return actions[0].cpu().numpy()  # [8, 7]

    def print_cot(self, cot_text):
        """CoT 출력을 구조화하여 터미널에 표시"""
        print("\n" + "=" * 60)
        print("CoT Reasoning Output")
        print("=" * 60)

        components = {
            'bboxes': (r'<bboxes>(.*?)</bboxes>', 'Bboxes'),
            'task': (r'<task>(.*?)</task>', 'Task'),
            'plan': (r'<plan>(.*?)</plan>', 'Plan'),
            'subtask': (r'<subtask>(.*?)</subtask>', 'Subtask'),
            'subtask_reason': (r'<subtask_reason>(.*?)</subtask_reason>', 'Subtask Reason'),
            'move': (r'<move>(.*?)</move>', 'Move'),
            'move_reason': (r'<move_reason>(.*?)</move_reason>', 'Move Reason'),
            'action': (r'<action>(.*?)</action>', 'Action'),
        }

        for key, (pattern, label) in components.items():
            match = re.search(pattern, cot_text, re.DOTALL)
            if match:
                content = match.group(1).strip()
                if key == 'action':
                    # VQ-VAE 토큰 → 간결하게 표시
                    codes = re.findall(r'<vqvae_(\d+)>', content)
                    print(f"  {label}: [{', '.join(codes)}]")
                else:
                    # 긴 내용은 줄여서
                    if len(content) > 120:
                        print(f"  {label}: {content[:120]}...")
                    else:
                        print(f"  {label}: {content}")

        print("=" * 60)


# ========================= ROS 2 CONTROLLER =============================
class CoTFrankaController(Node):
    """CoT 모델 기반 Franka 로봇 컨트롤러"""

    def __init__(self, cot_inference: CoTInference):
        super().__init__('cot_franka_controller')
        self.cot = cot_inference
        self.bridge = CvBridge()
        self.cb_group = ReentrantCallbackGroup()

        # 상태 변수
        self.current_pose = None
        self.target_pose_msg = None
        self.initial_pose_received = False
        self.gripper_closed = False
        self.running = True
        self.is_processing = False
        self.instruction = None  # 키보드에서 설정

        # 이미지 버퍼
        self.latest_front_img = None
        self.latest_gripper_img = None
        self.visual_debug_img = None

        # ROS 구독
        self.sub_front = self.create_subscription(
            RosImage, FRONT_CAM_TOPIC, self.front_img_callback, 1,
            callback_group=self.cb_group)
        self.sub_gripper = self.create_subscription(
            RosImage, GRIPPER_CAM_TOPIC, self.gripper_img_callback, 1,
            callback_group=self.cb_group)
        self.pose_sub = self.create_subscription(
            PoseStamped, CURRENT_POSE_TOPIC, self.pose_callback, 10,
            callback_group=self.cb_group)

        # ROS 발행
        self.pub = self.create_publisher(PoseStamped, ROBOT_CMD_TOPIC, 1)

        # 그리퍼 액션 클라이언트
        self.move_cli = ActionClient(
            self, Move, "/fr3_gripper/move", callback_group=self.cb_group)
        self.grasp_cli = ActionClient(
            self, Grasp, "/fr3_gripper/grasp", callback_group=self.cb_group)

        # 스레드 시작
        threading.Thread(target=self.publish_loop, daemon=True).start()

        self.get_logger().info("CoT Franka Controller initialized")
        self.get_logger().info(f"  Front camera: {FRONT_CAM_TOPIC}")
        self.get_logger().info(f"  Gripper camera: {GRIPPER_CAM_TOPIC}")
        self.get_logger().info(f"  Robot command: {ROBOT_CMD_TOPIC}")

    # ─── ROS Callbacks ───

    def pose_callback(self, msg: PoseStamped):
        self.current_pose = msg
        if not self.initial_pose_received:
            self.target_pose_msg = copy.deepcopy(msg)
            self.initial_pose_received = True
            self.get_logger().info("Robot pose received. Ready.")

    def front_img_callback(self, msg):
        self.latest_front_img = msg

    def gripper_img_callback(self, msg):
        self.latest_gripper_img = msg

    # ─── 100Hz Pose Publisher ───

    def publish_loop(self):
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

    # ─── EE Pose Update ───

    def update_target_pose(self, delta_pos, delta_euler):
        """현재 타겟에 delta 적용"""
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

    # ─── 이미지 처리 ───

    def get_images(self):
        """Front + Gripper 이미지를 가져와서 텐서로 변환"""
        front_msg = self.latest_front_img
        grip_msg = self.latest_gripper_img

        if front_msg is None or grip_msg is None:
            return None, None

        # ROS Image → OpenCV → PIL
        cv_front = self.bridge.imgmsg_to_cv2(front_msg, "bgr8")
        cv_grip = self.bridge.imgmsg_to_cv2(grip_msg, "bgr8")

        rgb_front = cv2.cvtColor(cv_front, cv2.COLOR_BGR2RGB)
        rgb_grip = cv2.cvtColor(cv_grip, cv2.COLOR_BGR2RGB)

        pil_front = Image.fromarray(rgb_front)
        pil_grip = Image.fromarray(rgb_grip)

        # 디버그 뷰 (concat)
        debug_concat = np.hstack([cv_front, cv_grip])
        debug_concat = cv2.resize(debug_concat, (640, 240))

        # Transform → [2, 3, 224, 224]
        t_front = IMAGE_TRANSFORM(pil_front)  # [3, 224, 224]
        t_grip = IMAGE_TRANSFORM(pil_grip)    # [3, 224, 224]
        pixel_values = torch.stack([t_front, t_grip])  # [2, 3, 224, 224]

        return pixel_values, debug_concat

    # ─── 그리퍼 제어 ───

    def control_gripper(self, raw_vals):
        """
        8 스텝의 gripper 값으로 그리퍼 제어

        Args:
            raw_vals: [8] gripper 값 (dim 6 of action chunk)
        """
        # 현재 열려있으면 → 닫기 신호 (> 5.0) 확인
        if not self.gripper_closed:
            indices = np.where(raw_vals > 5.0)[0]
            if len(indices) > 0:
                delay = indices[0] * 0.5
                if delay > 0:
                    time.sleep(delay)
                self.get_logger().info("Gripper: CLOSING")
                self.grasp_cli.send_goal_async(
                    Grasp.Goal(width=0.01, force=40.0, speed=0.1))
                self.gripper_closed = True
                time.sleep(1.0)

        # 현재 닫혀있으면 → 열기 신호 (< -0.5) 확인
        else:
            indices = np.where(raw_vals < -0.5)[0]
            if len(indices) > 0:
                delay = indices[0] * 0.5
                if delay > 0:
                    time.sleep(delay)
                self.get_logger().info("Gripper: OPENING")
                self.move_cli.send_goal_async(
                    Move.Goal(width=0.08, speed=0.1))
                self.gripper_closed = False
                time.sleep(1.0)

    # ─── 메인 추론 + 실행 ───

    def run_inference_and_execute(self):
        """한 사이클: CoT 추론 → action 디코딩 → 로봇 이동"""
        if self.instruction is None:
            return False

        if not self.initial_pose_received:
            print("Waiting for robot pose...")
            return False

        # 1. 이미지 가져오기
        pixel_values, debug_img = self.get_images()
        if debug_img is not None:
            cv2.putText(debug_img, f"Inst: {self.instruction[:40]}",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            self.visual_debug_img = debug_img

        # 2. CoT 추론
        print(f"\nRunning CoT inference for: \"{self.instruction}\"")
        t_start = time.time()
        cot_text, action_tokens = self.cot.generate_cot(
            self.instruction, pixel_values)
        t_elapsed = time.time() - t_start
        print(f"  Inference time: {t_elapsed:.2f}s")

        # 3. CoT 출력 표시
        self.cot.print_cot(cot_text)

        # 4. Action 파싱 실패 체크
        if action_tokens is None:
            print("  Action parsing FAILED - no valid tokens found")
            return False

        # 5. VQ-VAE 디코딩
        actions = self.cot.decode_actions(action_tokens)  # [8, 7]
        print(f"  Decoded actions shape: {actions.shape}")
        print(f"  First step: dx={actions[0,0]:.5f} dy={actions[0,1]:.5f} dz={actions[0,2]:.5f}")

        # 6. 그리퍼 제어
        gripper_vals = actions[:, 6]
        self.control_gripper(gripper_vals)

        # 7. EE 이동 (첫 번째 step 적용)
        current_action = actions[0]
        delta_xyz = current_action[:3]
        delta_rpy = current_action[3:6]

        dist = np.linalg.norm(delta_xyz)
        rot_mag = np.linalg.norm(delta_rpy)
        steps_needed = int(max(dist / MAX_STEP_LINEAR, rot_mag / MAX_STEP_ANGULAR, 1))

        chunk_pos = delta_xyz / steps_needed
        chunk_euler = delta_rpy / steps_needed

        period = 1.0 / CONTROL_HZ
        for _ in range(steps_needed):
            loop_start = time.time()
            self.update_target_pose(chunk_pos, chunk_euler)
            elapsed = time.time() - loop_start
            if elapsed < period:
                time.sleep(period - elapsed)

        # 8. Settle
        time.sleep(MOVE_SETTLE_TIME)

        print(f"  Movement complete ({steps_needed} interpolation steps)")
        return True


# ========================= MAIN =============================
def ros_spin_thread(executor):
    try:
        executor.spin()
    except Exception as e:
        print(f"ROS spin error: {e}")


def main():
    print("=" * 60)
    print("CoT Franka Deployment")
    print("=" * 60)

    # 모델 로드
    cot_inference = CoTInference(
        checkpoint_path=CHECKPOINT_PATH,
        vqvae_path=VQVAE_CKPT,
        normalizer_path=NORMALIZER_PATH,
        device=DEVICE
    )

    # ROS 2 초기화
    rclpy.init()
    node = CoTFrankaController(cot_inference)

    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=ros_spin_thread, args=(executor,), daemon=True).start()

    print("\n" + "=" * 60)
    print("Ready! Enter instructions below.")
    print("  - Type instruction and press Enter to run")
    print("  - Empty input = repeat last instruction")
    print("  - 'q' = quit")
    print("  - 'r' = run continuously (repeat until 'q')")
    print("=" * 60)

    last_instruction = "pick up the object"
    continuous_mode = False

    try:
        while rclpy.ok() and node.running:
            # 디버그 뷰 표시
            if node.visual_debug_img is not None:
                cv2.imshow("CoT Franka - Camera View", node.visual_debug_img)

            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

            if continuous_mode:
                # 연속 모드: 자동으로 inference 반복
                node.instruction = last_instruction
                success = node.run_inference_and_execute()
                if not success:
                    time.sleep(0.5)

                # 키보드 체크 (non-blocking)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    continuous_mode = False
                    print("\nContinuous mode stopped.")
            else:
                # 대화형 모드: 키보드 입력 대기
                try:
                    user_input = input("\nInstruction> ").strip()
                except EOFError:
                    break

                if user_input.lower() == 'q':
                    break
                elif user_input.lower() == 'r':
                    continuous_mode = True
                    node.instruction = last_instruction
                    print(f"Continuous mode started with: \"{last_instruction}\"")
                    continue
                elif user_input == '':
                    user_input = last_instruction
                    print(f"  (using: \"{user_input}\")")
                else:
                    last_instruction = user_input

                node.instruction = user_input
                node.run_inference_and_execute()

    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        node.running = False
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    main()
