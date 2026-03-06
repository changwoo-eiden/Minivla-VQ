import os
import cv2
import pickle
import numpy as np
import time
from threading import Thread
import copy
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from datetime import datetime as dt

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from geometry_msgs.msg import PoseStamped
from rclpy.qos import QoSProfile, QoSReliabilityPolicy
from cv_bridge import CvBridge

# ========================= SETTINGS =============================
# 저장할 경로 설정 (변경하지 않음)
PKL_SAVE_DIR = "/root/minivla_tg/dataset/data_eef"

# ★ [수정됨] 여기에 원하는 지시어를 고정값으로 적어주세요 ★
FIXED_INSTRUCTION = "pick up the red can"

# 그리퍼 설정
OPEN_GRIPPER_POSE = 0.0387
GRIPPER_DELTA_THRESHOLD = 0.004

class CameraController(Node):
    def __init__(self):
        super().__init__('camera_controller_node')

        # 로봇 상태 변수
        self.ee_curr_pose = None
        self.ee_curr_ori = None
        self.current_gripper_width = OPEN_GRIPPER_POSE
        
        # 그리퍼 상태 로직용
        self.prev_gripper_width = OPEN_GRIPPER_POSE
        self.prev_gripper_binary = 0 # 0: Open, 1: Close (기본값)

        # QoS 설정
        best_effort_qos = QoSProfile(depth=10)
        best_effort_qos.reliability = QoSReliabilityPolicy.BEST_EFFORT

        # Subscribers
        self.eef_sub = self.create_subscription(
            PoseStamped, 
            '/franka_robot_state_broadcaster/current_pose', 
            self.eef_state_callback,
            qos_profile=best_effort_qos
        )
        self.gripper_sub = self.create_subscription(
            JointState, 
            '/fr3_gripper/joint_states', 
            self.gripper_state_callback, 
            10
        )
        
        # Camera Subscriber (Only Camera 1)
        self.bridge = CvBridge()
        self.subscriber_camera = self.create_subscription(
            Image, 
            '/camera1/color/image_raw', 
            self.image_callback, 
            10
        )
        
        # 데이터 버퍼 (녹화 중 임시 저장)
        self.recording = False
        self.current_instruction = ""
        
        # 절대 좌표를 임시로 모으는 리스트 (저장할 때 Delta로 변환)
        self.buffer_eef_pose = []      # [x, y, z]
        self.buffer_eef_quat = []      # [x, y, z, w]
        self.buffer_gripper_state = [] # [0 or 1]
        self.buffer_images = []        # image frames
        
        # 최신 프레임 임시 저장용
        self.latest_img = None

    def eef_state_callback(self, msg: PoseStamped):
        # Position
        self.ee_curr_pose = [
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z
        ]
        # Orientation (Quaternion)
        self.ee_curr_ori = [
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w
        ]

    def gripper_state_callback(self, msg):
        width = msg.position[0]
        self.current_gripper_width = width
        
        # 그리퍼 상태 이진화
        delta = width - self.prev_gripper_width
        if delta < -GRIPPER_DELTA_THRESHOLD:
            self.prev_gripper_binary = 1 # Closing
        elif delta > GRIPPER_DELTA_THRESHOLD:
            self.prev_gripper_binary = 0 # Opening
        
        self.prev_gripper_width = width

    def image_callback(self, msg):
        # Camera 1 (Left) 이미지만 처리
        try:
            self.latest_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().error(f"Image conversion failed: {e}")

    def process_data(self):
        """
        녹화 중일 때 주기적으로 호출되어 데이터를 버퍼에 쌓음
        """
        if not self.recording:
            return

        if self.latest_img is None or self.ee_curr_pose is None:
            return

        # 1. 이미지 저장 (Camera 1)
        self.buffer_images.append(self.latest_img.copy())

        # 2. 로봇 상태(절대값) 저장 -> 나중에 Delta 계산
        self.buffer_eef_pose.append(self.ee_curr_pose)
        self.buffer_eef_quat.append(self.ee_curr_ori)
        self.buffer_gripper_state.append(self.prev_gripper_binary)

    def reset_data(self):
        self.buffer_eef_pose = []
        self.buffer_eef_quat = []
        self.buffer_gripper_state = []
        self.buffer_images = []
        self.get_logger().info("Data buffer reset.")

    def save_data_pkl_vla(self):
        """
        절대 좌표들을 순회하며 Delta Action 계산 후 PKL 저장
        """
        if len(self.buffer_eef_pose) < 2:
            self.get_logger().warn("Data too short to calculate delta.")
            return

        save_dir = Path(PKL_SAVE_DIR)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 파일명 생성
        idx = 0
        while (save_dir / f"ep_{idx:05d}.pkl").exists():
            idx += 1
        save_path = save_dir / f"ep_{idx:05d}.pkl"

        dataset = []
        total_steps = len(self.buffer_eef_pose) - 1

        print(f"[Processing] Converting {total_steps} steps to Delta Actions...")

        for t in range(total_steps):
            # 1. State t (현재)
            curr_pos = np.array(self.buffer_eef_pose[t])
            curr_quat = self.buffer_eef_quat[t]
            
            # 2. State t+1 (다음 목표)
            next_pos = np.array(self.buffer_eef_pose[t+1])
            next_quat = self.buffer_eef_quat[t+1]
            
            # 3. Delta Position
            delta_pos = next_pos - curr_pos

            # 4. Delta Rotation (Euler XYZ)
            r_curr = R.from_quat(curr_quat)
            r_next = R.from_quat(next_quat)
            
            eul_curr = r_curr.as_euler('xyz')
            eul_next = r_next.as_euler('xyz')
            
            delta_rpy = eul_next - eul_curr
            # 각도 보정 (-PI ~ PI)
            delta_rpy = (delta_rpy + np.pi) % (2 * np.pi) - np.pi

            # 5. Gripper Action (Next State)
            gripper_action = float(self.buffer_gripper_state[t+1])

            # 6. 7D Action Vector
            action_7d = np.concatenate([delta_pos, delta_rpy, [gripper_action]])

            # 7. 데이터 샘플 생성
            data_sample = {
                "instruction": self.current_instruction,  # 고정된 지시어 저장
                "image": self.buffer_images[t],
                "action": action_7d,
                "absolute_state": np.concatenate([curr_pos, eul_curr, [self.buffer_gripper_state[t]]])
            }
            dataset.append(data_sample)

        # PKL 저장
        with open(save_path, "wb") as f:
            pickle.dump(dataset, f)

        self.get_logger().info(f"[Saved] {save_path} | Length: {len(dataset)} | Task: {self.current_instruction}")


    def capture_frames(self):
        hz = 30
        delay = 1.0 / hz

        cv2.namedWindow("Camera 1 View")

        while rclpy.ok():
            start_time = time.time()
            
            if self.latest_img is not None:
                display_img = self.latest_img.copy()
                
                if self.recording:
                    # 화면에 현재 고정된 지시어도 같이 표시
                    cv2.circle(display_img, (30, 30), 10, (0, 0, 255), -1)
                    cv2.putText(display_img, "REC", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    cv2.putText(display_img, f"Task: {FIXED_INSTRUCTION}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                cv2.imshow("Camera 1 View", display_img)

            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('s'): 
                if not self.recording:
                    # [Start Recording]
                    self.current_instruction = FIXED_INSTRUCTION
                    
                    print("\n" + "="*40)
                    print(f" [RECORD START] Fixed Instruction: '{self.current_instruction}'")
                    print(" Recording... Press 's' to stop.")
                    print("="*40 + "\n")
                    
                    self.reset_data()
                    self.recording = True
                else:
                    # [Stop Recording]
                    self.recording = False
                    print("\n[RECORD STOPPED]")
                    print("Save this episode? (y/n)")
                    
                    while True:
                        k = cv2.waitKey(0) & 0xFF
                        if k == ord('y'):
                            print("Saving data to PKL...")
                            self.save_data_pkl_vla()
                            break
                        elif k == ord('n'):
                            print("Data discarded.")
                            break
            
            elif key == ord('q'):
                break

            self.process_data()

            elapsed = time.time() - start_time
            if elapsed < delay:
                time.sleep(delay - elapsed)
            
        cv2.destroyAllWindows()

def main(args=None):
    rclpy.init(args=args)
    controller = CameraController()
    
    thread = Thread(target=controller.capture_frames)
    thread.start()
    
    try:
        rclpy.spin(controller)
    except KeyboardInterrupt:
        print("Shutting down...")
    finally:
        controller.recording = False
        thread.join()
        controller.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()