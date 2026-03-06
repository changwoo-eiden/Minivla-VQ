#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
test_franka_movement.py

[기능]
- 키보드로 Franka 로봇의 EEF(End-Effector)를 X, Y, Z 축으로 제어
- 명령한 거리(Target Delta)와 실제 이동한 거리(Actual Delta)를 비교하여 출력
- ROS 2 통신 구조는 deploy 코드와 동일

[키 매핑]
- w / s : X축  (+ / -)
- a / d : Y축  (+ / -)
- q / e : Z축  (+ / -)
- o / p : 그리퍼 (Open / Close)
- x     : 종료
"""

import os
import sys
import time
import termios
import tty
import select
import numpy as np
import threading
import copy
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import PoseStamped
from franka_msgs.action import Move, Grasp
from scipy.spatial.transform import Rotation as R

# ============================================================
# [설정] 파라미터
# ============================================================
ROBOT_CMD_TOPIC    = "/ee_pose_cmd" 
CURRENT_POSE_TOPIC = "/franka_robot_state_broadcaster/current_pose"

MOVE_STEP        = 0.01   # 한 번 누를 때 이동할 거리 (1cm)
MOVE_TOLERANCE   = 0.002  # 도달 허용 오차 (2mm) - 테스트이므로 정밀하게
MOVE_TIMEOUT     = 0.5    # 이동 제한 시간

# ============================================================
# [클래스] Franka Manual Controller
# ============================================================
class FrankaManualController(Node):
    def __init__(self):
        super().__init__('franka_manual_tester')
        self.get_logger().info("🎮 Initializing Franka Manual Tester...")
        
        # ROS 2 Setup
        self.pose_sub = self.create_subscription(PoseStamped, CURRENT_POSE_TOPIC, self.pose_callback, 10)
        self.pub = self.create_publisher(PoseStamped, ROBOT_CMD_TOPIC, 1)
        self.move_cli = ActionClient(self, Move, "/fr3_gripper/move")
        self.grasp_cli = ActionClient(self, Grasp, "/fr3_gripper/grasp")
        
        self.current_pose = None
        self.gripper_closed = False
        
        # 초기 데이터 수신 대기
        self.get_logger().info("⏳ Waiting for robot pose data...")
        while rclpy.ok() and self.current_pose is None:
            rclpy.spin_once(self, timeout_sec=0.1)
        self.get_logger().info(f"✅ Robot Connected! Current Pose: {self.get_pos_str(self.current_pose)}")

    def pose_callback(self, msg: PoseStamped):
        self.current_pose = msg

    def get_pos_str(self, pose):
        if pose is None: return "None"
        p = pose.pose.position
        return f"[X:{p.x:.4f}, Y:{p.y:.4f}, Z:{p.z:.4f}]"

    def move_robot(self, axis, direction):
        """
        축(axis)과 방향(direction)을 받아 로봇 이동 및 결과 분석
        axis: 0(X), 1(Y), 2(Z)
        direction: 1(+), -1(-)
        """
        if self.current_pose is None: return

        # 1. 시작 위치 기록
        start_pose = copy.deepcopy(self.current_pose)
        start_pos_np = np.array([start_pose.pose.position.x, start_pose.pose.position.y, start_pose.pose.position.z])
        
        # 2. 목표 위치 계산
        delta = np.zeros(3)
        delta[axis] = direction * MOVE_STEP # 예: X축 +0.01m
        
        target_pose = copy.deepcopy(start_pose)
        target_pose.pose.position.x += delta[0]
        target_pose.pose.position.y += delta[1]
        target_pose.pose.position.z += delta[2]
        target_pose.header.stamp = self.get_clock().now().to_msg()
        
        target_pos_np = np.array([target_pose.pose.position.x, target_pose.pose.position.y, target_pose.pose.position.z])
        
        print(f"\n🚀 Command: {['X','Y','Z'][axis]} axis {delta[axis]:+.4f}m")
        print(f"   Start : {start_pos_np}")
        print(f"   Target: {target_pos_np}")

        # 3. 이동 명령 및 대기 (Blocking)
        start_time = time.time()
        success = False
        
        while rclpy.ok():
            # 지속적으로 명령 발행
            target_pose.header.stamp = self.get_clock().now().to_msg()
            self.pub.publish(target_pose)
            
            # 현재 위치 확인
            curr_pos_np = np.array([self.current_pose.pose.position.x, self.current_pose.pose.position.y, self.current_pose.pose.position.z])
            dist = np.linalg.norm(target_pos_np - curr_pos_np)
            
            if dist < MOVE_TOLERANCE:
                success = True
                break
            
            if time.time() - start_time > MOVE_TIMEOUT:
                print(f"⚠️ Timeout! (Remained Dist: {dist:.4f}m)")
                break
            
            time.sleep(0.01)

        # 4. 결과 분석
        end_pose_np = np.array([self.current_pose.pose.position.x, self.current_pose.pose.position.y, self.current_pose.pose.position.z])
        actual_move = end_pose_np - start_pos_np
        error = actual_move - delta

        print(f"🏁 Result:")
        print(f"   Actual Move: {actual_move} (Diff from 0 start)")
        print(f"   Cmd vs Act : Cmd={delta[axis]:.4f} / Act={actual_move[axis]:.4f}")
        print(f"   Error      : {abs(error[axis]):.5f} m")
        if success:
            print("   ✅ Status: SUCCESS")
        else:
            print("   ❌ Status: TIMEOUT (Check Friction or PID)")

    def control_gripper(self, action):
        if action == 'close' and not self.gripper_closed:
            print("✊ Grasping...")
            goal = Grasp.Goal(); goal.width = 0.01; goal.force = 40.0; goal.speed = 0.1
            self.grasp_cli.send_goal_async(goal)
            self.gripper_closed = True
        elif action == 'open' and self.gripper_closed:
            print("🖐️ Opening...")
            goal = Move.Goal(); goal.width = 0.08; goal.speed = 0.1
            self.move_cli.send_goal_async(goal)
            self.gripper_closed = False

# ============================================================
# [유틸] 키보드 입력 처리 (Non-blocking)
# ============================================================
def get_key():
    settings = termios.tcgetattr(sys.stdin)
    try:
        tty.setraw(sys.stdin.fileno())
        rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
        if rlist:
            key = sys.stdin.read(1)
        else:
            key = ''
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    return key

# ============================================================
# [메인] 실행
# ============================================================
def main():
    rclpy.init()
    node = FrankaManualController()
    
    # ROS 통신용 쓰레드
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()

    print("\n" + "="*50)
    print("🎮 Franka Movement Accuracy Tester")
    print("="*50)
    print(" [W / S] : X axis  (+/- 1cm)")
    print(" [A / D] : Y axis  (+/- 1cm)")
    print(" [Q / E] : Z axis  (+/- 1cm)")
    print(" [O / P] : Gripper (Open/Close)")
    print(" [  X  ] : Exit")
    print("="*50)

    try:
        while rclpy.ok():
            key = get_key().lower()
            
            if key == 'w': node.move_robot(0, 1)   # X+
            elif key == 's': node.move_robot(0, -1)  # X-
            elif key == 'a': node.move_robot(1, 1)   # Y+
            elif key == 'd': node.move_robot(1, -1)  # Y-
            elif key == 'q': node.move_robot(2, 1)   # Z+
            elif key == 'e': node.move_robot(2, -1)  # Z-
            elif key == 'o': node.control_gripper('open')
            elif key == 'p': node.control_gripper('close')
            elif key == 'x': 
                print("Bye!")
                break
                
            time.sleep(0.05)

    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()