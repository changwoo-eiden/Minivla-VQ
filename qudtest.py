import pickle
import time
import threading
import numpy as np
import copy
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R

# ROS Messages
from geometry_msgs.msg import PoseStamped
from franka_msgs.action import Move, Grasp

# ========================= SETTINGS =============================
PKL_PATH = '/root/minivla_tg/prismatic/vla/datasets/VLA_EEF/episode_000009.pkl'
EEF_POSE_TOPIC = '/ee_pose_cmd'
CURRENT_POSE_TOPIC = '/franka_robot_state_broadcaster/current_pose'

# ★ 제어 파라미터
CONTROL_HZ = 100.0        # 제어 주기 (100Hz)
MAX_STEP_LINEAR = 0.001   # 한 번에 이동할 최대 거리 (1mm)
MAX_STEP_ANGULAR = 0.005  # 한 번에 회전할 최대 각도
# ================================================================

class ReplayExactNode(Node):
    def __init__(self):
        super().__init__('vla_replay_exact_thread')

        # Publisher & Subscriber
        self.pose_pub = self.create_publisher(PoseStamped, EEF_POSE_TOPIC, 10)
        self.pose_sub = self.create_subscription(
            PoseStamped, CURRENT_POSE_TOPIC, self.current_pose_callback, 10
        )

        # Gripper Actions
        self.move_cli = ActionClient(self, Move, "/fr3_gripper/move")
        self.grasp_cli = ActionClient(self, Grasp, "/fr3_gripper/grasp")
        
        # 상태 변수
        self.real_current_pose = None      # 로봇의 실제 위치 (센서값)
        self.target_pose_msg = None        # 로봇에게 명령할 목표 위치 (명령값)
        self.initial_pose_received = False
        self.running = True
        self.last_gripper_state = None

        # 서버 연결 확인
        if self.move_cli.wait_for_server(timeout_sec=1.0):
            self.get_logger().info("✅ Gripper Action Server Connected.")

    def current_pose_callback(self, msg: PoseStamped):
        """
        로봇의 현재 상태를 계속 업데이트 (구독)
        """
        self.real_current_pose = msg
        
        # 처음에 한 번, 현재 위치를 '목표 위치'로 설정해서 고정시킴
        if not self.initial_pose_received:
            self.target_pose_msg = copy.deepcopy(msg)
            self.initial_pose_received = True
            self.get_logger().info(f"✅ Robot Pose Received! Locking Position: {msg.pose.position.x:.3f}")

    def publish_loop(self):
        """
        [핵심] 키보드 코드와 동일하게 별도 스레드에서 무한 반복
        100Hz로 계속 target_pose_msg를 쏴줘서 로봇이 처지지 않게 함.
        """
        period = 1.0 / CONTROL_HZ
        self.get_logger().info("🚀 Publish Loop Started (Holding Position)")

        while rclpy.ok() and self.running:
            loop_start = time.time()

            if self.initial_pose_received and self.target_pose_msg is not None:
                # 타임스탬프 갱신 (중요)
                self.target_pose_msg.header.stamp = self.get_clock().now().to_msg()
                self.target_pose_msg.header.frame_id = "fr3_link0"
                
                # 명령 전송
                self.pose_pub.publish(self.target_pose_msg)
            
            # 주기 맞추기
            elapsed = time.time() - loop_start
            if elapsed < period:
                time.sleep(period - elapsed)

    def control_gripper(self, action_val):
        target_state = 0 if action_val > 0.5 else 1
        if self.last_gripper_state == target_state: return

        if target_state == 0:
            print("   >>> [Gripper] Action: OPEN")
            goal = Move.Goal(); goal.width = 0.08; goal.speed = 0.1
            self.move_cli.send_goal_async(goal)
        else:
            print("   >>> [Gripper] Action: CLOSE")
            goal = Grasp.Goal(); goal.force = 10.0; goal.speed = 0.1
            self.grasp_cli.send_goal_async(goal)
            
        self.last_gripper_state = target_state

    def update_target(self, delta_pos, delta_euler):
        """
        Main Loop에서 호출: 현재 유지 중인 target_pose_msg에 델타를 더함
        """
        if self.target_pose_msg is None: return

        # 1. 현재 Target의 위치/회전 정보를 가져옴 (Real Pose 아님! 명령 중인 Pose임)
        p = self.target_pose_msg.pose.position
        q = self.target_pose_msg.pose.orientation
        
        curr_pos = np.array([p.x, p.y, p.z])
        curr_rot = R.from_quat([q.x, q.y, q.z, q.w])

        # 2. 델타 더하기
        new_pos = curr_pos + delta_pos
        
        delta_rot = R.from_euler('xyz', delta_euler)
        new_rot = delta_rot * curr_rot

        # 3. target_pose_msg 갱신 -> Publish Loop가 이걸 가져다가 쏨
        self.target_pose_msg.pose.position.x = new_pos[0]
        self.target_pose_msg.pose.position.y = new_pos[1]
        self.target_pose_msg.pose.position.z = new_pos[2]

        new_quat = new_rot.as_quat()
        self.target_pose_msg.pose.orientation.x = new_quat[0]
        self.target_pose_msg.pose.orientation.y = new_quat[1]
        self.target_pose_msg.pose.orientation.z = new_quat[2]
        self.target_pose_msg.pose.orientation.w = new_quat[3]


def main(args=None):
    rclpy.init(args=args)
    node = ReplayExactNode()

    # 1. 스레드 시작 (Publish Loop - 로봇 고정용)
    pub_thread = threading.Thread(target=node.publish_loop, daemon=True)
    pub_thread.start()

    # 2. ROS Spin 스레드 (Subscriber용)
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    # 데이터 로드
    try:
        with open(PKL_PATH, 'rb') as f:
            episode_data = pickle.load(f)
        print(f"\n✅ Data Loaded: {len(episode_data)} steps")
    except Exception as e:
        print(f"❌ Load Failed: {e}"); return

    print("⏳ Waiting for initial robot pose...")
    while not node.initial_pose_received:
        time.sleep(0.1)
    
    print(f"✅ Ready! Holding Position at X={node.target_pose_msg.pose.position.x:.3f}")
    
    # 여기서 로봇은 이미 100Hz로 제어되고 있어서 처지지 않음!
    if input("\n🚀 Enter 'go' to start Replay: ") != 'go': 
        node.running = False
        return

    # 3. 메인 Replay 로직 (Step 계산만 담당)
    period = 1.0 / CONTROL_HZ
    
    try:
        for i, step in enumerate(episode_data):
            # (1) 데이터 파싱
            action = step['action']
            total_delta_pos = action[:3]     
            total_delta_euler = action[3:6]
            gripper_val = action[6]

            # (2) 쪼개기 횟수 계산 (1mm 기준)
            dist = np.linalg.norm(total_delta_pos)
            rot_mag = np.linalg.norm(total_delta_euler)
            steps_needed = int(max(dist / MAX_STEP_LINEAR, rot_mag / MAX_STEP_ANGULAR, 1))

            # (3) 1회당 이동량 (Chunk)
            chunk_pos = total_delta_pos / steps_needed
            chunk_euler = total_delta_euler / steps_needed

            print(f"Step {i:03d} | Moving {dist*1000:.1f}mm over {steps_needed} ticks")

            # 그리퍼
            node.control_gripper(gripper_val)

            # (4) 아주 잘게 쪼개서 Target 업데이트
            for k in range(steps_needed):
                loop_start = time.time()

                # ★ Target 값만 살짝 바꿔주면, Publish Thread가 알아서 쏨
                node.update_target(chunk_pos, chunk_euler)

                # 100Hz 속도 조절
                elapsed = time.time() - loop_start
                if elapsed < period:
                    time.sleep(period - elapsed)

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        node.running = False
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()