import pickle
import numpy as np
import matplotlib.pyplot as plt
import os

# ================= 설정 =================
PKL_PATH = "/root/data/dataset/oneleg/VLA_C2/episode_000002.pkl" 
# =======================================

def inspect_details(file_path):
    if not os.path.exists(file_path):
        print(f"파일 없음: {file_path}")
        return

    print(f"Loading: {file_path} ...")
    with open(file_path, 'rb') as f:
        dataset = pickle.load(f)

    total_steps = len(dataset)
    print(f"✅ 총 Step 수: {total_steps}")

    # ================= 1. 텍스트 (Instruction) 확인 =================
    print("\n" + "="*40)
    print("[1] 텍스트 (Instruction) 확인")
    print("="*40)
    
    # 첫번째, 중간, 마지막 스텝의 텍스트 확인
    indices = [0, total_steps // 2, total_steps - 1]
    for idx in indices:
        instr = dataset[idx].get('instruction', 'KEY_NOT_FOUND')
        print(f"Step {idx:03d} Instruction: \"{instr}\"")

    # ================= 2. Action 값 정밀 확인 =================
    # Action 구조: [dx, dy, dz, d_roll, d_pitch, d_yaw, gripper]
    actions = np.array([step['action'] for step in dataset])
    
    print("\n" + "="*40)
    print("[2] Delta XYZ & RPY 값 정밀 확인 (소수점 6자리)")
    print("="*40)

    # 움직임이 있었을 것으로 추정되는 구간(예: 10% ~ 90% 사이)의 평균값
    mid_actions = actions[int(total_steps*0.1) : int(total_steps*0.9)]
    
    # 절댓값 평균이 0이면 아예 안 움직인 것
    mean_abs_xyz = np.mean(np.abs(mid_actions[:, :3]))
    mean_abs_rpy = np.mean(np.abs(mid_actions[:, 3:6]))

    print(f"👉 Delta XYZ 평균 변화량: {mean_abs_xyz:.8f}")
    print(f"👉 Delta RPY 평균 변화량: {mean_abs_rpy:.8f}")

    if mean_abs_xyz < 1e-6 and mean_abs_rpy < 1e-6:
        print("⚠️ 주의: 로봇이 거의 움직이지 않았거나, Delta 계산이 0입니다.")
    else:
        print("✅ 정상: 미세한 움직임 데이터가 감지되었습니다.")

    # 샘플 데이터 출력 (움직임이 큰 상위 5개 프레임 찾기)
    # Delta XYZ 크기가 가장 컸던 순간 5개 출력
    magnitudes = np.linalg.norm(actions[:, :3], axis=1)
    top_indices = np.argsort(magnitudes)[-5:]
    
    print("\n[움직임이 가장 컸던 순간 TOP 3 데이터]")
    for idx in top_indices[-3:]:
        act = actions[idx]
        print(f"Step {idx:03d} | dXYZ: [{act[0]:.5f}, {act[1]:.5f}, {act[2]:.5f}] | dRPY: [{act[3]:.5f}, {act[4]:.5f}, {act[5]:.5f}]")

    # ================= 3. 그래프 시각화 =================
    print("\n[3] 데이터 분포 그래프 그리는 중...")
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    
    # XYZ Plot
    axes[0].plot(actions[:, 0], label='Delta X', alpha=0.7)
    axes[0].plot(actions[:, 1], label='Delta Y', alpha=0.7)
    axes[0].plot(actions[:, 2], label='Delta Z', alpha=0.7)
    axes[0].set_title("Delta Position (XYZ)")
    axes[0].set_ylabel("Meters")
    axes[0].legend()
    axes[0].grid(True, which='both', linestyle='--', linewidth=0.5)

    # RPY Plot
    axes[1].plot(actions[:, 3], label='Delta Roll', alpha=0.7)
    axes[1].plot(actions[:, 4], label='Delta Pitch', alpha=0.7)
    axes[1].plot(actions[:, 5], label='Delta Yaw', alpha=0.7)
    axes[1].set_title("Delta Orientation (RPY - Euler)")
    axes[1].set_ylabel("Radians")
    axes[1].legend()
    axes[1].grid(True, which='both', linestyle='--', linewidth=0.5)

    # Gripper Plot
    axes[2].plot(actions[:, 6], label='Gripper State', color='red')
    axes[2].set_title("Gripper State (0: Open, 1: Close)")
    axes[2].set_xlabel("Time Step")
    axes[2].set_yticks([0, 1])
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    inspect_details(PKL_PATH)