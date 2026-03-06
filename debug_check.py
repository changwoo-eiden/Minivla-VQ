import pickle
import cv2
import numpy as np
import glob
import os
import time

# ========================= SETTINGS =============================
# 데이터가 저장된 경로 (수집 코드와 동일하게 설정)
PKL_SAVE_DIR = "/root/minivla_tg/dataset/data_eef"

def main():
    # 1. 가장 최근에 생성된 pkl 파일 찾기
    list_of_files = glob.glob(os.path.join(PKL_SAVE_DIR, "*.pkl"))
    if not list_of_files:
        print(f"[ERROR] '{PKL_SAVE_DIR}' 경로에 .pkl 파일이 없습니다.")
        return

    latest_file = max(list_of_files, key=os.path.getctime)
    print(f"\n[INFO] Loading file: {latest_file}")

    # 2. 파일 로드
    with open(latest_file, 'rb') as f:
        data = pickle.load(f)

    # 3. 기본 메타데이터 확인
    total_steps = len(data)
    if total_steps == 0:
        print("[ERROR] 데이터가 비어 있습니다.")
        return

    first_step = data[0]
    instruction = first_step.get("instruction", "N/A")
    
    print("="*60)
    print(f" Dataset Summary")
    print(f" - Total Steps: {total_steps}")
    print(f" - Instruction: '{instruction}'")
    print(f" - Keys per step: {list(first_step.keys())}")
    print("="*60)

    # 4. 데이터 순회하며 검사 및 재생
    print("\n[INFO] Press any key to advance to next frame. Press 'q' to quit.\n")

    cv2.namedWindow("Debug Player", cv2.WINDOW_AUTOSIZE)

    for i, step in enumerate(data):
        # 데이터 추출
        img = step['image']
        action = step['action']     # [dx, dy, dz, dr, dp, dy, gripper]
        abs_state = step['absolute_state']
        text = step['instruction']

        # 이미지 정보 확인
        h, w, c = img.shape
        dtype = img.dtype

        # 텍스트 출력 (터미널)
        print(f"--- Step {i}/{total_steps} ---")
        print(f" [Image] Shape: {img.shape}, Type: {dtype}")
        
        # Action (Delta) 값 출력 -> 너무 크거나 0만 나오는지 확인
        # 포맷: dx, dy, dz (mm 단위 등으로 보임), rpy (rad), grip
        print(f" [Action-Delta] Pos: {action[:3]}, RPY: {action[3:6]}, Grip: {action[6]}")
        
        # Absolute State 값 출력 -> 실제 로봇 위치와 비슷한지 확인
        print(f" [State-Abs]    Pos: {abs_state[:3]}, RPY: {abs_state[3:6]}, Grip: {abs_state[6]}")

        # 시각화 (이미지에 텍스트 오버레이)
        display_img = img.copy()
        cv2.putText(display_img, f"Step: {i}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(display_img, f"Cmd: {text}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Action 값도 화면에 표시 (Pos Delta만)
        dx, dy, dz = action[:3]
        info_txt = f"dPos: [{dx:.4f}, {dy:.4f}, {dz:.4f}]"
        cv2.putText(display_img, info_txt, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.imshow("Debug Player", display_img)

        # 키 입력 대기 (빠르게 보려면 waitKey(30) 등으로 변경)
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            print("[INFO] Quitting.")
            break

    cv2.destroyAllWindows()
    print("[INFO] Done.")

if __name__ == "__main__":
    main()