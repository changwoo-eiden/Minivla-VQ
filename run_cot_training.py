#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VLA CoT 실행 스크립트
전체 학습 파이프라인: 데이터 준비 → 학습 → 추론
"""

import os
import sys
import argparse
import subprocess
from datetime import datetime

def run_command(command, description):
    """명령어 실행 및 결과 확인"""
    print(f"\n{'='*60}")
    print(f"🚀 {description}")
    print(f"Command: {command}")
    print('='*60)
    
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    
    if result.returncode == 0:
        print("✅ Success!")
        if result.stdout:
            print("Output:")
            print(result.stdout[-1000:])  # 마지막 1000자만 출력
    else:
        print("❌ Failed!")
        if result.stderr:
            print("Error:")
            print(result.stderr)
        return False
    
    return True

def check_requirements():
    """필요 조건 확인"""
    print("Checking requirements...")
    
    # 디렉토리 확인
    required_dirs = [
        "/root/minivla_tg/VLA_C2/reasoning_data",
        "/root/minivla_tg/minivla-libero90-prismatic"
    ]
    
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            print(f"❌ Required directory not found: {dir_path}")
            return False
        print(f"✅ Found: {dir_path}")
    
    # VLA 체크포인트 확인
    vla_checkpoint = "/root/minivla_tg/minivla-libero90-prismatic/latestcheckpoints.pt"
    if not os.path.exists(vla_checkpoint):
        print(f"❌ VLA checkpoint not found: {vla_checkpoint}")
        return False
    print(f"✅ VLA checkpoint found: {vla_checkpoint}")
    
    # reasoning 데이터 확인
    reasoning_files = [f for f in os.listdir("/root/minivla_tg/VLA_C2/reasoning_data") 
                      if f.endswith('_step_reasoning.json')]
    if len(reasoning_files) == 0:
        print("❌ No reasoning data files found")
        return False
    print(f"✅ Found {len(reasoning_files)} reasoning data files")
    
    return True

def main():
    parser = argparse.ArgumentParser(description="VLA CoT Training Pipeline")
    parser.add_argument("--stage", choices=["prepare", "train", "all"], 
                       default="all", help="Pipeline stage to run")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID")
    
    args = parser.parse_args()
    
    print(f"🤖 VLA CoT Training Pipeline")
    print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Stage: {args.stage}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"GPU: {args.gpu}")
    
    # 환경 변수 설정
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    
    # 필요 조건 확인
    if not check_requirements():
        print("\n❌ Requirements not met. Please check the above errors.")
        return
    
    # 디렉토리 생성
    os.makedirs("/root/minivla_tg/checkpoints/vla_cot", exist_ok=True)
    os.makedirs("/root/minivla_tg/logs", exist_ok=True)
    
    success = True
    
    if args.stage in ["prepare", "all"]:
        # 1. 데이터 준비
        command = f"cd /root/minivla_tg && python prepare_cot_dataset.py"
        success &= run_command(command, "Dataset Preparation")
        
        if not success:
            print("❌ Dataset preparation failed. Stopping pipeline.")
            return
    
    if args.stage in ["train", "all"]:
        # 2. 모델 학습
        command = f"cd /root/minivla_tg && python train_cot.py"
        success &= run_command(command, "VLA CoT Training")
        
        if not success:
            print("❌ Training failed. Please check the error messages.")
            return
    
    if success:
        print(f"\n🎉 Pipeline completed successfully!")
        print(f"📁 Checkpoints: /root/minivla_tg/checkpoints/vla_cot/")
        print(f"📊 Wandb logs: Check your wandb dashboard")
        print(f"🏆 Best model: /root/minivla_tg/checkpoints/vla_cot/best_checkpoint.pt")
        
        # 체크포인트 정보 출력
        best_checkpoint = "/root/minivla_tg/checkpoints/vla_cot/best_checkpoint.pt"
        if os.path.exists(best_checkpoint):
            try:
                checkpoint = torch.load(best_checkpoint, map_location='cpu')
                print(f"\n📈 Training Summary:")
                print(f"  Final Epoch: {checkpoint['epoch']}")
                print(f"  Global Steps: {checkpoint['global_step']}")
                print(f"  Best Val Loss: {checkpoint['best_val_loss']:.4f}")
            except Exception as e:
                print(f"Could not load checkpoint info: {e}")
    else:
        print(f"\n❌ Pipeline failed. Please check the error messages above.")
        print(f"💡 Tips:")
        print(f"  - Check GPU memory: try smaller batch size")
        print(f"  - Verify VLA checkpoint path")
        print(f"  - Ensure reasoning data is properly formatted")

if __name__ == "__main__":
    import torch
    main()
