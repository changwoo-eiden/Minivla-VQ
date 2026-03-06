import pickle
import numpy as np

# 경로 설정
data_path = "prismatic/vla/datasets/VLA_EEF/episode_000009.pkl"

print(f"Loading {data_path}...")
try:
    with open(data_path, 'rb') as f:
        data = pickle.load(f)

    print(f"Data type: {type(data)}")
    
    if isinstance(data, list):
        print(f"List length: {len(data)}")
        if len(data) > 0:
            print(f"First element type: {type(data[0])}")
            if isinstance(data[0], dict):
                print(f"First element keys: {data[0].keys()}")
                if 'action' in data[0]:
                    act = np.array(data[0]['action'])
                    print(f"First element 'action' shape: {act.shape}")
                    print(f"First element 'action' values: {act}")
    
except Exception as e:
    print(f"Error: {e}")