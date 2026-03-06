import pickle
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class ActionChunkDataset(Dataset):
    """
    PKL 하나가 episode(list of steps)이고,
    step["action"] shape (8,), float32.

    episode actions: (T, action_dim)
    -> chunk_len = horizon+1 만큼 sliding window로 (chunk_len, action_dim) 생성
    """
    def __init__(
        self,
        pkl_dir: str,
        action_dim: int = 8,
        chunk_len: int = 8,
        stride: int = 1,
        max_files: int | None = None,
    ):
        self.pkl_dir = Path(pkl_dir)
        self.action_dim = int(action_dim)
        self.chunk_len = int(chunk_len)
        self.stride = int(stride)

        assert self.pkl_dir.exists(), f"pkl_dir not found: {self.pkl_dir}"

        self.files = sorted(self.pkl_dir.glob("*.pkl"))
        if max_files is not None:
            self.files = self.files[: int(max_files)]

        if len(self.files) == 0:
            raise FileNotFoundError(f"No .pkl files under: {self.pkl_dir}")

        # index mapping: global_idx -> (file_idx, start_t)
        self.index = []
        self._lengths = []

        for fi, fp in enumerate(self.files):
            with open(fp, "rb") as f:
                episode = pickle.load(f)

            if not isinstance(episode, list) or len(episode) == 0:
                continue

            # actions length T
            T = len(episode)
            self._lengths.append(T)

            # 가능한 chunk 시작점
            # start ... start+chunk_len-1 < T
            last_start = T - self.chunk_len
            if last_start < 0:
                continue

            for s in range(0, last_start + 1, self.stride):
                self.index.append((fi, s))

        if len(self.index) == 0:
            raise RuntimeError(
                f"Found {len(self.files)} files but no valid chunks. "
                f"Maybe episodes are shorter than chunk_len={self.chunk_len}?"
            )

    def __len__(self):
        return len(self.index)

    def _load_episode(self, file_idx: int):
        fp = self.files[file_idx]
        with open(fp, "rb") as f:
            episode = pickle.load(f)
        return episode

    def __getitem__(self, idx: int):
        file_idx, start_t = self.index[idx]
        episode = self._load_episode(file_idx)

        # collect chunk actions
        chunk = []
        for t in range(start_t, start_t + self.chunk_len):
            step = episode[t]
            a = step["action"] if "action" in step else step["actions"]
            a = np.asarray(a, dtype=np.float32)
            if a.shape != (self.action_dim,):
                raise ValueError(f"action shape mismatch at {self.files[file_idx]} t={t}: {a.shape}")
            chunk.append(a)

        chunk = np.stack(chunk, axis=0)  # (L, A)
        chunk = torch.from_numpy(chunk)  # float32

        return {
            "actions": chunk,  # (L,A)
            "file": str(self.files[file_idx]),
            "start_t": int(start_t),
        }
