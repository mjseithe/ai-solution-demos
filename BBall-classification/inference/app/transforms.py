import torch
import numpy as np
from torchvision import transforms as T, io as tvio
from PIL import Image

def build_video_transform(cfg):
    T_fast = int(getattr(cfg.DATA, "NUM_FRAMES", 32))
    alpha = int(getattr(cfg.SLOWFAST, "ALPHA", 4))
    crop = int(getattr(cfg.DATA, "TEST_CROP_SIZE", 224))
    mean = getattr(cfg.DATA, "MEAN", [0.45, 0.45, 0.45])
    std  = getattr(cfg.DATA, "STD",  [0.225, 0.225, 0.225])

    spatial = T.Compose([
        T.Resize((crop, crop)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])

    def _sample_indices(total, n):
        if n <= 1:
            return [total // 2]
        return np.linspace(0, max(0, total - 1), num=n).astype(np.int64).tolist()

    def _decode_and_transform(video_path: str):
        video, _, _ = tvio.read_video(video_path, pts_unit="sec")  # [T,H,W,C] uint8
        if video.numel() == 0:
            raise ValueError(f"Empty video: {video_path}")
        total = video.shape[0]
        fast_idxs = _sample_indices(total, T_fast)

        frames = []
        for i in fast_idxs:
            img = Image.fromarray(video[i].numpy()).convert("RGB")
            frames.append(spatial(img))  # [C,H,W]

        fast_tensor = torch.stack(frames, dim=1)           # [C, T_fast, H, W]
        slow_tensor = fast_tensor[:, ::alpha, :, :]        # [C, T_slow, H, W]
        return [slow_tensor.unsqueeze(0), fast_tensor.unsqueeze(0)]
    return _decode_and_transform

