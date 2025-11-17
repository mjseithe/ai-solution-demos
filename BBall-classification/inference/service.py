import os
import io
import json
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import io as tvio, transforms as T
import bentoml
from bentoml.io import JSON, NumpyNdarray, Multipart, File

# ---- model + input geometry (match your export) ----
MODEL_PT = os.environ.get("MODEL_PT", "triton_repo/slowfast/1/model.pt")
NUM_CLASSES = int(os.environ.get("NUM_CLASSES", "2"))
T_SLOW, T_FAST, ALPHA = 8, 32, 4
CROP = 224
MEAN = [0.45, 0.45, 0.45]
STD  = [0.225, 0.225, 0.225]

# ---- preprocessing ----
_spatial = T.Compose([
    T.Resize((CROP, CROP)),
    T.ToTensor(),
    T.Normalize(mean=MEAN, std=STD),
])

def _sample_indices(total: int, n: int):
    if n <= 1: return [total // 2]
    return np.linspace(0, max(0, total - 1), num=n).astype(np.int64).tolist()

def build_slowfast_from_video_bytes(data: bytes):
    # decode bytes to a temp buffer the torchvision reader understands
    # tvio.read_video accepts a path; to avoid disk, save to BytesIO->tempfile
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(data); f.flush()
        video, _, _ = tvio.read_video(f.name, pts_unit="sec")  # [T,H,W,C] uint8

    if video.numel() == 0:
        raise ValueError("Empty or unreadable video")

    total = video.shape[0]
    fast_idxs = _sample_indices(total, T_FAST)

    frames = []
    for i in fast_idxs:
        img = Image.fromarray(video[i].numpy()).convert("RGB")
        frames.append(_spatial(img))  # [C,H,W]

    fast = torch.stack(frames, dim=1)        # [C, T_fast, H, W]
    slow = fast[:, ::ALPHA, :, :]            # [C, T_slow, H, W]
    return slow.unsqueeze(0), fast.unsqueeze(0)  # add batch: [1,C,T, H, W]

# ---- Runner wrapping TorchScript ----
class SlowFastRunnable(bentoml.Runnable):
    SUPPORTED_RESOURCES = ("cpu", "nvidia")
    SUPPORTS_CPU_MULTI_THREADING = True

    def __init__(self):
        self.model = torch.jit.load(MODEL_PT, map_location="cpu").eval()

    @bentoml.Runnable.method(batchable=False)
    def infer_tensors(self, slow: np.ndarray, fast: np.ndarray) -> np.ndarray:
        # slow/fast: [N,C,T,H,W] float32
        with torch.no_grad():
            slow_t = torch.from_numpy(slow)
            fast_t = torch.from_numpy(fast)
            out = self.model([slow_t, fast_t])  # [N, num_classes]
            return out.detach().cpu().numpy()

    @bentoml.Runnable.method(batchable=False)
    def infer_video_bytes(self, video_bytes: bytes) -> np.ndarray:
        with torch.no_grad():
            slow_t, fast_t = build_slowfast_from_video_bytes(video_bytes)
            out = self.model([slow_t, fast_t])  # [1, num_classes]
            return out.detach().cpu().numpy()

runner = bentoml.Runner(SlowFastRunnable, name="slowfast_runner")
svc = bentoml.Service("slowfast", runners=[runner])

# ---- API 1: tensors endpoint (for programmatic clients) ----
tensor_io = Multipart(
    slow=NumpyNdarray(dtype="float32", shape=(-1, 3, T_SLOW, CROP, CROP)),
    fast=NumpyNdarray(dtype="float32", shape=(-1, 3, T_FAST, CROP, CROP)),
)
@svc.api(input=tensor_io, output=NumpyNdarray(dtype="float32", shape=(-1, NUM_CLASSES)))
def infer_tensors(slow: np.ndarray, fast: np.ndarray) -> np.ndarray:
    return runner.infer_tensors.run(slow, fast)

# ---- API 2: raw video upload (what you want for OpenWebUI) ----
@svc.api(input=File(), output=JSON())
def infer_video(file: File):
    data = file.read()
    logits = runner.infer_video_bytes.run(data)  # [1,num_classes]
    # softmax + topk
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = e / e.sum(axis=1, keepdims=True)
    topk = int(os.environ.get("TOPK", "5"))
    idx = probs[0].argsort()[::-1][:topk].tolist()
    return {
        "topk": [
            {"index": int(i), "score": float(probs[0, i])}
            for i in idx
        ],
        "logits": logits[0].tolist()
    }

