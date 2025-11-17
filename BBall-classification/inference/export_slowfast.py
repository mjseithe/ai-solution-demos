# ===================== SHIMS (must be before any SlowFast imports) =====================
import sys, types, torch, torch.nn as nn, torch.nn.functional as F

# 1) pytorchvideo.losses (SoftTargetCrossEntropyLoss)
pv_losses_root = types.ModuleType("pytorchvideo.losses")
sys.modules["pytorchvideo.losses"] = pv_losses_root
pv_losses_stce = types.ModuleType("pytorchvideo.losses.soft_target_cross_entropy")
class SoftTargetCrossEntropyLoss(nn.Module):
    def forward(self, logits, targets):
        # If targets are class indices
        if isinstance(targets, torch.Tensor) and targets.dtype in (torch.long, torch.int64) and targets.ndim == 1:
            return F.cross_entropy(logits, targets)
        # If targets are class probabilities
        logp = F.log_softmax(logits, dim=1)
        return (-targets * logp).sum(dim=1).mean()
pv_losses_stce.SoftTargetCrossEntropyLoss = SoftTargetCrossEntropyLoss
sys.modules["pytorchvideo.losses.soft_target_cross_entropy"] = pv_losses_stce

# 2) pytorchvideo.layers.distributed (single-process no-ops)
pv_dist = types.ModuleType("pytorchvideo.layers.distributed")
def _ret_x(x,*a,**k): return x
pv_dist.all_reduce_with_parallel_group = _ret_x
pv_dist.all_gather = lambda x,*a,**k: [x]
pv_dist.cat_all_gather = _ret_x
pv_dist.get_local_process_group = lambda *a,**k: None
pv_dist.get_world_size  = lambda *a,**k: 1
pv_dist.get_world_rank  = lambda *a,**k: 0
pv_dist.get_local_rank  = lambda *a,**k: 0
pv_dist.get_local_size  = lambda *a,**k: 1
pv_dist.is_distributed_training_run = lambda *a,**k: False
pv_dist.barrier = lambda *a,**k: None
pv_dist.init_distributed_training = lambda *a,**k: None
pv_dist.destroy_process_group = lambda *a,**k: None
pv_dist.get_distributed_backend = lambda *a,**k: "gloo"
pv_dist.is_master_proc = lambda *a,**k: True
pv_dist.is_root_proc   = lambda *a,**k: True
sys.modules["pytorchvideo.layers.distributed"] = pv_dist

# 3) detectron2.layers.ROIAlign (never used for classification paths)
det2 = types.ModuleType("detectron2")
det2_layers = types.ModuleType("detectron2.layers")
class ROIAlign(nn.Module):
    def __init__(self, *a, **k): super().__init__()
    def forward(self, *a, **k):
        raise RuntimeError("detectron2 ROIAlign stub hit; classification export should not use this.")
det2_layers.ROIAlign = ROIAlign
sys.modules["detectron2"] = det2
sys.modules["detectron2.layers"] = det2_layers

# 4) lightweight matplotlib + cv2 shims (optional; safe if real pkgs are installed)
if "matplotlib" not in sys.modules:
    mpl = types.ModuleType("matplotlib"); mpl_pyplot = types.ModuleType("matplotlib.pyplot")
    def _no_op(*a, **k): return None
    for name in ("plot","imshow","figure","show","tight_layout","savefig","clf","close"):
        setattr(mpl_pyplot, name, _no_op)
    sys.modules["matplotlib"] = mpl
    sys.modules["matplotlib.pyplot"] = mpl_pyplot

if "cv2" not in sys.modules:
    cv2_stub = types.ModuleType("cv2")
    def _no_op(*a, **k): return None
    for name in ("imread","imwrite","resize","cvtColor","imshow","waitKey","destroyAllWindows"):
        setattr(cv2_stub, name, _no_op)
    sys.modules["cv2"] = cv2_stub
# =================== END SHIMS ===================

import os, json
from pathlib import Path
from slowfast.config.defaults import get_cfg
from slowfast.models import build_model

# ---------- SETTINGS ----------
CONFIG_PATH = os.environ.get(
    "SLOWFAST_STOCK_CFG",
    "third_party/slowfast_repo/configs/Kinetics/SLOWFAST_8x8_R50.yaml"  # update if needed
)
PTH_PATH = os.environ.get("PTH_PATH", "models/best.pth")
NUM_CLASSES = int(os.environ.get("NUM_CLASSES", "2"))

# input geometry from your prints
T_SLOW, T_FAST, H, W = 8, 32, 224, 224

TRITON_DIR = Path("triton_repo/slowfast")
# ------------------------------

def _load_state_dict(path: str):
    sd = torch.load(path, map_location="cpu")
    if not isinstance(sd, dict):
        raise ValueError("Expected a dict (state_dict or wrapper), got: %r" % type(sd))
    # common wrappers
    for k in ("state_dict","model_state","model","net","weights"):
        if k in sd and isinstance(sd[k], dict):
            sd = sd[k]; break
    # strip DataParallel prefix
    return { (k[7:] if k.startswith("module.") else k): v for k,v in sd.items() }

def build_slowfast_model():
    if not os.path.exists(CONFIG_PATH):
        raise FileNotFoundError(
            f"Missing stock config at {CONFIG_PATH}. "
            "Clone SlowFast and set SLOWFAST_STOCK_CFG, e.g.\n"
            "  git clone https://github.com/facebookresearch/SlowFast.git third_party/slowfast_repo\n"
            "  export SLOWFAST_STOCK_CFG=third_party/slowfast_repo/configs/Kinetics/SLOWFAST_8x8_R50.yaml"
        )
    cfg = get_cfg()
    cfg.merge_from_file(CONFIG_PATH)

    # minimal overrides
    cfg.NUM_GPUS = 0
    cfg.TEST.BATCH_SIZE = 1
    cfg.MODEL.NUM_CLASSES = NUM_CLASSES

    cfg.SLOWFAST.ALPHA = 4
    cfg.DATA.NUM_FRAMES = T_FAST      # frames for FAST pathway
    cfg.DATA.SAMPLING_RATE = 1
    cfg.DATA.INPUT_CHANNEL_NUM = [3,3]
    cfg.DATA.TRAIN_CROP_SIZE = H
    cfg.DATA.TEST_CROP_SIZE  = H

    model = build_model(cfg).eval()
    return model

def main():
    print("Loading model from YAML + state_dict...")
    model = build_slowfast_model()
    state = _load_state_dict(PTH_PATH)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:   print("[warn] missing keys:", missing)
    if unexpected:print("[warn] unexpected keys:", unexpected)

    class Wrapper(nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, slow: torch.Tensor, fast: torch.Tensor):
            return self.m([slow, fast])

    wrapped = Wrapper(model).cpu().eval()

    print("Tracing TorchScript...")
    slow = torch.randn(1, 3, T_SLOW, H, W)
    fast = torch.randn(1, 3, T_FAST, H, W)
    ts = torch.jit.trace(wrapped, (slow, fast))
    (TRITON_DIR / "1").mkdir(parents=True, exist_ok=True)
    out_path = TRITON_DIR / "1" / "model.pt"
    ts.save(str(out_path))
    print(f"✔ Saved TorchScript to {out_path}")

    cfg_txt = f"""
name: "slowfast"
backend: "pytorch"
max_batch_size: 4
input [
  {{ name: "INPUT__0" data_type: TYPE_FP32 dims: [3, {T_SLOW}, {H}, {W}] }},
  {{ name: "INPUT__1" data_type: TYPE_FP32 dims: [3, {T_FAST}, {H}, {W}] }}
]
output [
  {{ name: "OUTPUT__0" data_type: TYPE_FP32 dims: [{NUM_CLASSES}] }}
]
instance_group [ {{ kind: KIND_GPU }} ]
"""
    (TRITON_DIR / "config.pbtxt").write_text(cfg_txt.strip() + "\n")
    print(f"✔ Wrote Triton config to {TRITON_DIR / 'config.pbtxt'}")
    print("Done.")

if __name__ == "__main__":
    main()
