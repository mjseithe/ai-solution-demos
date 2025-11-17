import os
import torch
import torch.nn as nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def _strip_module_prefix(state_dict: dict) -> dict:
    out = {}
    for k, v in state_dict.items():
        out[k[7:]] = v if k.startswith("module.") else v
    return out

def _load_ckpt(pth_path: str):
    ckpt = torch.load(pth_path, map_location=DEVICE)
    if isinstance(ckpt, dict):
        # Common keys in SlowFast checkpoints
        for k in ["state_dict", "model_state", "model", "net", "weights"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                return _strip_module_prefix(ckpt[k])
        # Or already a flat state_dict
        if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            return _strip_module_prefix(ckpt)
    raise ValueError(f"Unrecognized state_dict format in {pth_path}")

def _build_from_slowfast_cfg(cfg_path: str, num_classes: int | None):
    from slowfast.config.defaults import get_cfg
    from slowfast.models import build_model

    cfg = get_cfg()
    cfg.merge_from_file(cfg_path)
    if num_classes is not None:
        cfg.MODEL.NUM_CLASSES = int(num_classes)
    # small safety: single-item batch at inference
    if hasattr(cfg, "TEST"):
        cfg.TEST.BATCH_SIZE = 1
    model = build_model(cfg)
    return model, cfg

def build_model():
    """
    Env:
      PTH_PATH      (default: models/best.pth)
      SLOWFAST_CFG  (required) path to training YAML
      NUM_CLASSES   (optional override)
    """
    pth_path = os.getenv("PTH_PATH", "models/best.pth")
    cfg_path = os.getenv("SLOWFAST_CFG")
    if not cfg_path:
        raise ValueError("SLOWFAST_CFG is required for SlowFast state_dicts")
    num_classes = os.getenv("NUM_CLASSES")
    num_classes = int(num_classes) if num_classes is not None else None

    state = _load_ckpt(pth_path)
    model, cfg = _build_from_slowfast_cfg(cfg_path, num_classes)

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print("[model.py] missing keys:", missing)
        print("[model.py] unexpected keys:", unexpected)

    return model.to(DEVICE).eval(), cfg
