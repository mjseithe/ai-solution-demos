import os, json, tempfile, torch
from fastapi import UploadFile
from app.model import build_model
from app.transforms import build_video_transform

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load model + cfg once (process start)
MODEL, CFG = build_model()
VIDEO_XFORM = build_video_transform(CFG)

# Optional labels
LABELS_PATH = os.getenv("LABELS_PATH", "app/labels.json")
if os.path.exists(LABELS_PATH):
    with open(LABELS_PATH, "r") as f:
        LABELS = json.load(f)
else:
    LABELS = None

def _postprocess(logits, topk=5):
    probs = torch.softmax(logits, dim=1).squeeze(0)  # [C]
    k = min(topk, probs.numel())
    scores, idxs = torch.topk(probs, k=k)
    out = []
    for s, i in zip(scores.tolist(), idxs.tolist()):
        out.append({
            "id": i,
            "label": (LABELS[i] if LABELS and i < len(LABELS) else str(i)),
            "score": float(s)
        })
    return out

async def run_inference(file: UploadFile, topk: int = 5):
    # Save upload to temp (decord needs a file path)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.write(await file.read()); tmp.flush(); tmp.close()

    # Build Slow & Fast pathway tensors
    inputs = VIDEO_XFORM(tmp.name)  # [ slow: [1,C,T/alpha,H,W], fast: [1,C,T,H,W] ]
    # Move to device
    inputs = [x.to(DEVICE) for x in inputs]

    with torch.inference_mode():
        logits = MODEL(inputs)  # SlowFast forward expects list of pathways
    top = _postprocess(logits, topk=topk)

    # Optionally, clean up temp file
    try: os.unlink(tmp.name)
    except: pass

    return {
        "topk": top,
        "model_device": DEVICE,
        "t_fast": int(inputs[1].shape[2]),
        "t_slow": int(inputs[0].shape[2]),
    }

