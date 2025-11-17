from fastapi import FastAPI, UploadFile, File, HTTPException
from app.predict import run_inference

app = FastAPI()

@app.get("/healthz")
def healthz():
    return {"ok": True}

@app.post("/predict")
async def predict(file: UploadFile = File(...), topk: int = 5):
    if not file:
        raise HTTPException(400, "file is required")
    return await run_inference(file, topk=topk)

