FROM python:3.10-slim

# system libs for video decode
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install SlowFast WITHOUT pulling optional deps like detectron2
RUN pip install --no-cache-dir --no-deps \
    git+https://github.com/facebookresearch/SlowFast.git

# your code
COPY . .
EXPOSE 8000
ENV PYTHONUNBUFFERED=1
# Required at runtime:
#   - SLOWFAST_CFG=/app/app/slowfast_config.yaml
#   - PTH_PATH=/app/models/best.pth
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]

