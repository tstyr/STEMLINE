FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cu128
COPY cloud/requirements.txt /app/cloud/requirements.txt
RUN pip install --no-cache-dir -r cloud/requirements.txt
COPY server /app/server
COPY cloud /app/cloud
ENV PYTHONUNBUFFERED=1 HF_HOME=/cache/huggingface TORCH_HOME=/cache/torch STEMLINE_CACHE_ROOT=/cache/stemline
CMD ["python", "-m", "cloud.runpod_worker"]
