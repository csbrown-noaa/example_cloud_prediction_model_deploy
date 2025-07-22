FROM pytorch/pytorch:2.7.1-cuda11.8-cudnn9-runtime

WORKDIR /workspace

# Install system dependencies first (better for caching)
RUN apt-get update && \
    apt-get install -y ffmpeg libsm6 libxext6 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

ENV HOME=/workspace
ENV YOLO_CONFIG_DIR=/workspace

# Create config directory for model to persist
RUN mkdir -p /workspace/.config/Ultralytics
RUN chown -R 8080:8080 /workspace

USER 8080
CMD ["python", "/workspace/app.py"]