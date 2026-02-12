# =====================================================
# RBC Cell Segmentation - Docker Container (anemia)
# =====================================================
# Build: docker build -t anemia .
# Run:   docker run -it --gpus all -v $(pwd):/workspace anemia
# =====================================================

# CUDA-enabled PyTorch image
FROM nvcr.io/nvidia/pytorch:24.02-py3

# Set working directory
WORKDIR /workspace

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CUDA_LAUNCH_BLOCKING=1 \
    TORCH_CUDNN_V8_API_ENABLED=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    python3-pip \
    python3-venv \
    wget \
    unzip \
    git \
    gcc \
    g++ \
    make \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip wheel && \
    pip install --no-cache-dir -r requirements.txt

# Create output directories
RUN mkdir -p /workspace/output/predictions /workspace/dataset

# Copy project files
COPY . /workspace/

# Default command
CMD ["/bin/bash"]

# =====================================================
# Usage Examples:
# =====================================================
#
# 1. Build the container:
#    docker build -t anemia .
#
# 2. Train model:
#    docker run --gpus all -it -v $(pwd):/workspace anemia python train_rbc.py
#
# 3. Run prediction:
#    docker run --gpus all -it -v $(pwd):/workspace anemia python predict_rbc.py --input dataset/images/val/1.jpg
#
# 4. Interactive shell:
#    docker run --gpus all -it -v $(pwd):/workspace anemia /bin/bash
#
# =====================================================

