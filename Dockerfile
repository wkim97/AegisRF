FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0;12.0" \
    TORCH_HOME=/opt/torch

RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && python -c "import lpips; lpips.LPIPS(net='alex'); lpips.LPIPS(net='vgg')" \
    && chmod -R a+rX /opt/torch

COPY third_party/NeRF_RPN/nerf_rpn/model/rotated_iou/cuda_op /tmp/cuda_op
RUN pip install --no-cache-dir --no-build-isolation /tmp/cuda_op && rm -rf /tmp/cuda_op

WORKDIR /workspace/AegisRF
