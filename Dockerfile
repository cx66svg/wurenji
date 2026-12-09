ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

WORKDIR /workspace
COPY requirements.txt .
ARG SPARSE_DEVICE=cpu
RUN pip install --no-cache-dir -r requirements.txt && \
    if [ "$SPARSE_DEVICE" = cuda ]; then \
        pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu126 'torch==2.7.1+cu126' && \
        python -c 'import torch; assert torch.version.cuda == "12.6"'; \
    else \
        test "$SPARSE_DEVICE" = cpu; \
    fi
COPY run.py sparse_retrieval.py ./
ARG SPARSE_RETRIEVAL=1
ARG SPARSE_AFFINE_REFINE=0
ARG SPARSE_GALLERY_SCALE=0.65
ARG SPARSE_RESCUE_SCALE=0
ARG SPARSE_WORKERS=3
ARG BUDGET_SECONDS=2700
ARG TILE_FEATURES=160
ARG GIT_REVISION=unknown
LABEL org.opencontainers.image.revision=$GIT_REVISION
ENV QIYUAN_SPARSE_RETRIEVAL=$SPARSE_RETRIEVAL \
    QIYUAN_SPARSE_AFFINE_REFINE=$SPARSE_AFFINE_REFINE \
    QIYUAN_SPARSE_GALLERY_SCALE=$SPARSE_GALLERY_SCALE \
    QIYUAN_SPARSE_RESCUE_SCALE=$SPARSE_RESCUE_SCALE \
    QIYUAN_SPARSE_DEVICE=$SPARSE_DEVICE \
    QIYUAN_SPARSE_WORKERS=$SPARSE_WORKERS \
    QIYUAN_BUDGET_SECONDS=$BUDGET_SECONDS \
    QIYUAN_TILE_FEATURES=$TILE_FEATURES

CMD ["python", "/workspace/run.py"]
