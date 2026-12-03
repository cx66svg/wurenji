ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

WORKDIR /workspace
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY run.py sparse_retrieval.py ./
ENV QIYUAN_SPARSE_RETRIEVAL=1

CMD ["python", "/workspace/run.py"]
