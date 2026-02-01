# Build stage
FROM python:3.11-slim as builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip setuptools wheel

COPY requirements.txt requirements-train.txt ./

RUN python -m venv /build/venv
ENV PATH="/build/venv/bin:$PATH"

RUN sed -i '/^torch/d' requirements.txt && sed -i '/^torch/d' requirements-train.txt

RUN pip install --no-cache-dir torch==2.2.0+cpu -r requirements.txt -r requirements-train.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple

FROM ubuntu:22.04

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip libgomp1 execstack && \
    ln -sf /usr/bin/python3.11 /usr/bin/python && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /build/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Fix onnxruntime executable stack issue
RUN execstack -c /opt/venv/lib/python3.11/site-packages/onnxruntime/capi/onnxruntime_pybind11_state.cpython-311-x86_64-linux-gnu.so 2>/dev/null || true

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH="/app:$PYTHONPATH"
ENV HF_HOME=/app/cache
ENV MODEL_PATH=/app/models

COPY training/ ./training/
COPY src/ ./src/
COPY data/ ./data/
COPY test/test_datasets_variations.py ./
COPY test/test_superstore.py ./
COPY test/test_products_large.py ./

RUN mkdir -p /app/models /app/data /app/cache /app/uploads /tmp && chmod -R 777 /app/cache /app/uploads /tmp /app/models

CMD ["python", "-m", "training.quantize_onnx_int8"]
