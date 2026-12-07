FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PROBE_DATA_DIR=/workspace/data \
    PROBE_RESULTS_DIR=/workspace/results \
    PROBE_MODELS_DIR=/workspace/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libgomp1 \
    openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir numpy scipy scikit-learn pandas matplotlib openai pillow huggingface_hub pytest && \
    pip install --no-cache-dir -e . --no-deps

COPY configs ./configs
COPY probe ./probe
COPY third_party ./third_party
COPY scripts ./scripts
COPY data ./data
COPY tests ./tests
COPY README.md REPRODUCIBILITY.md LICENSE NOTICE.md ./

RUN chmod +x scripts/*.sh
CMD ["bash", "scripts/smoke_test.sh"]
