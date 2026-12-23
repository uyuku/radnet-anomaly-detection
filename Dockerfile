# Execution environment for the RadNet anomaly detection project.
# The image contains code and documents only; mount the data folder at run time:
#   docker build -t radnet .
#   docker run --rm -v "$PWD/data:/workspace/data" radnet python run_pipeline.py --check
FROM python:3.12-slim

# libgomp1 is the OpenMP runtime needed by LightGBM.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY . .

ENV PYTHONPATH=/workspace PYTHONUTF8=1

# Unit tests that need no station data.
CMD ["python", "-m", "pytest", "-q", "-m", "not integration"]
