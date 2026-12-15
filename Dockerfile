FROM python:3.12-slim
WORKDIR /opt/testbench
ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY pyproject.toml LICENSE ./
COPY src/ src/
RUN python -m pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu \
 && python -m pip install --no-cache-dir ".[dev]"
COPY configs/ configs/
COPY scripts/ scripts/
COPY conftest.py ./
COPY tests/ tests/
CMD ["python", "scripts/run_tests.py", "--prepare", "--smoke"]
