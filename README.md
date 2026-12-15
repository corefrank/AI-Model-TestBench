# AI Model TestBench
**Automated model tests and inference validation for PyTorch and ONNX Runtime** · [中文](README_zh.md)

A CPU-first pytest project for testing an AI model release. The subject is a masked 1D convolutional autoencoder trained locally on [Ericsson Research's synthetic EON1-Cell-U](https://github.com/EricssonResearch/eon). The suite checks time alignment, backend contracts, point labels, perturbations, numerical drift, latency, memory and failure replay.

|Local acceptance|Evidence|
|---|---|
|142 passed · 97.82% line and 93.69% branch coverage of src|[Acceptance](experiments/acceptance/summary.json)|
|18/18 controlled defects detected compared with 10/18 by basic checks, 0/3 clean controls blocked|[Faults](experiments/p0/summaries/faults.csv)|
|54 identical functional cases · session loads 54 → 2 · median process time 7.230 → 6.211 s|[Three paired runs](experiments/p0/summaries/efficiency.csv)|
|2,785 scored points · 100% decision agreement · F1 0.427 on both backends|[Point metrics](experiments/p0/summaries/accuracy.csv)|

![CPU results](experiments/p0/figures/performance.png)

## Run from a fresh checkout

Use Python 3.12 at the repository root. Windows PowerShell was tested. The lock file records the local Windows environment. For Linux install the CPU wheel first as in the [CI workflow](.github/workflows/ci.yml), then install the editable project. See [dataset terms](THIRD_PARTY_NOTICES.md) before downloading.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe scripts/run_tests.py --prepare
```

With the environment active, use these commands. Preparation is explicit and creates missing files. A regular run requires a frozen baseline. Keep the reference files when evaluating a candidate version.

```bash
python scripts/run_tests.py
python -m pytest --config configs/eon.yaml -m smoke -v
python -m pytest tests/faults -q
python scripts/reproduce_failure.py --case F11
python scripts/run_experiments.py --timing-gate
```

Local outputs include reports/eon.html, reports/eon.xml, reports/results.json and reports/coverage/index.html. Experiment runs create timestamped folders under experiments/runs. The first release is tagged ericsson-p0. No remote CI result is claimed.

[Results and methodology](docs/experimental_results.md) · [Architecture](docs/architecture.md) · [Source audit](docs/source_review.md) · [Test plan](docs/test_plan.md) · [Traceability](docs/requirements_traceability.md) · [Contribution boundaries](docs/contributions.md)

The evaluation covers KPI A only. March is excluded because of shared subsequences with April. Precision was 29.76% and recall 75.76%. The fault catalog measures known scenarios. Timings are specific to the local CPU. Code is MIT licensed. Third-party data remains under its own terms.

## Optional CPU extensions

[Reproduction and measurements](docs/extensions.md) include 14 YOLOX Nano tests on the first 20 COCO val2017 images by ID, 4 C++ ORT tests, and profiling and static INT8 trials. The mixed QDQ model grew in size and failed FP32 parity. The default remains FP32. Dockerfile provided, container build unverified.

```powershell
python -m pip install -e ".[dev,vision]"
python scripts/prepare_vision.py
python -m pytest vision_tests --config configs/yolox.yaml --results reports/vision.json
python scripts/optimize_ort.py
python scripts/build_cpp.py
python -m pytest cpp_tests --results reports/cpp.json
```

The C++ build script targets Windows x64 and Visual Studio 2022. See the [third-party notices](THIRD_PARTY_NOTICES.md) for Apache-2.0 components.
