# AI Model TestBench V2
[中文](README_zh.md) · [Acceptance & EXP11–23](docs/v2_experimental_results.md) · [Recorded runs](experiments/v2/20261225-124016-bench-43d92e/runs.json) · [V1 CPU suite](#v1-cpu-suite)

**How much latency does a deployment save once it returns detections?** This repository runs one verified YOLOX-Nano on CPU and a laptop GPU. It tests tensor parity, COCO detection quality, tail latency, throughput under load and frame identity after backpressure. The [architecture](docs/v2_architecture.md) keeps letterbox geometry on each frame. Python adapters handle named tensors. A standalone C++17 executable uses one execution context, stream and buffer set per worker. A bounded queue and futures connect the producer to those workers. Pytest and per-run collectors preserve evidence before applying gates.

Windows 11 · i7-14700HX · RTX 4070 Laptop 8 GiB · driver 566.24 · PyTorch 2.8 cu126 · ORT GPU 1.23.2 · TensorRT 10.8.0.43 · OpenCV 4.12 · MSVC 19.40. CUDA events and Nsight Systems separate transfer, enqueue and execution. WSL2 ran the C++ queue tests only.

|Measured comparison|Outcome on this machine|
|---|---|
|C++ allocation per frame → reuse, FP32|P95 8.34 → 6.76 ms. Throughput 137.50 → 167.73 FPS|
|C++ serial → two workers, JPEG replay|114.98 → 224.55 FPS, zero drops. P95 increased from 10.99 to 11.88 ms|
|[FP32 → mixed FP16](experiments/v2/20261225-124016-bench-43d92e/native.csv)|Native P95 6.70 → 5.90 ms. Python P95 regressed from 10.07 to 18.80 ms in a separate comparison|
|[100-image COCO subset](experiments/v2/20261225-124016-bench-43d92e/quality.csv)|FP32 mAP .3454, FP16 .3455. Both full Conv INT8 runs failed. Neck-only QDQ .3419 passed the exploratory budget|
|[15-minute paced replay](experiments/v2/20261225-124016-bench-43d92e/pipeline.csv)|26,969 of 27,030 frames completed. 6.42% of completed frames exceeded 33.33 ms|

![Measured application tail latency and throughput across three rounds](experiments/v2/20261225-124016-bench-43d92e/bench.png)

## Windows GPU quick start

Start at the repository root. Read the [source and data notices](THIRD_PARTY_NOTICES.md). Use Python 3.12 x64, VS 2022 C++ tools, CUDA Toolkit 12.4, Nsight Systems and the [SDK setup](docs/v2_environment.md). Extract the TensorRT Windows SDK under `.research/v2/TensorRT-10.8.0.43` and OpenCV under `.research/v2/sdk/opencv/build`. Keep V1's CPU ORT in its own environment. Run the installation and independent ONNX export once. In each new shell, dot-source `. ./scripts/gpu-env.ps1`.

```powershell
python -m venv .venv-gpu
. ./scripts/gpu-env.ps1
& $py -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -e ".[gpu,vision,test]" "$trt/python/tensorrt-10.8.0.43-cp312-none-win_amd64.whl"
& $py -m pip check
& $py scripts/prepare_vision.py
& $py -m testbench_vision.dataset
& $py scripts/v2_build.py export
& $py scripts/v2_smoke.py
foreach ($mode in "fp16","minmax","entropy","neck") { & $py scripts/v2_build.py $mode }
```

The preparation script obtains checksum-pinned official weights, annotations and COCO20, exporting opset 17 if missing. The second dataset command adds 64 training and 80 validation images. The independent export checks byte equality with the verified graph. Smoke builds the local FP32 engine and runs CPU, CUDA and Python TensorRT. Only use trusted local plans and manifests. The manifest contains the expected digest. Rebuild on the target GPU.

### Native build and inference

```powershell
& $cm -S cpp/vision -B build/v2 -G "Visual Studio 17 2022" -A x64 "-DTRT_ROOT=$trt" "-DOpenCV_DIR=$cv"
& $cm --build build/v2 --config Debug
& $cm --build build/v2 --config Release
& (Join-Path (Split-Path $cm) ctest.exe) --test-dir build/v2 -C Release --output-on-failure

$engines = @(Get-ChildItem artifacts/v2/fp32-*.plan)
if ($engines.Count -ne 1) { throw 'Select one verified local FP32 engine for this GPU' }
$plan = $engines[0].FullName
$sha = (Get-Content ([IO.Path]::ChangeExtension($plan,'json')) -Raw | ConvertFrom-Json).sha256
$run = "reports/v2/cli-$([guid]::NewGuid().ToString('N'))"
& ./build/v2/Release/vision.exe $plan $sha image:data/coco20/000000000139.jpg $run 200 30 pinned 2 2 block 0 0
```

The last command uses a predecoded image, 200 frames, 30 warmups per slot, two workers, queue capacity two and no pacing or artificial delay. Pass a newline-separated path list or `video:clip.avi` as the source. Use `pinned 1 2 reject 30 0` for paced input. The output directory must be new. Inspect `boxes.csv`, `frames.csv` and `queue.csv`.

### Validate and measure

Run commands individually. The quality sweep exits 1 when it rejects a candidate. Inspect `quality.json` even on failure. The final command takes about 15 minutes. The [measurement guide](docs/v2_benchmark_methodology.md) covers paired baseline checks, thresholds, archives and chart generation.

```powershell
$r = "reports/v2/gpu-$([guid]::NewGuid().ToString('N'))"
& $py -m pytest v2_tests -q --config configs/yolox.yaml --results "$r/results.json" --failure-dir "$r/failures" --html="$r/tests.html" --self-contained-html --junitxml="$r/tests.xml"
& $py -m testbench_vision.validation
& $py scripts/v2_diagnose.py
& $py scripts/v2_profile.py
& $py scripts/v2_benchmark.py bench
& $py scripts/v2_native.py
& $py scripts/v2_benchmark.py pipeline
& $py -m testbench_vision.evidence
```

The model is static B1, 416×416 BGR. COCO100 includes the original 20. Profiling and long replay had other workloads on the device. The short video is an MJPG file made from those images. No live camera, robotics, production SLA or complete COCO evaluation. The paired performance gate also rejected Entropy INT8. See [precision](docs/v2_quantization.md), [profiling](docs/v2_profiling.md), [test reports](experiments/v2/20261225-124016-bench-43d92e/tests.zip), [60-hour walkthrough](docs/v2_learning_plan.md) and [contributions](docs/contributions.md). Detailed engineering notes are in Chinese.

## V1 CPU suite

The following table preserves the original CPU release. Current V2 retest counts are in the [acceptance report](docs/v2_experimental_results.md).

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
python -m pytest tests/faults -q --failure-dir reports/replay-F11-NEW
python scripts/reproduce_failure.py --root reports/replay-F11-NEW --case F11
python scripts/run_experiments.py --timing-gate
```

Each run_tests.py run creates `reports/<run-id>/` with eon.html, eon.xml, results.json and coverage/index.html. Replace replay-F11-NEW with a fresh folder on each replay. Experiment runs create timestamped folders under experiments/runs. The first release is tagged ericsson-p0. No remote CI result is claimed.

[Results and methodology](docs/experimental_results.md) · [Architecture](docs/architecture.md) · [Source audit](docs/source_review.md) · [Test plan](docs/test_plan.md) · [Traceability](docs/requirements_traceability.md) · [Contribution boundaries](docs/contributions.md)

The evaluation covers KPI A only. March is excluded because of shared subsequences with April. Precision was 29.76% and recall 75.76%. The fault catalog measures known scenarios. Timings are specific to the local CPU. Code is MIT licensed. Third-party data remains under its own terms.

## Optional CPU extensions

[Reproduction and measurements](docs/extensions.md) include 14 YOLOX Nano tests on the first 20 COCO val2017 images by ID, 4 C++ ORT tests, and profiling and static INT8 trials. The mixed QDQ model grew in size and failed FP32 parity. The default remains FP32. Dockerfile provided, container build unverified.

```powershell
python -m pip install -e ".[dev,vision]"
python scripts/prepare_vision.py
python -m pytest vision_tests --config configs/yolox.yaml
python scripts/optimize_ort.py
python scripts/build_cpp.py
python -m pytest cpp_tests
```

The C++ build script targets Windows x64 and Visual Studio 2022. See the [third-party notices](THIRD_PARTY_NOTICES.md) for Apache-2.0 components.
