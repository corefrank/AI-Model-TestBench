# Third-party notices

Review links and immutable revisions are in [source review](docs/source_review.md). No upstream source or weights vendored. MIT references © 2026 JafarBanar and © 2026 AKJ7. Polygraphy runner © 1993–2024 NVIDIA CORPORATION & AFFILIATES, Apache-2.0. Retain applicable notices and license texts if redistributing upstream code.

EON1-Cell-U © 2023 Ericsson Research. [README](https://github.com/EricssonResearch/eon) and license heading say CC BY-ND 4.0 while the [license body](https://github.com/EricssonResearch/eon/blob/f8a8b418ed45ff13d7ea9e0793e1bc98da3a8a5c/LICENSE) says BY-NC-ND 4.0. Conservative scope here is private non-commercial study. Do not redistribute modified data. Seek clarification before commercial use or redistribution. No dataset, window arrays or model binaries included in Git. Citation for publications: Ebenezer R H P Isaac & Akshat Sharma, [Adaptive Thresholding Heuristic for KPI Anomaly Detection](https://arxiv.org/abs/2308.10504), 2023.

## Optional vision extension

src/testbench_vision/nano contains adapted code from [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX/tree/6ddff4824372906469a7fae2dc3206c7aa4bbaee/yolox/models), copyright Megvii Inc. and its affiliates, [Apache License 2.0](src/testbench_vision/nano/LICENSE.txt). Source headers retained. network_blocks, darknet and yolo_pafpn use local formatting with unused Darknet removed. NanoHead is an inference-only adaptation. Third-party portions retain their license. The [official checkpoint](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) is downloaded separately. No upstream weights, images or annotations redistributed. [COCO](https://cocodataset.org/#termsofuse) images retain individual licenses and attribution in the official metadata. Reference: Lin et al., Microsoft COCO: Common Objects in Context, ECCV 2014.

Optional C++ build uses the [Microsoft ONNX Runtime SDK v1.23.2](https://github.com/microsoft/onnxruntime/releases/tag/v1.23.2), copyright Microsoft Corporation, MIT. Archive GIT_COMMIT_ID a83fc4d58cb48eb68890dd689f94f28288cf2278. SDK and DLLs excluded from Git. Retain its LICENSE and ThirdPartyNotices.txt when distributing binaries.

## V2 deployment

See [reviewed revisions and execution boundaries](docs/v2_source_review.md). Reference-only sources include NVIDIA TensorRT OSS samples, Polygraphy and Model Optimizer (Apache-2.0), NVIDIA CUDA Samples (BSD-3-Clause), shouxieai/tensorRT_Pro and cyrusbehr/tensorrt-cpp-api (MIT), and Microsoft ONNX Runtime (MIT). The V2 runtime, queue, tests and experiments are independently implemented. The adapted V1 YOLOX network retains the notices above. TensorRT binaries, CUDA, Nsight and cuDNN are downloaded separately under NVIDIA terms. OpenCV 4.12 is used under its [license](https://github.com/opencv/opencv/blob/4.12.0/LICENSE). No SDK binaries included.

COCO train2017 and val2017 images remain subject to individual Flickr licenses. The additional manifest records IDs, license numbers and digests. See [COCO terms and credits](https://cocodataset.org/#termsofuse) and image metadata in [the original annotations](https://cocodataset.org/#download). Local research only. No photos, replay video, annotations or trained weights are distributed here.
