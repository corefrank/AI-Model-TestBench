"""Summarize measured vision and ORT experiments without rerunning inference."""

from pathlib import Path
from statistics import median
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd
from ai_model_testbench.io_utils import read


def main() -> None:
    root = Path("experiments")
    vision = root / "vision"
    entries = read(vision / "results.json")["tests"]
    accuracy = []
    timing = []
    for row in entries:
        if row["status"] != "PASS":
            raise ValueError(row["test_id"])
        m = row["actual"]
        engine = row["backend"]
        if "runs" in m:
            for i, r in enumerate(m["runs"]):
                timing.append(
                    dict(
                        engine=engine,
                        repeat=i,
                        image_id=m["image_id"],
                        rss_mb=r["rss_mb"],
                        fps=r["throughput"],
                        load_ms=r["load_ms"],
                        cold_ms=r["cold_ms"],
                        core_p95_ms=r["latency_ms"]["core"]["p95"],
                        **r["latency_ms"]["e2e"],
                    )
                )
        elif "map" in m:
            accuracy.append(dict(engine=engine, condition="clean", **m))
        elif "changed" in m:
            accuracy.append(dict(engine=engine, condition=m["kind"], **m["changed"]))
    acc = pd.DataFrame(accuracy)
    acc.to_csv(vision / "accuracy.csv", index=False)
    pd.DataFrame(timing).to_csv(vision / "timing.csv", index=False)
    ort = pd.read_csv(root / "ort" / "results.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    scores = acc[acc.engine == "ort"]
    axes[0].barh(scores.condition, scores["map"], color="#087e83")
    axes[0].set(title="COCO subset · 20 images", xlabel="ORT mAP (IoU 0.50–0.95)", xlim=(0, 0.45))
    for i, k in enumerate(["torch", "ort"]):
        v = [r["p95"] for r in timing if r["engine"] == k]
        axes[1].bar(i, median(v), color="#374b83", width=0.55)
        axes[1].scatter([i] * len(v), v, color="#dc7039", zorder=3)
    axes[1].set_xticks([0, 1], ["PyTorch", "ORT"])
    axes[1].set(title="YOLOX Nano · image 139", ylabel="End-to-end P95 (ms)")
    for i, k in enumerate(["fp32-off", "fp32", "fp32-2t", "qdq"]):
        v = ort[ort.variant == k].p95_ms
        axes[2].bar(i, median(v), color="#087e83", width=0.62)
        axes[2].scatter([i] * len(v), v, color="#dc7039", zorder=3)
    axes[2].set_xticks(range(4), ["Graph off", "FP32", "2 threads", "QDQ"], rotation=15)
    axes[2].set(title="EON · ORT variants", ylabel="End-to-end P95 (ms)")
    fig.savefig(root / "extensions.png", dpi=150)


if __name__ == "__main__":
    main()
