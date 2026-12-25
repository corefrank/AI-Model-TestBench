"""Create a new, portable report from explicit run folders. Never select a best run."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import zipfile
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ai_model_testbench.io_utils import read, dump, digest


def table(path: Path, rows: list) -> None:
    if not rows:
        raise ValueError(path)
    with path.open("x", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def latency(t: dict) -> dict:
    return {k: t[k] for k in ("p50", "p95", "p99", "mean", "std")}


def perf(path: Path) -> list:
    result = []
    for r in range(read(path / "run.json")["config"]["repeats"]):
        for f in sorted((path / str(r)).iterdir()):
            native = f.is_dir()
            data = read(f / "result.json" if native else f)
            t = data["times"]
            result.append(
                dict(
                    run=path.name,
                    round=r,
                    name=f.stem,
                    **latency(t["total"]),
                    fps=data["fps"],
                    pre=t["pre"]["mean"],
                    post=t["post"]["mean"],
                    host=t["host"]["mean"] if not native else "",
                    gpu=t["gpu"]["mean"]
                    if native
                    else data.get("resident", {}).get("gpu", {}).get("mean", ""),
                    h2d=t["h2d"]["mean"] if native else "",
                    d2h=t["d2h"]["mean"] if native else "",
                    allocate=t["allocate"]["mean"] if native else "",
                    release=t["release"]["mean"] if native else "",
                    peak_rss=data["memory"]["rss"]["max"]
                    if native
                    else max(m["rss"] for m in data["memory"]),
                    peak_device=data["memory"]["device_mib"]["max"]
                    if native
                    else max(m["device_mib"] for m in data["memory"]),
                )
            )
    return result


def stream(path: Path) -> list:
    result = []
    for f in sorted(path.glob("*/result.json")):
        d = read(f)
        result.append(
            dict(
                name=f.parent.name,
                frames=d["frames"],
                drop=d["drop_rate"],
                fps=d["fps"],
                input_fps=d["input_fps"],
                peak_depth=d["peak_depth"],
                wait=d["times"]["wait"]["mean"],
                deadline=d["miss_rate"],
                scheduled=d["scheduled_miss"],
                **latency(d["times"]["total"]),
                peak_rss=d["memory"]["rss"]["max"],
                peak_device=d["memory"]["device_mib"]["max"],
            )
        )
    return result


def quality(path: Path) -> list:
    metrics = read(path / "quality.json")
    rows = []
    for k, v in metrics.items():
        for n in ("20", "100"):
            diff = v if n == "100" else {}
            rows.append(
                dict(
                    name=k,
                    **v["metrics"][n],
                    ref=v.get("ref", ""),
                    max_abs=diff.get("max_abs", ""),
                    mean_abs=diff.get("mean_abs", ""),
                    classes=diff.get("classes", ""),
                    missing=diff.get("missing", ""),
                    extra=diff.get("extra", ""),
                    passed=v.get("gate", {}).get("passed", ""),
                )
            )
    return rows


def check_frames(args: argparse.Namespace) -> dict:
    """Compare the serialized detections to the matching validation image, even after drops."""

    def detections(folder: Path) -> dict:
        boxes = defaultdict(list)
        with (folder / "csv/boxes.csv").open(newline="") as f:
            rows = csv.reader(f)
            next(rows)
            for i, *fields in rows:
                boxes[int(i)].append(fields)
        return boxes

    inputs = (args.accuracy / "inputs.txt").read_text().splitlines()
    ref = detections(args.accuracy / "cpp")
    expected = {Path(path).name: ref[i] for i, path in enumerate(inputs)}
    if len(expected) != len(inputs):
        raise ValueError("duplicate validation filename")
    result = {}
    for run in (args.pipeline, args.soak, args.bench, args.repeat):
        for file in sorted(run.rglob("csv/boxes.csv")):
            folder = file.parent.parent
            cmd = read(folder / "command.json")["argv"]
            if cmd[3].startswith("video:"):
                continue  # Resized MJPG inputs have different pixels.
            names = (
                [cmd[3][6:]]
                if cmd[3].startswith("image:")
                else (run / "images.txt").read_text().splitlines()
            )
            with (file.parent / "queue.csv").open(newline="") as f:
                q = list(csv.DictReader(f))
            with (file.parent / "frames.csv").open(newline="") as f:
                done = [int(row["id"]) for row in csv.DictReader(f)]
            arrivals = [int(row["id"]) for row in q]
            accepted = [int(row["id"]) for row in q if row["dropped"] == "0"]
            actual = detections(folder)
            wrong = [
                i for i in done if actual.pop(i, []) != expected[Path(names[i % len(names)]).name]
            ]
            result[str(folder.relative_to(run.parent))] = dict(
                completed=len(done),
                arrivals=len(q),
                dropped=len(q) - len(accepted),
                ordered=done == accepted and arrivals == list(range(int(cmd[5]))),
                wrong=wrong,
                unexpected=list(actual),
            )
    return result


def inspector(path: Path) -> dict:
    info = {}
    for k in ("fp32", "fp16", "minmax", "entropy", "neck"):
        layers = read(path / f"{k}.json")["Layers"]
        info[k] = dict(
            count=len(layers),
            types=Counter(v["LayerType"] for v in layers),
            output_formats=Counter(
                o["Format/Datatype"].split()[-1] for v in layers for o in v["Outputs"]
            ),
        )
    return info


def charts(out: Path, rows: list, q: list, systems: list, soak: Path, activations: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.2,
        }
    )
    teal, blue, red = "#087f75", "#2454a4", "#c05324"

    def save(fig, name):
        fig.savefig(out / (name + ".png"), dpi=155, bbox_inches="tight")
        plt.close(fig)

    def median(k, field):
        return np.median([r[field] for r in rows if r["name"] == k])

    keys = sorted(set(r["name"] for r in rows), key=lambda k: median(k, "p95"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.8), layout="constrained")
    for ax, metric, label, color in zip(
        axes, ("p95", "fps"), ("Application P95 (ms)", "Throughput (frames/s)"), (blue, teal)
    ):
        for j, k in enumerate(keys):
            v = median(k, metric)
            ax.barh(j, v, color=color, alpha=0.68)
            samples = [r[metric] for r in rows if r["name"] == k]
            ax.plot(samples, [j] * len(samples), ".", color="#172841")
            ax.annotate(
                f"{v:.2f}",
                (max(samples), j),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )
        ax.margins(x=0.18)
        ax.set_yticks(range(len(keys)), keys)
        ax.set_title(label, loc="left")
    fig.suptitle("YOLOX-Nano   /   image 139, B1   /   median and all three rounds")
    save(fig, "bench")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for r in q:
        k = r["name"]
        if r["images"] == 100 and k in ("fp32", "fp16", "minmax", "entropy", "neck"):
            x = median(k, "p95")
            axes[0].scatter(x, r["map"], s=65, color=teal if r["passed"] else red)
            axes[0].annotate(
                k,
                (x, r["map"]),
                xytext=(-22, 9) if k == "fp32" else (4, 7 if k in ("fp16", "entropy") else -14),
                textcoords="offset points",
            )
    axes[0].set(
        xlabel="Application P95 (ms)",
        ylabel="mAP @ .50:.95",
        title="100 validation images   /   orange = rejected",
    )
    axes[0].margins(0.28)
    for k, c in zip(("minmax", "entropy", "neck"), (red, blue, teal)):
        e = read(activations / f"{k}.json")["means"]
        axes[1].plot(list(e.values())[1:], color=c, label=k)
    axes[1].set(
        xlabel="Conv order (ONNX)",
        ylabel="Mean relative L2",
        title="8 training images   /   activation drift",
    )
    axes[1].legend()
    save(fig, "quality")
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    modes = ["cpp-pageable", "cpp-sync", "cpp-pinned", "cpp-allocate"]
    for j, k in enumerate(("pre", "h2d", "gpu", "d2h", "post")):
        ax.bar(
            np.arange(len(modes)) + 0.15 * (j - 2),
            [median(m, k) for m in modes],
            width=0.14,
            label=k,
        )
    ax.set_xticks(range(len(modes)), modes)
    ax.set(
        title="C++ stage means   /   CUDA events and CPU wall time",
        ylabel="ms (separate intervals)",
    )
    ax.margins(y=0.25)
    ax.legend(ncols=5, loc="upper right")
    save(fig, "stages")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for n, c in enumerate((blue, teal, red)):
        v = [r for r in systems if r["name"].startswith(f"offline-{n}-")]
        axes[0].scatter(
            [r["fps"] for r in v],
            [r["p95"] for r in v],
            label=["serial", "1 worker", "2 workers"][n],
            color=c,
        )
    axes[0].set(
        title="Lossless replay, 3 rounds", xlabel="Output FPS", ylabel="P95 frame latency (ms)"
    )
    axes[0].legend()
    for k, c in zip(("block", "reject"), (blue, red)):
        points = sorted(
            (r for r in systems if r["name"].endswith(k)), key=lambda v: v["peak_depth"]
        )
        axes[1].plot(
            [r["peak_depth"] for r in points],
            [r["drop"] * 100 for r in points],
            "o-",
            label=k,
            color=c,
        )
    axes[1].set(
        title="100 FPS offered, 15 ms service delay",
        xlabel="Peak queue depth (frames)",
        ylabel="Dropped input (%)",
    )
    axes[1].legend()
    save(fig, "replay")

    def load(file):
        return np.genfromtxt(soak / "replay" / file, delimiter=",", names=True)

    mem, frames, queue = map(load, ["memory.csv", "csv/frames.csv", "csv/queue.csv"])
    fig, axes = plt.subplots(4, 1, figsize=(10, 7), layout="constrained", sharex=True)
    for ax, k, label in zip(
        axes, ("rss", "device_mib"), ("Process RSS (MiB)", "Device used (MiB)")
    ):
        ax.plot(mem["seconds"] / 60, mem[k], color=teal)
        ax.set_ylabel(label)
    f = frames["id"].astype(int)
    time = queue["arrival_ms"] / 60000
    axes[2].plot(time[f], frames["total"], ".", color=blue, markersize=1)
    axes[2].axhline(1000 / 30, color=red, ls="--")
    axes[2].set_ylabel("Frame (ms)")
    axes[3].plot(time, queue["depth"], color=teal, lw=0.7)
    axes[3].plot(time[queue["dropped"] > 0], queue["depth"][queue["dropped"] > 0], "x", color=red)
    axes[3].set(xlabel="Elapsed minutes", ylabel="Queue depth")
    fig.suptitle("30 FPS replay   /   concurrent workloads during early minutes")
    save(fig, "stability")


def main() -> None:
    p = argparse.ArgumentParser()
    for k in (
        "bench",
        "repeat",
        "pipeline",
        "soak",
        "accuracy",
        "activations",
        "profile",
        "native",
    ):
        p.add_argument("--" + k, required=True, type=Path)
    args = p.parse_args()
    out = Path("experiments/v2") / args.bench.name
    out.mkdir(parents=True)
    dump(out / "runs.json", {k: v.name for k, v in vars(args).items()})
    rows = perf(args.bench)
    q = quality(args.accuracy)
    systems = stream(args.pipeline)
    table(out / "performance.csv", rows + perf(args.repeat))
    table(out / "quality.csv", q)
    control = []
    for f in sorted(args.native.glob("*/result.json")):
        v = read(f)
        control.append(
            dict(
                name=f.parent.name,
                **latency(v["times"]["total"]),
                fps=v["fps"],
                gpu_mean=v["times"]["gpu"]["mean"],
                peak_rss=v["memory"]["rss"]["max"],
                peak_device=v["memory"]["device_mib"]["max"],
            )
        )
    table(out / "native.csv", control)
    table(out / "pipeline.csv", systems + stream(args.soak))
    dump(out / "layers.json", inspector(args.accuracy))
    checks = check_frames(args)
    dump(out / "correspondence.json", checks)
    charts(out, rows, q, systems, args.soak, args.activations)
    # Only measurements and environment metadata. No inputs, model binaries or tensor dumps.
    with zipfile.ZipFile(
        out / "measurements.zip", "x", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for folder in vars(args).values():
            for f in sorted(folder.rglob("*")):
                if (
                    not f.is_file()
                    or f.name in ("boxes.csv", "torch.json")
                    or f.name.endswith("-boxes.json")
                ):
                    continue
                if f.suffix not in (".json", ".csv") and f.name not in (
                    "torch.txt",
                    "inputs.txt",
                    "images.txt",
                    "trtexec.log",
                    "requirements.txt",
                ):
                    continue
                content = f.read_bytes()
                home = str(Path.home())
                for prefix in (home.replace("\\", "\\\\"), home, Path.home().as_posix()):
                    content = content.replace(prefix.encode(), b"<HOME>")
                archive.writestr(f.relative_to(folder.parent).as_posix(), content)
    print(out, digest((out / "measurements.zip").read_bytes()))
    if not checks or any(
        not v["ordered"] or v["wrong"] or v["unexpected"] for v in checks.values()
    ):
        raise ValueError("frame or detection mismatch, see correspondence.json")


if __name__ == "__main__":
    main()
