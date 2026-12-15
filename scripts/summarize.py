"""Build tables and figures solely from saved runs, without loading EON or weights."""

from pathlib import Path
import sys
from collections import Counter
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from ai_model_testbench.io_utils import dump, read


def summarize(root: Path) -> None:
    raw = root / "raw_results"
    tables = root / "summaries"
    figures = root / "figures"
    for d in (tables, figures):
        d.mkdir(exist_ok=True)
    report = read(raw / "full.json")
    rows = report["tests"]

    def save(name, records):
        df = pd.DataFrame(records)
        df.to_csv(tables / f"{name}.csv", index=False)
        return df

    efficiency = save("efficiency", read(raw / "efficiency.json"))
    save(
        "accuracy",
        [dict(engine=r["backend"], **r["actual"]) for r in rows if r["category"] == "accuracy"],
    )
    save("parity", [r["actual"] for r in rows if r["category"] == "parity"])
    faults = []
    robust = []
    runs = []
    replay = []
    for r in rows:
        event = r["actual"]
        if "basic" in event:
            a, b = event["basic"], event["full"]
            faults.append(
                dict(
                    case=b["case"],
                    definition=b["definition"],
                    injected=b["injected"],
                    expected=b["expected"],
                    basic=a["detected"],
                    full=b["detected"],
                    basic_stage=a["stage"],
                    stage=b["stage"],
                    classification=b["classification"],
                    located=b["located"],
                    missed=b["missed"],
                    analysis_ms=b["analysis_ms"],
                    command=b["command"] if b["injected"] else "",
                )
            )
        if "reproduced" in event:
            replay.append(event)
        if r["category"] == "robustness":
            robust.append(
                dict(
                    engine=r["backend"],
                    kind=event["kind"],
                    level=event["level"],
                    seed=r["seed"],
                    **event["changed"],
                    drop=event["drop"],
                    **{"clean_" + k: v for k, v in event["clean"].items()},
                )
            )
    for r in read(raw / "timing.json")["tests"]:
        if r["category"] != "performance":
            continue
        for i, m in enumerate(r["actual"]["runs"]):
            runs.append(
                dict(
                    engine=r["backend"],
                    repeat=i,
                    **{
                        k: m[k]
                        for k in (
                            "batch",
                            "threads",
                            "load_ms",
                            "cold_ms",
                            "warmup_ms",
                            "throughput",
                            "rss_mb",
                            "delta_mb",
                        )
                    },
                    **{
                        f"{stage}_{k}": v
                        for stage, d in m["latency_ms"].items()
                        for k, v in d.items()
                    },
                )
            )
    perf = save("benchmark", runs)
    roll = perf.groupby(["engine", "batch", "threads"]).agg(
        {
            "e2e_p95": ["min", "median", "max"],
            "throughput": ["min", "median", "max"],
            "rss_mb": ["max"],
        }
    )
    roll.to_csv(tables / "benchmark_range.csv")
    fb = save("faults", faults)
    rb = save("robustness", robust)
    rp = save("replay", replay)
    defects = fb[fb.injected]
    controls = fb[~fb.injected]
    cov = read(raw / "coverage.json")
    save("coverage", [dict(module=k, **v["summary"]) for k, v in cov["files"].items()])
    t = cov["totals"]
    summary = dict(
        statuses=report["summary"],
        groups=dict(Counter(r["group"] for r in rows)),
        parametrized=sum(r["parametrized"] for r in rows),
        lines=t["covered_lines"] / t["num_statements"],
        branches=t["covered_branches"] / t["num_branches"],
        defects=len(defects),
        controls=len(controls),
        basic=int(defects.basic.sum()),
        full=int(defects.full.sum()),
        located=int(defects.located.sum()),
        false_positive=int(controls.full.sum()),
        replay=int(rp.reproduced.sum()),
    )
    dump(tables / "summary.json", summary)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.22,
            "figure.dpi": 150,
        }
    )
    colors = ["#087E83", "#374B83"]

    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(figures / (name + ".png"), bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    for ax, metric, title in zip(
        axes, ["e2e_p95", "throughput"], ["P95 per batch · ms", "Windows per second"]
    ):
        perf.groupby(["batch", "threads", "engine"])[metric].median().unstack().plot.bar(
            ax=ax, color=colors, rot=0
        )
        ax.set(title=title, xlabel="(batch, CPU threads)")
    finish(fig, "performance")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, kind, title in zip(
        axes,
        ["missing", "block", "noise"],
        ["Missing fraction", "Gap length · 15 min steps", "Noise · training SD"],
    ):
        sub = rb[(rb.engine == "ort") & (rb.kind == kind)]
        for col, color in zip(["f1", "recall", "precision"], [*colors, "#D6733A"]):
            ax.plot(sub.level, sub[col], "o-", label=col, color=color)
        ax.set(xlabel=title, ylim=(0, 1))
    axes[0].legend(fontsize=8)
    finish(fig, "robustness")
    fig, ax = plt.subplots(figsize=(5, 2.8))
    bars = ax.bar(
        ["Smoke + accuracy", "Full checks"],
        [100 * defects.basic.mean(), 100 * defects.full.mean()],
        color=colors,
        width=0.55,
    )
    ax.bar_label(bars, fmt="%.1f%%")
    ax.set(
        ylabel="Detected (%)",
        ylim=(0, 116),
        title=f"{len(defects)} isolated injections · {len(controls)} clean controls",
    )
    finish(fig, "detection")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, col, title in zip(
        axes, ["pytest_s", "wall_s"], ["pytest session · s", "Process wall time · s"]
    ):
        for i, key in enumerate(["isolated", "shared"]):
            v = efficiency[efficiency["mode"] == key][col]
            ax.bar(i, v.median(), color=colors[i], width=0.6)
            ax.scatter([i] * len(v), v, c="#D6733A", zorder=3)
        ax.set_xticks([0, 1], ["Per case", "Shared"])
        ax.set_title(title)
    finish(fig, "efficiency")
    print(summary)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
