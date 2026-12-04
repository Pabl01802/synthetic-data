"""Final comparison: the runs chosen in Meetings 1-4, from the files they saved.

uv run python evidence/m5_report.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from synthdata.config import EVIDENCE_DIR, RUNS_DIR
from synthdata.pools import POOLS_DIR

# The run chosen in every meeting, in the order the meetings came.
FINAL = {
    "m1-real": ("real", 1),
    "m1-oversample": ("oversample", 1),
    "m1-augment": ("augment", 1),
    "m2-base": ("t2i base", 2),
    "m3-strength-0.7": ("img2img 0.7", 3),
    "m3-ip-0.3": ("ip 0.3", 3),
    "m4-background-one": ("inpaint 1 scene", 4),
    "m4-outpaint-1.25": ("outpaint 1.25", 4),
}
BASELINES = ("oversample", "augment")
METRICS = {"egyptian_mau_recall": "mau_recall", "macro_f1": "macro_f1"}
INK, SECONDARY, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
COLOURS = {1: "#898781", 2: "#eb6834", 3: "#2a78d6", 4: "#a63d9f"}


def load() -> pd.DataFrame:
    """One row per run, split and seed."""
    rows = []
    for run, (method, meeting) in FINAL.items():
        for split, name in (("val", "results.json"), ("test", "test-results.json")):
            results = json.loads((RUNS_DIR / run / name).read_text())
            for entry in results["seeds"]:
                row = {"method": method, "meeting": meeting, "split": split}
                row["seed"] = entry["seed"]
                row["bengal_recall"] = entry["recall"]["Bengal"]
                row.update({short: entry[key] for key, short in METRICS.items()})
                rows.append(row)
    return pd.DataFrame(rows)


def differences(seeds: pd.DataFrame) -> pd.DataFrame:
    """Every method minus each baseline, seed by seed, on the test photos."""
    test = seeds[seeds["split"] == "test"]
    rows = []
    for baseline in BASELINES:
        base = test[test["method"] == baseline].set_index("seed")
        for method in FINAL.values():
            if method[0] == baseline:
                continue
            other = test[test["method"] == method[0]].set_index("seed")
            for metric in ("mau_recall", "macro_f1", "bengal_recall"):
                gap = (other[metric] - base[metric]).round(6)
                rows.append(
                    {
                        "comparison": f"{method[0]} - {baseline}",
                        "metric": metric,
                        "mean": gap.mean(),
                        "min": gap.min(),
                        "max": gap.max(),
                        "seeds_up": int((gap > 0).sum()),
                        "seeds_tied": int((gap == 0).sum()),
                        "seeds_down": int((gap < 0).sum()),
                    }
                )
    return pd.DataFrame(rows)


def costs() -> pd.DataFrame:
    """Generation time, GPU and blocked images of each pool; training time."""
    rows = []
    for run, (method, _) in FINAL.items():
        row = {"method": method}
        pool = json.loads((RUNS_DIR / run / "results.json").read_text())["pool"]
        if pool:
            records = {}
            for line in (POOLS_DIR / pool / "manifest.jsonl").open():
                record = json.loads(line)
                records[record["sample_id"]] = record
            images = list(records.values())
            row["images"] = len(images)
            row["blocked"] = sum(r["status"] != "ok" for r in images)
            row["generation_min"] = sum(r["seconds"] for r in images) / 60
            row["seconds_per_image"] = row["generation_min"] * 60 / len(images)
            row["generation_gpu"] = images[0]["gpu"]
        seeds = [
            json.loads(path.read_text())
            for path in sorted((RUNS_DIR / run).glob("seed-*/run.json"))
        ]
        row["training_min"] = sum(s["seconds"] for s in seeds) / 60
        row["training_gpu"] = seeds[0]["gpu"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")


def style(axis) -> None:
    axis.set_facecolor(SURFACE)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(axis="y", colors=MUTED, length=0)
    axis.tick_params(axis="x", colors=SECONDARY, length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(BASELINE)


def plot_final(seeds: pd.DataFrame, gaps: pd.DataFrame) -> None:
    """Test results per seed, and the gain over oversampling with its range."""
    test = seeds[seeds["split"] == "test"]
    methods = [method for method, _ in FINAL.values()]
    meetings = [meeting for _, meeting in FINAL.values()]
    figure, axes = plt.subplots(1, 3, figsize=(17, 5), facecolor=SURFACE)
    panels = (("mau_recall", "Egyptian Mau recall"), ("macro_f1", "Macro-F1"))
    for axis, (metric, title) in zip(axes[:2], panels, strict=True):
        style(axis)
        for index, (method, meeting) in enumerate(zip(methods, meetings, strict=True)):
            points = test.loc[test["method"] == method].sort_values("seed")[metric]
            shifts = [(seed - 2) * 0.06 for seed in range(len(points))]
            axis.scatter(
                [index + s for s in shifts],
                points,
                s=36,
                color=COLOURS[meeting],
                edgecolors=SURFACE,
                linewidths=1.2,
                zorder=2,
            )
            mean = points.mean()
            axis.hlines(mean, index - 0.25, index + 0.25, color=INK, linewidth=2)
            axis.annotate(
                f"{mean:.3f}",
                (index, mean),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=INK,
            )
        level = test.loc[test["method"] == "oversample", metric].mean()
        axis.axhline(level, color=COLOURS[1], linewidth=1, linestyle=":")
        axis.set_xticks(range(len(methods)), methods, rotation=35, ha="right")
        axis.set_title(title, loc="left", color=INK, fontsize=12)
    axis = axes[2]
    style(axis)
    recall = gaps[
        (gaps["metric"] == "mau_recall")
        & gaps["comparison"].str.endswith("- oversample")
    ]
    labels = [c.removesuffix(" - oversample") for c in recall["comparison"]]
    for index, (label, row) in enumerate(zip(labels, recall.itertuples(), strict=True)):
        meeting = dict(FINAL.values())[label]
        axis.vlines(index, row.min, row.max, color=COLOURS[meeting], linewidth=2)
        axis.scatter(index, row.mean, s=46, color=COLOURS[meeting], zorder=3)
        axis.annotate(
            f"{row.mean:+.3f}",
            (index, row.max),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=INK,
        )
    axis.axhline(0, color=INK, linewidth=1)
    axis.set_ylim(recall["min"].min() - 0.03, recall["max"].max() + 0.04)
    axis.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    axis.set_title(
        "Mau recall gain over oversample (dot = mean, bar = seed range)",
        loc="left",
        color=INK,
        fontsize=11,
    )
    figure.suptitle(
        "Final comparison on the test photos: one dot per seed, black bar = mean, "
        "dotted line = oversample; colour = meeting (grey 1, orange 2, blue 3, "
        "purple 4)",
        x=0.01,
        ha="left",
        color=SECONDARY,
        fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(EVIDENCE_DIR / "m5-final.png", dpi=160)


def plot_val_test(summary: pd.DataFrame) -> None:
    """Mean validation recall against mean test recall for every chosen run."""
    figure, axis = plt.subplots(figsize=(6.5, 6), facecolor=SURFACE)
    style(axis)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    low, high = 0.45, 0.85
    axis.plot([low, high], [low, high], color=BASELINE, linewidth=1, linestyle="--")
    for method, meeting in FINAL.values():
        x = summary.loc[(method, "val"), "mau_recall_mean"]
        y = summary.loc[(method, "test"), "mau_recall_mean"]
        axis.scatter(x, y, s=50, color=COLOURS[meeting], zorder=3)
        # Labels go right of the dot, except where that would hit a neighbour.
        left = method == "inpaint 1 scene"
        axis.annotate(
            method,
            (x, y),
            xytext=(-6 if left else 5, -3),
            ha="right" if left else "left",
            textcoords="offset points",
            fontsize=8,
            color=INK,
        )
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.set_xlabel("validation Mau recall (20 photos)", color=SECONDARY)
    axis.set_ylabel("test Mau recall (30 photos)", color=SECONDARY)
    axis.set_title(
        "Validation against test, mean of 5 seeds\n(dashed line: the same on both)",
        loc="left",
        color=INK,
        fontsize=11,
    )
    figure.tight_layout()
    figure.savefig(EVIDENCE_DIR / "m5-val-vs-test.png", dpi=160)


def main() -> None:
    seeds = load()
    order = [method for method, _ in FINAL.values()]
    summary = seeds.groupby(["method", "split"]).agg(
        mau_recall_mean=("mau_recall", "mean"),
        mau_recall_sd=("mau_recall", "std"),
        mau_recall_min=("mau_recall", "min"),
        mau_recall_max=("mau_recall", "max"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"),
        bengal_recall_mean=("bengal_recall", "mean"),
    )
    ranks = pd.DataFrame(
        {
            split: summary.xs(split, level="split")["mau_recall_mean"]
            .rank(ascending=False, method="min")
            .astype(int)
            for split in ("val", "test")
        }
    ).loc[order]
    gaps = differences(seeds)
    cost = costs().loc[order]

    summary.to_csv(EVIDENCE_DIR / "m5-summary.csv")
    seeds.to_csv(EVIDENCE_DIR / "m5-seeds.csv", index=False)
    gaps.to_csv(EVIDENCE_DIR / "m5-differences.csv", index=False)
    ranks.to_csv(EVIDENCE_DIR / "m5-ranks.csv")
    cost.to_csv(EVIDENCE_DIR / "m5-costs.csv")
    plot_final(seeds, gaps)
    plot_val_test(summary)

    pd.set_option("display.width", 220, "display.max_columns", 40)
    pd.set_option("display.float_format", "{:.3f}".format)
    test = summary.xs("test", level="split").loc[order]
    val = summary.xs("val", level="split").loc[order]
    sections = [
        ("test summary", test),
        ("validation summary", val),
        ("rank by Mau recall (1 = best)", ranks),
        ("differences from the baselines on test", gaps),
        ("costs", cost),
    ]
    for title, table in sections:
        print(f"\n## {title}\n{table.to_string()}")


if __name__ == "__main__":
    main()
