"""Tables and plots of Meeting 3, from the files that the runs saved.

uv run python evidence/m3_report.py val
uv run python evidence/m3_report.py test
uv run python evidence/m3_report.py sheet   # one source photo through every pool
uv run python evidence/m3_report.py examples   # how close the images should be
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw

from synthdata.config import CLASSES, EVIDENCE_DIR, RUNS_DIR, TARGET, TARGET_INDEX
from synthdata.inputs import source_photo
from synthdata.pools import POOLS_DIR

STRENGTHS = [0.3, 0.5, 0.7, 0.9]
SCALES = [0.3, 0.5, 0.7, 1.0]
VAL_RUNS = {
    "m1-real": "real",
    "m1-oversample": "oversample",
    "m1-augment": "augment",
    "m2-base": "t2i base",
    **{f"m3-strength-{s}": f"img2img {s}" for s in STRENGTHS},
    **{f"m3-ip-{s}": f"ip {s}" for s in SCALES},
}
# The run of each mode chosen on validation, written down before testing.
CHOSEN = {"m3-strength-0.7": "img2img 0.7", "m3-ip-0.3": "ip 0.3"}
TEST_RUNS = {
    "m1-real": "real",
    "m1-oversample": "oversample",
    "m1-augment": "augment",
    "m2-base": "t2i base",
    **CHOSEN,
}
REFERENCE = "t2i base"
POOLS = [run for run in VAL_RUNS if run.startswith("m3-")]
INK, SECONDARY, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
REFERENCE_COLOUR, IMG2IMG_COLOUR, IP_COLOUR = "#eb6834", "#2a78d6", "#1f9e74"
OTHER_COLOUR = "#898781"
OTHERS = [breed for breed in CLASSES if breed != TARGET]
# Horizontal lines on the sweep plots: the Meeting 2 pool and the baselines.
REFERENCE_LINES = [
    ("t2i base", REFERENCE_COLOUR, "--"),
    ("oversample", REFERENCE_COLOUR, ":"),
    ("augment", OTHER_COLOUR, "-."),
    ("real", OTHER_COLOUR, ":"),
]
# Samples for the "how close" sheet: a copied signature (5), a new pose that
# keeps the coat colours (1, 12), and a failure at 0.7 (14).
EXAMPLE_SAMPLES = [5, 1, 12, 14]
EXAMPLE_POOLS = {
    "m3-strength-0.3": "img2img 0.3",
    "m3-strength-0.7": "img2img 0.7",
    "m3-strength-0.9": "img2img 0.9",
    "m3-ip-0.3": "IP-Adapter 0.3",
}
# Validation photos whose result depends on how close the images are.
EXAMPLE_VAL_PHOTOS = ["Egyptian_Mau_15", "Egyptian_Mau_171"]


def colour(method: str) -> str:
    if method == REFERENCE:
        return REFERENCE_COLOUR
    if method.startswith("img2img"):
        return IMG2IMG_COLOUR
    if method.startswith("ip"):
        return IP_COLOUR
    return OTHER_COLOUR


def load(split: str, runs: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    results_name = "results.json" if split == "val" else "test-results.json"
    metrics_name = "metrics.json" if split == "val" else "test-metrics.json"
    predictions_name = "predictions.csv" if split == "val" else "test-predictions.csv"
    seeds, confusions, predictions = [], [], []
    for run, method in runs.items():
        results = json.loads((RUNS_DIR / run / results_name).read_text())
        for entry in results["seeds"]:
            seed = entry["seed"]
            folder = RUNS_DIR / run / f"seed-{seed}"
            matrix = json.loads((folder / metrics_name).read_text())["confusion"]
            added_to_mau = sum(
                row[TARGET_INDEX]
                for index, row in enumerate(matrix)
                if index != TARGET_INDEX
            )
            found = matrix[TARGET_INDEX][TARGET_INDEX]
            seeds.append(
                {
                    "method": method,
                    "seed": seed,
                    "mau_recall": entry["egyptian_mau_recall"],
                    "macro_f1": entry["macro_f1"],
                    "accuracy": entry["accuracy"],
                    "other_recall": sum(entry["recall"][b] for b in OTHERS) / 7,
                    "bengal_recall": entry["recall"]["Bengal"],
                    "mau_precision": found / (found + added_to_mau),
                    "false_mau": added_to_mau,
                }
            )
            for index, breed in enumerate(CLASSES):
                confusions.append(
                    {
                        "method": method,
                        "seed": seed,
                        "breed": breed,
                        "mau_called": matrix[TARGET_INDEX][index],
                        "called_mau": matrix[index][TARGET_INDEX],
                        "recall": entry["recall"][breed],
                    }
                )
            table = pd.read_csv(folder / predictions_name)
            table = table[table["breed"] == TARGET].assign(method=method, seed=seed)
            predictions.append(table)
    return pd.DataFrame(seeds), pd.DataFrame(confusions), pd.concat(predictions)


def paired_differences(
    seeds: pd.DataFrame, pairs: list[tuple[str, str]]
) -> pd.DataFrame:
    rows = []
    for first, second in pairs:
        for metric in ("mau_recall", "macro_f1", "other_recall", "bengal_recall"):
            a = seeds[seeds["method"] == first].set_index("seed")[metric]
            b = seeds[seeds["method"] == second].set_index("seed")[metric]
            difference = (a - b).round(6)
            rows.append(
                {
                    "comparison": f"{first} - {second}",
                    "metric": metric,
                    "mean": difference.mean(),
                    "min": difference.min(),
                    "max": difference.max(),
                    "seeds_up": int((difference > 0).sum()),
                    "seeds_tied": int((difference == 0).sum()),
                    "seeds_down": int((difference < 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def style(axis) -> None:
    axis.set_facecolor(SURFACE)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(axis="y", colors=MUTED, length=0)
    axis.tick_params(axis="x", colors=SECONDARY, length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(BASELINE)


def plot(seeds: pd.DataFrame, methods: list[str], split: str) -> None:
    """One dot per seed for every run, as in Meeting 2."""
    panels = [
        ("mau_recall", "Egyptian Mau recall"),
        ("macro_f1", "Macro-F1"),
        ("bengal_recall", "Bengal recall"),
    ]
    width = max(12, 2.2 * len(methods) * 1.5)
    figure, axes = plt.subplots(1, 3, figsize=(width, 4.8), facecolor=SURFACE)
    for axis, (metric, title) in zip(axes, panels, strict=True):
        style(axis)
        for seed, group in seeds.groupby("seed"):
            shift = (seed - 2) * 0.05
            group = group.set_index("method").loc[methods]
            x = [index + shift for index in range(len(methods))]
            axis.scatter(
                x,
                group[metric],
                s=40,
                c=[colour(method) for method in methods],
                edgecolors=SURFACE,
                linewidths=1.5,
                zorder=2,
            )
        reference = seeds.loc[seeds["method"] == REFERENCE, metric].mean()
        axis.axhline(reference, color=REFERENCE_COLOUR, linewidth=1, linestyle="--")
        for index, method in enumerate(methods):
            mean = seeds.loc[seeds["method"] == method, metric].mean()
            axis.hlines(
                mean, index - 0.22, index + 0.22, color=INK, linewidth=2, zorder=3
            )
            axis.annotate(
                f"{mean:.3f}",
                (index, mean),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=INK,
            )
        axis.set_xticks(range(len(methods)), methods, rotation=30, ha="right")
        axis.set_xlim(-0.5, len(methods) - 0.5)
        axis.set_title(title, loc="left", color=INK, fontsize=12)
    name = "validation" if split == "val" else "test"
    figure.suptitle(
        f"Meeting 3 on the {name} photos: one dot per seed, black bar = mean, "
        f"dashed line = {REFERENCE} mean",
        x=0.01,
        ha="left",
        color=SECONDARY,
        fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(EVIDENCE_DIR / f"m3-{split}-results.png", dpi=160)


def plot_sweeps(seeds: pd.DataFrame) -> None:
    """Each metric against strength (img2img) and scale (IP-Adapter)."""
    sweeps = [
        ("img2img", "img2img strength", STRENGTHS, IMG2IMG_COLOUR),
        ("ip", "IP-Adapter scale", SCALES, IP_COLOUR),
    ]
    metrics = [("mau_recall", "Egyptian Mau recall"), ("macro_f1", "Macro-F1")]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.5), facecolor=SURFACE)
    for column, (prefix, label, values, line_colour) in enumerate(sweeps):
        for row, (metric, title) in enumerate(metrics):
            axis = axes[row][column]
            style(axis)
            means = []
            for value in values:
                points = seeds.loc[seeds["method"] == f"{prefix} {value}", metric]
                axis.scatter(
                    [value] * len(points),
                    points,
                    s=28,
                    color=line_colour,
                    alpha=0.45,
                    edgecolors="none",
                    zorder=2,
                )
                means.append(points.mean())
            axis.plot(
                values, means, color=line_colour, linewidth=2, marker="o", zorder=3
            )
            for value, mean in zip(values, means, strict=True):
                axis.annotate(
                    f"{mean:.3f}",
                    (value, mean),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=INK,
                )
            for method, reference_colour, line_style in REFERENCE_LINES:
                level = seeds.loc[seeds["method"] == method, metric].mean()
                axis.axhline(
                    level, color=reference_colour, linewidth=1, linestyle=line_style
                )
                axis.annotate(
                    f"{method} {level:.3f}",
                    (1, level),
                    xycoords=("axes fraction", "data"),
                    xytext=(-2, 3),
                    textcoords="offset points",
                    ha="right",
                    fontsize=8,
                    color=reference_colour,
                )
            axis.set_xticks(values)
            axis.set_title(f"{title} vs {label}", loc="left", color=INK, fontsize=11)
    figure.suptitle(
        "Meeting 3 on the validation photos: faint dots = seeds, line = mean",
        x=0.01,
        ha="left",
        color=SECONDARY,
        fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(EVIDENCE_DIR / "m3-val-sweeps.png", dpi=160)


def sheet() -> None:
    """The same samples in every pool: a source photo, then one row per pool."""
    samples = [0, 1, 2, 3, 4, 7, 9, 12]
    size, label = 160, 22
    rows = ["source", *POOLS]
    image = Image.new(
        "RGB", (label * 6 + size * len(samples), size * len(rows) + label), "white"
    )
    draw = ImageDraw.Draw(image)
    left = label * 6
    for column, sample in enumerate(samples):
        draw.text((left + column * size + 4, 4), f"sample {sample:04d}", fill=INK)
    manifests = {
        pool: {
            int(r["sample_id"].rsplit("-", 1)[1]): r
            for r in map(json.loads, (POOLS_DIR / pool / "manifest.jsonl").open())
        }
        for pool in POOLS
    }
    for row, pool in enumerate(rows):
        top = label + row * size
        draw.text((4, top + size // 2), pool.removeprefix("m3-"), fill=INK)
        for column, sample in enumerate(samples):
            box = (left + column * size, top)
            if pool == "source":
                source = manifests[POOLS[0]][sample]["source"]
                tile = source_photo(source)
            else:
                record = manifests[pool][sample]
                path = POOLS_DIR / pool / record["file"]
                tile = Image.open(path).convert("RGB") if path.exists() else None
            if tile is not None:
                image.paste(tile.resize((size, size)), box)
            if pool != "source" and manifests[pool][sample]["status"] != "ok":
                draw.rectangle(
                    [box[0], box[1], box[0] + size - 1, box[1] + size - 1],
                    outline="red",
                    width=4,
                )
    image.save(EVIDENCE_DIR / "m3-pools-same-samples.jpg", quality=88)


def examples() -> None:
    """Near copies against new poses, then two validation photos they affect."""
    size, label = 200, 24
    columns = ["training photo", *EXAMPLE_POOLS.values()]
    rows = len(EXAMPLE_SAMPLES) + 1
    image = Image.new("RGB", (size * len(columns), (size + label) * rows), "white")
    draw = ImageDraw.Draw(image)
    for row, sample in enumerate(EXAMPLE_SAMPLES):
        top = row * (size + label)
        records = {
            pool: next(
                r
                for r in map(json.loads, (POOLS_DIR / pool / "manifest.jsonl").open())
                if r["sample_id"] == f"{pool}-{sample:04d}"
            )
            for pool in EXAMPLE_POOLS
        }
        source = next(iter(records.values()))["source"]
        tiles = [source_photo(source)] + [
            Image.open(POOLS_DIR / pool / record["file"]).convert("RGB")
            for pool, record in records.items()
        ]
        captions = [source] + [
            f"{name}, {sample:04d}" for name in EXAMPLE_POOLS.values()
        ]
        for column, (tile, caption) in enumerate(zip(tiles, captions, strict=True)):
            draw.text((column * size + 4, top + 5), caption, fill=INK)
            image.paste(tile.resize((size, size)), (column * size, top + label))
    top = len(EXAMPLE_SAMPLES) * (size + label)
    draw.text((4, top + 5), "validation photos:", fill=INK)
    for column, photo in enumerate(EXAMPLE_VAL_PHOTOS, start=1):
        draw.text((column * size + 4, top + 5), photo, fill=INK)
        image.paste(
            source_photo(photo).resize((size, size)), (column * size, top + label)
        )
    image.save(EVIDENCE_DIR / "m3-how-close.jpg", quality=88)


def main() -> None:
    split = sys.argv[1]
    if split == "sheet":
        sheet()
        return
    if split == "examples":
        examples()
        return
    runs = VAL_RUNS if split == "val" else TEST_RUNS
    order = list(runs.values())
    seeds, confusions, predictions = load(split, runs)

    wide = seeds.pivot(index="seed", columns="method")[["mau_recall", "macro_f1"]]
    summary = (
        seeds.groupby("method")
        .agg(
            mau_recall=("mau_recall", "mean"),
            mau_recall_sd=("mau_recall", "std"),
            macro_f1=("macro_f1", "mean"),
            macro_f1_sd=("macro_f1", "std"),
            accuracy=("accuracy", "mean"),
            other_recall=("other_recall", "mean"),
            bengal_recall=("bengal_recall", "mean"),
            mau_precision=("mau_precision", "mean"),
            false_mau=("false_mau", "mean"),
        )
        .loc[order]
    )
    pairs = [(method, REFERENCE) for method in order if method != REFERENCE]
    pairs += [
        (method, "oversample") for method in order if method.startswith(("img", "ip"))
    ]
    differences = paired_differences(seeds, pairs)
    breeds = confusions.pivot_table(
        index="breed", columns="method", values="recall", aggfunc="mean"
    )[order].loc[CLASSES]
    mau_called = confusions.pivot_table(
        index="breed", columns="method", values="mau_called", aggfunc="mean"
    )[order].loc[CLASSES]
    called_mau = confusions.pivot_table(
        index="breed", columns="method", values="called_mau", aggfunc="mean"
    )[order].loc[CLASSES]
    predictions["right"] = predictions["predicted"] == TARGET
    photos = predictions.pivot_table(
        index="image", columns="method", values="right", aggfunc="sum"
    )[order]
    photos = photos.sort_values(order[::-1])

    summary.to_csv(EVIDENCE_DIR / f"m3-{split}-summary.csv")
    seeds.to_csv(EVIDENCE_DIR / f"m3-{split}-seeds.csv", index=False)
    differences.to_csv(EVIDENCE_DIR / f"m3-{split}-differences.csv", index=False)
    breeds.to_csv(EVIDENCE_DIR / f"m3-{split}-breed-recall.csv")
    photos.to_csv(EVIDENCE_DIR / f"m3-{split}-mau-photos.csv")
    plot(seeds, order, split)
    if split == "val":
        plot_sweeps(seeds)

    pd.set_option("display.width", 220, "display.max_columns", 40)
    pd.set_option("display.float_format", "{:.3f}".format)
    sections = [
        ("per seed", wide),
        ("summary", summary),
        ("paired differences", differences),
        ("recall per breed", breeds),
        ("Mau photos predicted as (mean per seed)", mau_called),
        ("photos of each breed predicted as Mau", called_mau),
        ("right predictions per Mau photo, out of 5 per method", photos),
    ]
    for title, table in sections:
        print(f"\n## {title}\n{table.to_string()}")


if __name__ == "__main__":
    main()
