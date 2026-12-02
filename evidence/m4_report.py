"""Tables and plots of Meeting 4, from the files that the runs saved.

uv run python evidence/m4_report.py val
uv run python evidence/m4_report.py test
uv run python evidence/m4_report.py sheet   # one training photo through every pool
uv run python evidence/m4_report.py all     # every image of every pool, for counting
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw

from synthdata.config import CLASSES, EVIDENCE_DIR, RUNS_DIR, TARGET, TARGET_INDEX
from synthdata.inputs import background_mask, overlay, source_photo
from synthdata.pools import POOLS_DIR

OUTPAINT_SCALES = [1.25, 1.5, 2.0]
EARLIER = {
    "m1-real": "real",
    "m1-oversample": "oversample",
    "m1-augment": "augment",
    "m2-base": "t2i base",
    "m3-strength-0.7": "img2img 0.7",
    "m3-ip-0.3": "ip 0.3",
}
POOL_NAMES = {
    "m4-background-one": "inpaint 1 scene",
    "m4-backgrounds": "inpaint 3 scenes",
    **{f"m4-outpaint-{s}": f"outpaint {s}" for s in OUTPAINT_SCALES},
}
VAL_RUNS = {**EARLIER, **POOL_NAMES}
# The run of each mode chosen on validation, written down before testing.
CHOSEN = {
    "m4-background-one": "inpaint 1 scene",
    "m4-outpaint-1.25": "outpaint 1.25",
}
TEST_RUNS = {**EARLIER, **CHOSEN}
REFERENCE = "t2i base"
POOLS = list(POOL_NAMES)
INK, SECONDARY, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
REFERENCE_COLOUR, OTHER_COLOUR = "#eb6834", "#898781"
EARLIER_COLOUR, INPAINT_COLOUR, OUTPAINT_COLOUR = "#2a78d6", "#a63d9f", "#1f9e74"
OTHERS = [breed for breed in CLASSES if breed != TARGET]
# Horizontal lines on the outpainting plot: inpainting and earlier methods.
REFERENCE_LINES = [
    ("inpaint 3 scenes", INPAINT_COLOUR, "-"),
    ("inpaint 1 scene", INPAINT_COLOUR, "--"),
    ("t2i base", REFERENCE_COLOUR, "--"),
    ("oversample", REFERENCE_COLOUR, ":"),
    ("real", OTHER_COLOUR, ":"),
]
# Training photos for the side-by-side sheet (each pool's first image from it).
SHEET_SOURCES = [
    "Egyptian_Mau_117",
    "Egyptian_Mau_134",
    "Egyptian_Mau_124",
    "Egyptian_Mau_192",
    "Egyptian_Mau_104",
    "Egyptian_Mau_160",
]


def colour(method: str) -> str:
    if method == REFERENCE:
        return REFERENCE_COLOUR
    if method.startswith("inpaint"):
        return INPAINT_COLOUR
    if method.startswith("outpaint"):
        return OUTPAINT_COLOUR
    if method in ("img2img 0.7", "ip 0.3"):
        return EARLIER_COLOUR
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
            table = pd.read_csv(folder / predictions_name)
            others = table[table["breed"] != TARGET]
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
                    # Shortcut check: how much Mau the model sees in other breeds.
                    "p_mau_others": others["p_egyptian_mau"].mean(),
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
            predictions.append(table.assign(method=method, seed=seed))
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
    """One dot per seed for every run, as in Meetings 2 and 3."""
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
        f"Meeting 4 on the {name} photos: one dot per seed, black bar = mean, "
        f"dashed line = {REFERENCE} mean",
        x=0.01,
        ha="left",
        color=SECONDARY,
        fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(EVIDENCE_DIR / f"m4-{split}-results.png", dpi=160)


def plot_outpaint(seeds: pd.DataFrame) -> None:
    """Each metric against the outpainting scale, with the other methods as lines."""
    metrics = [("mau_recall", "Egyptian Mau recall"), ("macro_f1", "Macro-F1")]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE)
    for axis, (metric, title) in zip(axes, metrics, strict=True):
        style(axis)
        means = []
        for scale in OUTPAINT_SCALES:
            points = seeds.loc[seeds["method"] == f"outpaint {scale}", metric]
            axis.scatter(
                [scale] * len(points),
                points,
                s=28,
                color=OUTPAINT_COLOUR,
                alpha=0.45,
                edgecolors="none",
                zorder=2,
            )
            means.append(points.mean())
        axis.plot(
            OUTPAINT_SCALES,
            means,
            color=OUTPAINT_COLOUR,
            linewidth=2,
            marker="o",
            zorder=3,
        )
        for scale, mean in zip(OUTPAINT_SCALES, means, strict=True):
            axis.annotate(
                f"{mean:.3f}",
                (scale, mean),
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
        axis.set_xticks(OUTPAINT_SCALES)
        axis.set_title(f"{title} vs outpaint scale", loc="left", color=INK, fontsize=11)
    figure.suptitle(
        "Meeting 4 on the validation photos: faint dots = seeds, line = mean",
        x=0.01,
        ha="left",
        color=SECONDARY,
        fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(EVIDENCE_DIR / "m4-val-outpaint.png", dpi=160)


def manifest(pool: str) -> list[dict]:
    return [json.loads(line) for line in (POOLS_DIR / pool / "manifest.jsonl").open()]


def tile(pool: str, record: dict) -> Image.Image:
    path = POOLS_DIR / pool / record["file"]
    if record["status"] != "ok" or not path.exists():
        return Image.new("RGB", (64, 64), "black")
    return Image.open(path).convert("RGB")


def sheet() -> None:
    """Each training photo with its mask, then its first image in every pool."""
    size, label = 170, 22
    columns = ["mask (red)", *POOL_NAMES.values()]
    records = {pool: manifest(pool) for pool in POOLS}
    image = Image.new(
        "RGB", (size * len(columns), (size + label) * len(SHEET_SOURCES)), "white"
    )
    draw = ImageDraw.Draw(image)
    for row, source in enumerate(SHEET_SOURCES):
        top = row * (size + label)
        photo = source_photo(source)
        tiles = [overlay(photo, background_mask(source))]
        captions = [source]
        for pool, name in POOL_NAMES.items():
            record = next(r for r in records[pool] if r["source"] == source)
            tiles.append(tile(pool, record))
            captions.append(f"{name}, {record['sample_id'][-4:]}")
        for column, (picture, caption) in enumerate(zip(tiles, captions, strict=True)):
            draw.text((column * size + 4, top + 5), caption, fill=INK)
            image.paste(picture.resize((size, size)), (column * size, top + label))
    image.save(EVIDENCE_DIR / "m4-pools-same-photos.jpg", quality=88)


def all_images() -> None:
    """Every image of every pool, numbered, to count the failure types."""
    size, per_row = 110, 11
    for pool in POOLS:
        records = manifest(pool)
        rows = -(-len(records) // per_row)
        image = Image.new("RGB", (size * per_row, size * rows), "white")
        draw = ImageDraw.Draw(image)
        for index, record in enumerate(records):
            box = ((index % per_row) * size, (index // per_row) * size)
            image.paste(tile(pool, record).resize((size, size)), box)
            draw.rectangle([box[0], box[1], box[0] + 26, box[1] + 12], fill="white")
            draw.text((box[0] + 2, box[1]), record["sample_id"][-4:], fill=INK)
        image.save(EVIDENCE_DIR / f"m4-all-{pool.removeprefix('m4-')}.jpg", quality=85)


def main() -> None:
    split = sys.argv[1]
    if split == "sheet":
        sheet()
        return
    if split == "all":
        all_images()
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
            p_mau_others=("p_mau_others", "mean"),
        )
        .loc[order]
    )
    pairs = [(method, REFERENCE) for method in order if method != REFERENCE]
    pairs += [
        (method, "oversample")
        for method in order
        if method.startswith(("inpaint", "outpaint"))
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
    mau = predictions[predictions["breed"] == TARGET]
    photos = mau.pivot_table(
        index="image", columns="method", values="right", aggfunc="sum"
    )[order]
    photos = photos.sort_values(order[::-1])
    # Other breeds' photos that any run calls Egyptian Mau, out of 5 seeds.
    others = predictions[predictions["breed"] != TARGET]
    false = others.pivot_table(
        index=["image", "breed"], columns="method", values="right", aggfunc="sum"
    )[order]
    false = false[false.sum(axis=1) > 0].sort_values(order[::-1], ascending=False)

    summary.to_csv(EVIDENCE_DIR / f"m4-{split}-summary.csv")
    seeds.to_csv(EVIDENCE_DIR / f"m4-{split}-seeds.csv", index=False)
    differences.to_csv(EVIDENCE_DIR / f"m4-{split}-differences.csv", index=False)
    breeds.to_csv(EVIDENCE_DIR / f"m4-{split}-breed-recall.csv")
    photos.to_csv(EVIDENCE_DIR / f"m4-{split}-mau-photos.csv")
    false.to_csv(EVIDENCE_DIR / f"m4-{split}-false-mau.csv")
    plot(seeds, order, split)
    if split == "val":
        plot_outpaint(seeds)

    pd.set_option("display.width", 240, "display.max_columns", 40)
    pd.set_option("display.float_format", "{:.3f}".format)
    sections = [
        ("per seed", wide),
        ("summary", summary),
        ("paired differences", differences),
        ("recall per breed", breeds),
        ("Mau photos predicted as (mean per seed)", mau_called),
        ("photos of each breed predicted as Mau", called_mau),
        ("right predictions per Mau photo, out of 5 per method", photos),
        ("other breeds' photos called Mau, out of 5 per method", false),
    ]
    for title, table in sections:
        print(f"\n## {title}\n{table.to_string()}")


if __name__ == "__main__":
    main()
