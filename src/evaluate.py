# evaluate.py
# One fair comparison of the baselines and all pipelines, plus the failure analysis
#
#   python src/evaluate.py --split dev     # 700 images, classical pipelines only
#   python src/evaluate.py --split val     # 140 images, all pipelines
#   python src/evaluate.py --split test    # 300 images, all pipelines, run ONCE at the end
#   python src/evaluate.py --split external   # second dataset (CVC-ClinicDB), 612 images
#
# D and F learned from most development images, so they are only evaluated on val / test.
# The second dataset was never used to choose anything; it shows whether the pipelines
# work on images from another hospital and camera.
# Every pipeline gets the same images, ground truth and metrics, and runs on the CPU.
# Tables and figures are saved in experiments/<split>/


import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import plots
from src.config import SETTINGS, project_path, save_final_config
from src.data import (
    get_external_pairs,
    load_ground_truth,
    load_image,
    split_dev_test,
    split_train_val,
)
from src.experiment_log import save_csv
from src.metrics import count_error, segmentation_scores
from src.morphology import decide, measure_objects
from src.pipeline import BASELINES, CLASSICAL_PIPELINES, PIPELINES
from src.utils import to_grayscale

METRICS = ("iou", "dice", "precision", "recall")

# Stage of A, B and C that most likely causes each failure category
FAILURE_STAGE = {
    "missed_polyp": "segmentation",
    "small_polyp": "segmentation (polyp too small for one threshold)",
    "uneven_illumination": "enhancement",
    "low_contrast": "enhancement",
    "over_segmentation": "segmentation (threshold)",
    "fragmented_mask": "morphology",
    "wrong_boundary": "segmentation",
}
# D and F have one stage that decides every pixel, so it is responsible for all failures
MODEL_STAGE = {"pipeline_d": "classification", "pipeline_f": "unet"}


# Evaluation


def evaluate_pipeline(name, function, pairs):
    """Run one pipeline on every image; return one row of results per image."""
    function(load_image(pairs[0][0]))       # load the model before timing starts
    rows = []
    for image_path, mask_path in pairs:
        result = function(load_image(image_path))
        truth = load_ground_truth(mask_path)
        predicted, actual = measure_objects(result["mask"]), measure_objects(truth)
        rows.append({
            "pipeline": name,
            "image": image_path.stem,
            **segmentation_scores(result["mask"], truth),
            "time_ms": sum(result["times_ms"].values()),
            "count": predicted["count"],
            "true_count": actual["count"],
            "count_error": count_error(predicted["count"], actual["count"]),
            "area_px": predicted["total_area_px"],
            "true_area_px": actual["total_area_px"],
            "bbox": predicted["bbox"],
            "decision": decide(predicted),
        })
    return rows


def bootstrap_interval(values):
    """95 % bootstrap confidence interval of the mean."""
    settings = SETTINGS["evaluation"]
    values = np.asarray(values)
    rng = np.random.default_rng(settings["bootstrap_seed"])
    index = rng.integers(0, len(values), (settings["bootstrap_repeats"], len(values)))
    low, high = np.percentile(values[index].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def summarize(rows):
    """Return the summary row of one pipeline from its per-image rows."""
    ious = [row["iou"] for row in rows]
    best, worst = rows[int(np.argmax(ious))], rows[int(np.argmin(ious))]
    low, high = bootstrap_interval(ious)
    return {
        "pipeline": rows[0]["pipeline"],
        "images": len(rows),
        **{f"{key}_mean": float(np.mean([row[key] for row in rows])) for key in METRICS},
        "iou_std": float(np.std(ious)),
        "iou_ci_low": low,
        "iou_ci_high": high,
        "time_ms_mean": float(np.mean([row["time_ms"] for row in rows])),
        "count_error_mean": float(np.mean([row["count_error"] for row in rows])),
        "best_image": best["image"],
        "best_iou": best["iou"],
        "worst_image": worst["image"],
        "worst_iou": worst["iou"],
    }


def markdown_table(summaries):
    """Format the summary as a Markdown table for the README and the report."""
    lines = [
        "| Pipeline | IoU (mean ± std) | 95% CI of mean IoU | Dice | Precision | Recall "
        "| Time (ms/image) |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        lines.append(
            f"| {plots.LABELS[s['pipeline']]} | {s['iou_mean']:.3f} ± {s['iou_std']:.3f} "
            f"| {s['iou_ci_low']:.3f} to {s['iou_ci_high']:.3f} | {s['dice_mean']:.3f} "
            f"| {s['precision_mean']:.3f} | {s['recall_mean']:.3f} "
            f"| {s['time_ms_mean']:.1f} |"
        )
    return "\n".join(lines) + "\n"


# Failure analysis


def classify_failure(image, row):
    """Return the failure category of one bad result; the first matching rule wins."""
    rules = SETTINGS["evaluation"]["failure_rules"]
    gray = to_grayscale(image).astype(np.float64)
    low, high = np.percentile(gray, [5, 95])
    half_h, half_w = gray.shape[0] // 2, gray.shape[1] // 2
    quarters = [
        part.mean() for half in (gray[:half_h], gray[half_h:])
        for part in (half[:, :half_w], half[:, half_w:])
    ]
    area, true_area = row["area_px"], row["true_area_px"]
    if area < rules["missed_area_ratio"] * true_area:
        return "missed_polyp"
    if true_area < rules["small_polyp_fraction"] * gray.size:
        return "small_polyp"
    if max(quarters) - min(quarters) >= rules["illumination_spread"]:
        return "uneven_illumination"
    if high - low < rules["contrast_span"]:
        return "low_contrast"
    if area > rules["over_segmentation_ratio"] * true_area:
        return "over_segmentation"
    if row["count"] >= rules["fragment_count"]:
        return "fragmented_mask"
    return "wrong_boundary"


def analyze_failures(rows, pairs):
    """Classify the worst images (lowest IoU) of one pipeline."""
    paths = {image_path.stem: image_path for image_path, _ in pairs}
    worst = sorted(rows, key=lambda row: row["iou"])
    cases = []
    for row in worst[:SETTINGS["evaluation"]["worst_images"]]:
        category = classify_failure(load_image(paths[row["image"]]), row)
        cases.append({
            **{key: row[key] for key in (
                "pipeline", "image", "iou", "precision", "recall", "area_px",
                "true_area_px", "count",
            )},
            "category": category,
            "stage": MODEL_STAGE.get(row["pipeline"], FAILURE_STAGE[category]),
        })
    return cases


# Command line


def main():
    """Evaluate the pipelines on one split and save tables and figures."""
    parser = argparse.ArgumentParser(description="Compare all pipelines")
    parser.add_argument(
        "--split", choices=["dev", "val", "test", "external"], default="val"
    )
    parser.add_argument(
        "--select-final", action="store_true",
        help="save the best pipeline of this split (dev or val) as configs/final.json",
    )
    args = parser.parse_args()
    if args.select_final and args.split in ("test", "external"):
        parser.error("The final pipeline is selected on dev or val only")

    if args.split == "dev":
        pairs, pipelines = split_dev_test()[0], CLASSICAL_PIPELINES
    else:
        from src import unet

        unet.tf.config.set_visible_devices([], "GPU")
        pairs = {
            "val": lambda: split_train_val()[1],
            "test": lambda: split_dev_test()[1],
            "external": get_external_pairs,
        }[args.split]()
        pipelines = PIPELINES

    output = project_path("experiments") / args.split
    print(f"Split: {args.split} | images: {len(pairs)}")
    results, summaries, cases = {}, [], []
    for name, function in {**BASELINES, **pipelines}.items():
        results[name] = evaluate_pipeline(name, function, pairs)
        summaries.append(summarize(results[name]))
        if name in pipelines:
            cases += analyze_failures(results[name], pairs)
        s = summaries[-1]
        print(f"{plots.LABELS[name]:<24} IoU {s['iou_mean']:.4f} | Dice "
              f"{s['dice_mean']:.4f} | P {s['precision_mean']:.4f} | R "
              f"{s['recall_mean']:.4f} | {s['time_ms_mean']:.1f} ms", flush=True)

    save_csv(summaries, output / "summary.csv")
    save_csv([row for rows in results.values() for row in rows], output / "per_image.csv")
    save_csv(cases, output / "worst_cases.csv")
    (output / "summary.md").write_text(markdown_table(summaries), encoding="utf-8")
    plots.plot_metrics(summaries, output / "metrics.png")
    plots.plot_iou_distribution(results, output / "iou_distribution.png")
    plots.plot_times(summaries, output / "time.png")
    plots.plot_failures(cases, output / "failures.png")
    plots.plot_examples(pairs, results, pipelines, output / "examples.png")
    print(f"Tables and figures saved in {output}")

    if args.select_final:
        best = max(
            (s for s in summaries if s["pipeline"] in pipelines),
            key=lambda s: s["iou_mean"],
        )
        save_final_config(best["pipeline"], {
            "selected_on": args.split, "images": best["images"],
            "iou_mean": round(best["iou_mean"], 4),
        })
        print(f"Final pipeline: {best['pipeline']} -> configs/final.json")


if __name__ == "__main__":
    main()
