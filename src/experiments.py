# experiments.py
# Parameter studies, ablation studies, noise robustness and the restoration (PSNR) study
#
#   python src/experiments.py --author "Salah Saber" --study kernel
#   python src/experiments.py --author "Salah Saber" --study all
#
# Every study is defined in configs/experiments.json and uses the DEVELOPMENT set only;
# the studies of the final pipeline (final_noise, object_choice) use its validation
# part, because D and F learned from the rest of it.
# Each run is one row of experiments/experiment_log.csv; the restoration study writes
# experiments/restoration.csv


import argparse
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import restoration
from src.config import CONFIG_DIR, SETTINGS, project_path, read_json
from src.data import (
    add_gaussian_noise,
    degrade_image,
    load_ground_truth,
    load_image,
    split_dev_test,
    split_train_val,
)
from src.enhancement import gaussian_smoothing
from src.experiment_log import log_experiment, save_csv
from src.frequency import apply_frequency_filter
from src.metrics import calculate_iou, calculate_mse, calculate_psnr
from src.pipeline import PIPELINES

STUDIES = read_json(CONFIG_DIR / "experiments.json")
REFERENCE = STUDIES["reference"]


# Studies of the reference pipeline: one factor changes, everything else stays fixed


def mean_iou(data, changes, sigma=None, seed=0, pipeline=REFERENCE):
    """
    Run a pipeline (the reference by default) with some changed parameters on all
    images, optionally after adding Gaussian noise. Returns (mean IoU, seconds).
    """
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    ious = []
    for image, truth in data:
        if sigma is not None:
            image = add_gaussian_noise(image, rng, sigma)
        ious.append(calculate_iou(PIPELINES[pipeline](image, changes)["mask"], truth))
    return float(np.mean(ious)), time.perf_counter() - start


def run_parameter_study(name, data, author):
    """Try every value of one parameter."""
    study = STUDIES["parameter_studies"][name]
    print(f"\n[{name}] {study['factor']}")
    for value in study["values"]:
        changes = {study["factor"]: value, **study.get("fixed", {})}
        score, seconds = mean_iou(data, changes)
        log_experiment(
            author, REFERENCE, study["stage"], f"{study['factor']}={value}", changes, 0,
            seconds, "dev_mean_iou", score,
        )
        print(f"  {value!s:<16} IoU {score:.4f}  ({seconds:.1f} s)")


def run_ablations(data, author):
    """Answer every ablation question by comparing the reference with one change."""
    reference, seconds = mean_iou(data, {})
    log_experiment(author, REFERENCE, "all", "reference", {}, 0, seconds,
                   "dev_mean_iou", reference)
    print(f"\n[ablations] reference IoU {reference:.4f}")
    for ablation in STUDIES["ablations"]:
        question, changes = ablation["question"], ablation["changes"]
        score, seconds = mean_iou(data, changes)
        log_experiment(author, REFERENCE, ablation["stage"], f"ablation: {question}",
                       changes, 0, seconds, "dev_mean_iou", score)
        print(f"  {question:<55} IoU {score:.4f} ({score - reference:+.4f})")


def run_noise_study(data, author):
    """Gaussian noise at 3 levels x 3 seeds: mean +/- standard deviation over seeds."""
    print("\n[noise]")
    settings = STUDIES["noise_robustness"]
    for sigma in settings["sigmas"]:
        scores = []
        for seed in settings["seeds"]:
            score, seconds = mean_iou(data, {}, sigma, seed)
            log_experiment(author, REFERENCE, "all", f"gaussian noise sigma={sigma}",
                           {"noise": "gaussian", "sigma": sigma}, seed, seconds,
                           "dev_mean_iou", score)
            scores.append(score)
        print(f"  sigma {sigma:<3} IoU {np.mean(scores):.4f} +/- {np.std(scores):.4f}")


# Studies of the final pipeline: on the validation images, because D and F learned
# from the rest of the development set


def run_final_noise_study(data, author):
    """
    Noise robustness of the final pipeline (and of the reference for comparison):
    Gaussian noise at 3 levels x 3 seeds, mean +/- standard deviation over seeds.
    """
    settings = STUDIES["noise_robustness"]
    final = read_json(CONFIG_DIR / "final.json")["pipeline"]
    rows = []
    variants = [(final, {}), (REFERENCE, {})]
    if final == "pipeline_f":    # proposed fix: median filter before the U-Net
        variants.insert(1, (final, {"prefilter": True}))
    for pipeline, changes in variants:
        variant = pipeline + (" + median prefilter" if changes else "")
        print(f"\n[final_noise] {variant}")
        clean, seconds = mean_iou(data, changes, pipeline=pipeline)
        log_experiment(author, pipeline, "all", "no noise (validation)", changes, 0,
                       seconds, "val_mean_iou", clean)
        rows.append({"variant": variant, "sigma": 0, "seed": "-", "val_mean_iou": clean})
        print(f"  sigma 0   IoU {clean:.4f}")
        for sigma in settings["sigmas"]:
            scores = []
            for seed in settings["seeds"]:
                score, seconds = mean_iou(data, changes, sigma, seed, pipeline)
                log_experiment(author, pipeline, "all", f"gaussian noise sigma={sigma}",
                               {"noise": "gaussian", "sigma": sigma, **changes}, seed,
                               seconds, "val_mean_iou", score)
                rows.append({"variant": variant, "sigma": sigma, "seed": seed,
                             "val_mean_iou": score})
                scores.append(score)
            print(f"  sigma {sigma:<3} IoU {np.mean(scores):.4f} "
                  f"+/- {np.std(scores):.4f}")
    save_csv(rows, project_path("experiments") / "noise_final.csv")


def run_object_choice_study(data, author):
    """
    Failure fix of the final pipeline: keep the most confident object instead of the
    largest one (the most common failure is a large false object, e.g. in the inset).
    """
    final = read_json(CONFIG_DIR / "final.json")["pipeline"]
    print(f"\n[object_choice] {final}")
    for choice in ("largest", "confident"):
        changes = {"object_choice": choice}
        score, seconds = mean_iou(data, changes, pipeline=final)
        log_experiment(author, final, "morphology", f"failure fix: object_choice={choice}",
                       changes, 0, seconds, "val_mean_iou", score)
        print(f"  {choice:<10} IoU {score:.4f}  ({seconds:.1f} s)")


# Restoration study: MSE and PSNR per filter, noise type and noise level


def restoration_filters():
    """Return {name: function} of every spatial and frequency-domain filter compared."""
    settings = STUDIES["restoration"]
    size = settings["kernel_size"]
    filters = {
        "unprocessed": np.copy,
        "median": partial(restoration.median_filter, kernel_size=size),
        "arithmetic mean": partial(restoration.arithmetic_mean_filter, kernel_size=size),
        "gaussian": partial(gaussian_smoothing, kernel_size=size),
        "geometric mean": partial(restoration.geometric_mean_filter, kernel_size=size),
        "harmonic mean": partial(restoration.harmonic_mean_filter, kernel_size=size),
        "contraharmonic Q=1.5": partial(
            restoration.contraharmonic_mean_filter, kernel_size=size, q=1.5
        ),
        "contraharmonic Q=-1.5": partial(
            restoration.contraharmonic_mean_filter, kernel_size=size, q=-1.5
        ),
        "max": partial(restoration.max_filter, kernel_size=size),
        "min": partial(restoration.min_filter, kernel_size=size),
        "midpoint": partial(restoration.midpoint_filter, kernel_size=size),
        "alpha-trimmed d=2": partial(
            restoration.alpha_trimmed_mean_filter, kernel_size=size, d=2
        ),
    }
    for family in ("ideal", "butterworth", "gaussian"):
        for cutoff in settings["cutoffs"]:
            filters[f"{family} low-pass D0={cutoff}"] = partial(
                apply_frequency_filter, family=family, cutoff_d0=cutoff,
                order=settings["butterworth_order"],
            )
    return filters


def compare_filters(images, filters, noise_type, level):
    """Return one row per filter: MSE and PSNR, mean and std over the seeds."""
    seeds = STUDIES["restoration"]["seeds"]
    rows = []
    for name, function in filters.items():
        mse, psnr, seconds = [], [], 0.0
        for seed in seeds:
            scores = []
            for i, image in enumerate(images):
                degraded = degrade_image(image, noise_type, level, seed + i)
                start = time.perf_counter()
                restored = function(degraded)
                seconds += time.perf_counter() - start
                scores.append(
                    (calculate_mse(image, restored), calculate_psnr(image, restored))
                )
            seed_mse, seed_psnr = np.mean(scores, axis=0)
            mse.append(seed_mse)
            psnr.append(seed_psnr)
        rows.append({
            "noise_type": noise_type, "level": level, "filter": name,
            "mse_mean": float(np.mean(mse)), "mse_std": float(np.std(mse)),
            "psnr_mean": float(np.mean(psnr)), "psnr_std": float(np.std(psnr)),
            "time_ms": 1000.0 * seconds / (len(seeds) * len(images)),
            "images": len(images), "seeds": len(seeds),
        })
    return rows


def run_restoration_study(pairs):
    """Compare all filters on noisy images, and the Wiener filter on blurred images."""
    settings = STUDIES["restoration"]
    images = [load_image(image) for image, _ in pairs[:settings["images"]]]
    filters, rows = restoration_filters(), []
    print(f"\n[restoration] {len(images)} images, best filter per noise type and level")
    for noise_type in settings["noise_types"]:
        for level in settings["levels"]:
            rows += compare_filters(images, filters, noise_type, level)
            best = max(rows[-len(filters):], key=lambda row: row["psnr_mean"])
            print(f"  {noise_type:<12} {level:<7} {best['filter']:<28} "
                  f"{best['psnr_mean']:.2f} dB (unprocessed "
                  f"{rows[-len(filters)]['psnr_mean']:.2f} dB)", flush=True)
    for level, size in SETTINGS["degradation"]["blur"].items():
        wiener = partial(restoration.wiener_filter, psf=restoration.gaussian_psf(size),
                         k=settings["wiener_k"])
        rows += compare_filters(
            images, {"unprocessed": np.copy, "wiener": wiener}, "blur", level
        )
    save_csv(rows, project_path("experiments") / "restoration.csv")


def load_pairs(pairs):
    """Load (image, ground truth) arrays of a list of file pairs."""
    return [(load_image(image), load_ground_truth(mask)) for image, mask in pairs]


def main():
    """Run the chosen studies (development set; final-pipeline studies on val)."""
    dev_names = [*STUDIES["parameter_studies"], "ablations", "noise", "restoration"]
    val_names = ["final_noise", "object_choice"]
    names = [*dev_names, *val_names]
    parser = argparse.ArgumentParser(description="Run experiments on the development set")
    parser.add_argument("--author", default="Salah Saber", help="author recorded in experiment log")
    parser.add_argument("--study", nargs="+", default=["all"], choices=[*names, "all"])
    args = parser.parse_args()

    dev_pairs, _ = split_dev_test()
    selected = names if "all" in args.study else args.study
    if set(selected) & (set(dev_names) - {"restoration"}):
        data = load_pairs(dev_pairs)
        print(f"Development images: {len(data)}")
    if set(selected) & set(val_names):
        val_data = load_pairs(split_train_val()[1])
        print(f"Validation images: {len(val_data)}")
    for name in selected:
        if name == "ablations":
            run_ablations(data, args.author)
        elif name == "noise":
            run_noise_study(data, args.author)
        elif name == "restoration":
            run_restoration_study(dev_pairs)
        elif name == "final_noise":
            run_final_noise_study(val_data, args.author)
        elif name == "object_choice":
            run_object_choice_study(val_data, args.author)
        else:
            run_parameter_study(name, data, args.author)


if __name__ == "__main__":
    main()
