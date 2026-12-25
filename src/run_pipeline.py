# run_pipeline.py
# Single entry point: raw image file -> pipeline -> mask + measurement + decision
#
#   python src/run_pipeline.py image.jpg                          # final pipeline
#   python src/run_pipeline.py image.jpg --output mask.png
#   python src/run_pipeline.py image.jpg --pipeline pipeline_f    # A, B, C, D or F
#   python src/run_pipeline.py folder --limit 5                   # first 5 images (0 = all)
#   python src/run_pipeline.py                                    # first dataset image


import argparse
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_final_config, project_path
from src.data import IMAGE_EXTENSIONS, load_image, resize_image, resize_mask
from src.morphology import decide, measure_objects
from src.pipeline import PIPELINES


def process_image(raw, name=None):
    """
    Run the final pipeline (configs/final.json), or the named one, on a raw RGB uint8
    image of any size.

    Steps: resize to IMAGE_SIZE -> pipeline -> resize the mask back to the original
    size -> measure the objects -> decision.
    """
    config = None
    if name is None:
        name, config = load_final_config()
    start = time.perf_counter()
    image = resize_image(raw)
    resized = time.perf_counter()
    result = PIPELINES[name](image, config)
    finished = time.perf_counter()
    mask = resize_mask(result["mask"], raw.shape[1::-1])
    measurement = measure_objects(mask)
    times = {
        "resize": (resized - start) * 1000.0,
        **result["times_ms"],
        "measurement": (time.perf_counter() - finished) * 1000.0,
    }
    return {
        "pipeline": name,
        "mask": mask,
        "stages": result["stages"],
        "measurement": measurement,
        "decision": decide(measurement),
        "times_ms": times,
    }


def run_pipeline(image_path, name=None):
    """Load a raw image file (RGB uint8) and run process_image on it."""
    start = time.perf_counter()
    raw = load_image(image_path)
    loaded = time.perf_counter()
    result = process_image(raw, name)
    times = {"load": (loaded - start) * 1000.0, **result["times_ms"]}
    return {**result, "times_ms": {**times, "total": sum(times.values())}}


def find_images(path, limit):
    """Return the image itself, or the first images of a folder (limit 0 = all)."""
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Not found: {path}")
    images = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise FileNotFoundError(f"No images in: {path}")
    return images[:limit] if limit else images


def print_result(image_path, result):
    """Print the decision, the measurement and the time of every stage."""
    measurement = result["measurement"]
    print(f"Image      : {image_path}")
    print(f"Pipeline   : {result['pipeline']}")
    print(f"Decision   : {result['decision']}")
    print(f"Objects    : {measurement['count']}")
    print(f"Total area : {measurement['total_area_px']} px")
    print(f"Largest    : {measurement['largest_area_px']} px")
    print(f"BBox (x, y, w, h): {measurement['bbox']}")
    print("Time per stage (ms):")
    for stage, milliseconds in result["times_ms"].items():
        print(f"  {stage:<20} {milliseconds:8.2f}")


def main():
    """Command-line tool."""
    parser = argparse.ArgumentParser(description="Run a pipeline on raw images")
    parser.add_argument("image", nargs="?", type=Path, default=project_path("images"),
                        help="image file or folder (default: the dataset)")
    parser.add_argument("--pipeline", choices=list(PIPELINES), help="default: final.json")
    parser.add_argument("--output", type=Path, help="save the mask as PNG (one image)")
    parser.add_argument("--limit", type=int, default=1, help="images of a folder (0 = all)")
    args = parser.parse_args()

    images = find_images(args.image, args.limit)
    if args.output and len(images) > 1:
        parser.error("--output needs a single image")
    for image_path in images:
        result = run_pipeline(image_path, args.pipeline)
        print_result(image_path, result)
        if args.output:
            cv2.imwrite(str(args.output), result["mask"] * 255)
            print(f"Mask saved to: {args.output}")


if __name__ == "__main__":
    main()
