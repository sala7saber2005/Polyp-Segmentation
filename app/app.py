# app.py
# Local demo: upload a colonoscopy image, see the polyp mask, every stage, the measurement,
# the decision and the time of each stage.
#
#   python app/app.py        # then open http://127.0.0.1:7860 in a browser
#
# The demo runs only on this computer (no public link). All image processing is done by
# src/run_pipeline.py; this file only builds the page and turns arrays into pictures.


import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")    # send nothing to Gradio

import cv2
import gradio as gr
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_final_config, project_path
from src.metrics import segmentation_scores
from src.pipeline import PIPELINES
from src.plots import LABELS
from src.run_pipeline import process_image

FINAL_NAME, _ = load_final_config()
PREDICTION_COLOR, TRUTH_COLOR = (37, 125, 224), (244, 114, 48)     # blue, orange (RGB)
CHOICES = [
    (LABELS[name] + (" (final)" if name == FINAL_NAME else ""), name) for name in PIPELINES
]


# Arrays to pictures


def stage_picture(array):
    """Turn the output of one stage into a uint8 image, or None if it is not an image."""
    if array.ndim == 3 and array.shape[2] != 3:
        return None                                     # pixel features of Pipeline D
    if array.dtype != np.uint8:
        return (np.clip(array, 0, 1) * 255).astype(np.uint8)     # probability map
    return array * 255 if array.max() <= 1 else array            # 0/1 mask or gray image


def overlay(image, mask, truth=None):
    """Draw the predicted polyp (filled, blue) and the ground truth (outline, orange)."""
    picture = image.copy()
    filled = mask > 0
    picture[filled] = (0.55 * picture[filled] + 0.45 * np.array(PREDICTION_COLOR))
    thickness = max(2, image.shape[1] // 250)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(picture, contours, -1, PREDICTION_COLOR, thickness)
    if truth is not None:
        contours, _ = cv2.findContours(truth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(picture, contours, -1, TRUTH_COLOR, thickness)
    return picture


def read_truth(truth_image, size):
    """Turn an uploaded ground-truth mask into uint8 0/1 of the given (width, height)."""
    gray = truth_image if truth_image.ndim == 2 else cv2.cvtColor(
        truth_image, cv2.COLOR_RGB2GRAY
    )
    resized = cv2.resize(gray, size, interpolation=cv2.INTER_NEAREST)
    return (resized > 127).astype(np.uint8)


# The page


def segment(image, name, truth_image):
    """Run one pipeline on the uploaded image and return everything the page shows."""
    if image is None:
        raise gr.Error("Upload an image first.")
    result = process_image(image, name)
    truth = None if truth_image is None else read_truth(truth_image, image.shape[1::-1])
    measurement = result["measurement"]
    lines = [
        f"### {result['decision'].capitalize()}",
        f"**Pipeline:** {LABELS[name]}",
        f"**Objects:** {measurement['count']} | **total area:** "
        f"{measurement['total_area_px']} px "
        f"({100 * measurement['total_area_px'] / result['mask'].size:.1f} % of the image)",
        f"**Bounding box (x, y, w, h):** {measurement['bbox']}",
    ]
    if truth is not None:
        scores = segmentation_scores(result["mask"], truth)
        lines.append(
            f"**Against the ground truth:** IoU {scores['iou']:.3f} | Dice "
            f"{scores['dice']:.3f} | precision {scores['precision']:.3f} | recall "
            f"{scores['recall']:.3f}"
        )
    stages = [(image, "input")] + [
        (picture, stage) for stage, array in result["stages"].items()
        if (picture := stage_picture(array)) is not None
    ]
    times = [[stage, round(ms, 2)] for stage, ms in result["times_ms"].items()]
    times.append(["total", round(sum(result["times_ms"].values()), 2)])
    return overlay(image, result["mask"], truth), "\n\n".join(lines), stages, times


def example_rows():
    """
    Images the pipelines never learned from: the best, the median and the worst test image
    of the final pipeline, and the median image of the second dataset. The worst one is a
    failure case. Only images that exist on this computer are listed.
    """
    folders = {"test": ("images", "masks"), "external": ("external_images", "external_masks")}
    # (split, position in the images sorted by IoU: 1 = best, 0.5 = median, 0 = worst)
    choices = (("test", 1), ("test", 0.5), ("external", 0.5), ("test", 0))
    rows = []
    for split, position in choices:
        table = project_path("experiments") / split / "per_image.csv"
        if not table.exists():
            continue
        with open(table, encoding="utf-8") as file:
            own = [row for row in csv.DictReader(file) if row["pipeline"] == FINAL_NAME]
        own.sort(key=lambda row: float(row["iou"]))
        row = own[round(position * (len(own) - 1))]
        images, masks = folders[split]
        image = project_path(images) / f"{row['image']}.png"
        mask = project_path(masks) / f"{row['image']}.png"
        if image.exists() and mask.exists():
            rows.append([str(image), FINAL_NAME, str(mask)])
    return rows


def build_page():
    """Build the Gradio page."""
    with gr.Blocks(title="Polyp segmentation demo") as page:
        gr.Markdown(
            "# Polyp Segmentation in Colonoscopy Images\n"
            "Developed by **Salah Saber**. Upload an RGB colonoscopy image to inspect the "
            "predicted polyp mask, intermediate pipeline stages, connected-component "
            "measurements, and stage-level runtime. Providing an optional ground-truth mask "
            "computes IoU, Dice, Precision, and Recall. *(Research prototype — not a clinical "
            "diagnostic device.)*"
        )
        with gr.Row():
            with gr.Column():
                image = gr.Image(label="Colonoscopy image", type="numpy")
                name = gr.Dropdown(CHOICES, value=FINAL_NAME, label="Pipeline")
                truth = gr.Image(label="Ground-truth mask (optional)", type="numpy")
                run = gr.Button("Segment", variant="primary")
            with gr.Column():
                result = gr.Image(
                    label="Blue: predicted polyp | orange outline: ground truth"
                )
                summary = gr.Markdown()
        stages = gr.Gallery(label="Output of every stage", columns=6, height="auto")
        times = gr.Dataframe(headers=["stage", "time (ms)"], label="Processing time")
        rows = example_rows()
        if rows:
            gr.Examples(rows, [image, name, truth], label="Test images (last: a failure)")
        run.click(segment, [image, name, truth], [result, summary, stages, times])
    return page


if __name__ == "__main__":
    # Load both models once, so the first click is as fast as the others
    for warm_up in ("pipeline_d", "pipeline_f"):
        process_image(np.zeros((64, 64, 3), np.uint8), warm_up)
    build_page().launch(server_name="127.0.0.1", share=False)
