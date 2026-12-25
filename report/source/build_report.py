"""Generate the two-column IEEE-format technical report for Polyp Segmentation."""

import os
import sys
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
DIAGRAM = Path(sys.argv[3])
EXP = ROOT / "experiments"
FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"

for font_name, font_file in (
    ("Times", "times"),
    ("Times-B", "timesbd"),
    ("Times-I", "timesi"),
    ("Times-BI", "timesbi"),
):
    pdfmetrics.registerFont(TTFont(font_name, str(FONTS / f"{font_file}.ttf")))
pdfmetrics.registerFontFamily(
    "Times", normal="Times", bold="Times-B", italic="Times-I", boldItalic="Times-BI"
)

PAGE_W, PAGE_H = letter
MARGIN_X, TOP, BOTTOM = 0.625 * inch, 0.72 * inch, 0.78 * inch
GAP = 0.25 * inch
COL_W = (PAGE_W - 2 * MARGIN_X - GAP) / 2
FULL_W = PAGE_W - 2 * MARGIN_X
BODY_H = PAGE_H - TOP - BOTTOM

body = ParagraphStyle(
    "body",
    fontName="Times",
    fontSize=9.8,
    leading=11.5,
    alignment=TA_JUSTIFY,
    firstLineIndent=10,
    spaceAfter=0.5,
)
body_first = ParagraphStyle("body_first", parent=body, firstLineIndent=0)
bullet = ParagraphStyle(
    "bullet", parent=body, firstLineIndent=0, leftIndent=12, bulletIndent=3, spaceAfter=1.5
)
h1 = ParagraphStyle(
    "h1",
    fontName="Times",
    fontSize=10,
    leading=12,
    alignment=TA_CENTER,
    spaceBefore=8,
    spaceAfter=4,
)
h2 = ParagraphStyle(
    "h2",
    fontName="Times-I",
    fontSize=9.8,
    leading=11.8,
    alignment=TA_LEFT,
    spaceBefore=5,
    spaceAfter=2,
)
caption = ParagraphStyle(
    "caption",
    fontName="Times",
    fontSize=8,
    leading=9.4,
    alignment=TA_JUSTIFY,
    spaceBefore=3,
    spaceAfter=8,
)
table_title = ParagraphStyle(
    "ttitle",
    fontName="Times",
    fontSize=8,
    leading=9.6,
    alignment=TA_CENTER,
    spaceBefore=6,
    spaceAfter=3,
)
cell = ParagraphStyle("cell", fontName="Times", fontSize=7.5, leading=8.8, alignment=TA_LEFT)
cell_c = ParagraphStyle("cell_c", parent=cell, alignment=TA_CENTER)
title_style = ParagraphStyle(
    "title", fontName="Times", fontSize=20, leading=24, alignment=TA_CENTER, spaceAfter=8
)
author_style = ParagraphStyle(
    "authors", fontName="Times", fontSize=11, leading=13.5, alignment=TA_CENTER
)
abstract_style = ParagraphStyle(
    "abstract", fontName="Times-B", fontSize=9, leading=10.6, alignment=TA_JUSTIFY, spaceAfter=3
)
refs_style = ParagraphStyle(
    "refs",
    fontName="Times",
    fontSize=8,
    leading=9.4,
    leftIndent=16,
    firstLineIndent=-16,
    alignment=TA_JUSTIFY,
    spaceAfter=1.5,
)

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"]
state = {"section": 0, "sub": 0, "fig": 0, "table": 0}
story = []


def P(text, style=body):
    story.append(Paragraph(text, style))


def section(name):
    state["sub"] = 0
    label = ROMAN[state["section"]]
    state["section"] += 1
    words = name.split(" ")
    formatted = []
    for w in words:
        if w.lower() in {"and", "of", "in", "to", "for", "vs."}:
            formatted.append(f"<font size=8>{w.upper()}</font>")
        else:
            formatted.append(f"{w[0].upper()}<font size=8>{w[1:].upper()}</font>")
    story.append(Paragraph(f"{label}. " + " ".join(formatted), h1))


def sub(name):
    letter_ = "ABCDEFGHIJ"[state["sub"]]
    state["sub"] += 1
    story.append(Paragraph(f"{letter_}. {name}", h2))


def bullets(items):
    for item in items:
        story.append(Paragraph(item, bullet, bulletText="\u2022"))


def next_fig():
    state["fig"] += 1
    return state["fig"]


def figure(path, text, width=COL_W):
    number = next_fig()
    w, h = PILImage.open(path).size
    image = Image(str(path), width=width, height=width * h / w)
    story.append(
        KeepTogether([Spacer(1, 3), image, Paragraph(f"Fig. {number}. {text}", caption)])
    )
    return number


def table(title_text, rows, widths, header=True, align_numbers=True):
    state["table"] += 1
    number = ROMAN[state["table"] - 1]
    data = []
    for r, row in enumerate(rows):
        line = []
        for c, value in enumerate(row):
            style = cell_c if (c > 0 and align_numbers) else cell
            if r == 0 and header:
                value = f"<b>{value}</b>"
            line.append(Paragraph(str(value), style))
        data.append(line)
    t = Table(data, colWidths=widths, hAlign="CENTER")
    t.setStyle(
        TableStyle(
            [
                ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 1.3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1.7),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                Paragraph(
                    f"TABLE {number}<br/><font size=7.5>{title_text.upper()}</font>",
                    table_title,
                ),
                t,
                Spacer(1, 5),
            ]
        )
    )
    return number


WIDE = {}
RENDERED_WIDE = []


def wide(name, items):
    placed = []
    for path, text, scale in items:
        number = next_fig()
        w, h = PILImage.open(path).size
        width = FULL_W * scale
        placed.append((path, f"Fig. {number}. {text}", width, width * h / w))
    WIDE[name] = placed
    return [int(p[1].split(".")[1]) for p in placed]


def draw_wide(canvas, items):
    y = PAGE_H - TOP
    for path, text, width, height in items:
        x = MARGIN_X + (FULL_W - width) / 2
        y -= height
        canvas.drawImage(str(path), x, y, width, height)
        para = Paragraph(text, caption)
        _, ph = para.wrap(FULL_W, 200)
        y -= 3
        para.drawOn(canvas, MARGIN_X, y - ph)
        y -= ph + 8
    return PAGE_H - TOP - y


def wide_height(items):
    total = 0
    for _, text, _, height in items:
        _, ph = Paragraph(text, caption).wrap(FULL_W, 200)
        total += height + 3 + ph + 8
    return total


def footer(canvas, doc):
    canvas.setFont("Times", 8)
    canvas.drawCentredString(PAGE_W / 2, 0.45 * inch, str(doc.page))


# ======================================================================================
# IEEE Paper Content
# ======================================================================================

story.append(
    Paragraph(
        "Polyp Segmentation: Benchmarking Classical Digital Image Processing "
        "Pipelines Against Pixel-Level and U-Net Architectures in Colonoscopy",
        title_style,
    )
)
story.append(
    Paragraph(
        "<b>Salah Saber</b><br/>"
        "<i>Machine Learning &amp; Computer Vision Technical Report</i><br/>"
        "<font size=9>github.com/sala7saber2005/Polyp-Segmentation</font>",
        author_style,
    )
)
story.append(FrameBreak())

P(
    "<i>Abstract</i>\u2014Automated polyp segmentation in colonoscopy frames supports early "
    "colorectal cancer screening by localizing mucosal lesions under challenging illumination "
    "and specular reflection artifacts. This paper presents an end-to-end experimental study on "
    "the Kvasir-SEG benchmark (1,000 images) systematically comparing two global thresholding "
    "baselines, three classical digital image-processing pipelines (Pipeline A: region-of-interest "
    "masking, red-channel extraction, percentile contrast stretching, and Otsu thresholding; "
    "Pipeline B: Pipeline A augmented with edge-preserving median prefiltering; Pipeline C: "
    "Pipeline B refined via specular highlight exclusion, elliptical closing-opening morphology, "
    "hole filling, and primary component selection), and two learned segmentation architectures "
    "(Pipeline D: L2-regularized pixel-wise logistic regression over 21 multi-scale color, "
    "texture, and spatial features; Pipeline F: a four-level encoder-decoder U-Net trained from "
    "scratch with combined binary cross-entropy and soft Dice loss). All design choices and "
    "hyperparameters are selected strictly on a 700-image development partition (with near-duplicate "
    "leakage removal and a 558/140 train-validation split for learned models), while a held-out "
    "300-image test partition is evaluated exactly once. Test-set mean Intersection over Union "
    "(IoU) progresses monotonically from 0.238 (trivial baseline) and 0.241 (Otsu baseline) to "
    "0.280 (Pipeline C), 0.362 (Pipeline D), and 0.756 (Pipeline F, Dice 0.834), with paired "
    "bootstrap 95% confidence intervals excluding zero at every stage. Zero-shot evaluation on "
    "612 external CVC-ClinicDB frames confirms cross-hospital generalization (0.613 mean IoU, "
    "0.876 precision for Pipeline F). Finally, a rule-based failure taxonomy across the 20 "
    "worst-performing frames per pipeline motivates two post-hoc mitigations\u2014confidence-based "
    "component selection and median prefiltering\u2014and the system is deployed via both a single-"
    "command CLI and an interactive local Gradio inspection dashboard running at 44.7 ms per "
    "frame on CPU.",
    abstract_style,
)
P(
    "<i>Index Terms</i>\u2014Polyp segmentation, colonoscopy, digital image processing, Otsu "
    "thresholding, mathematical morphology, frequency-domain filtering, image restoration, "
    "logistic regression, U-Net, Kvasir-SEG, CVC-ClinicDB.",
    abstract_style,
)

section("Introduction")
P(
    "Colorectal polyps are critical anatomical precursors to colorectal carcinoma, and missed "
    "lesions during optical colonoscopy directly reduce preventive screening efficacy. An "
    "assistive segmentation system takes an arbitrary-resolution RGB endoscopic video frame "
    "(8-bit unsigned integer per channel) and produces three synchronized outputs: (i) a "
    "pixel-accurate binary segmentation mask aligned to the original resolution, (ii) "
    "connected-component morphometric measurements (lesion count, total pixel area, percentage "
    "coverage, and tight bounding box), and (iii) an automated frame-level detection decision "
    "(\u201cpolyp detected\u201d whenever at least one valid object survives post-processing).",
    body_first,
)
P(
    "In endoscopic screening, false negatives risk overlooking flat or diminutive polyps, "
    "whereas excessive false positives induce clinician alert fatigue by highlighting normal "
    "vascular folds or specular glare. Consequently, Intersection over Union (IoU) serves as "
    "the primary optimization and evaluation metric because it penalizes both under-segmentation "
    "and over-segmentation symmetrically. Dice similarity, pixel precision, and pixel recall "
    "are reported alongside IoU to decompose error directionality, while per-stage CPU runtime "
    "is profiled to assess real-time clinical feasibility."
)
P(
    "The principal contributions of this work are sixfold: (1) an exploratory quantitative "
    "analysis of endoscopic image statistics that directly grounds each pipeline stage; (2) "
    "three hierarchical classical pipelines paired with 23 first-principles NumPy "
    "implementations verified against OpenCV and 15 analytical hand-worked derivations; (3) "
    "over 100 logged one-factor-at-a-time hyperparameter, ablation, and 21-filter image "
    "restoration experiments; (4) two leakage-free learned pipelines bridging pixel-level "
    "linear classification and deep convolutional encoders; (5) a zero-shot cross-hospital "
    "generalization benchmark on CVC-ClinicDB and a stage-level failure analysis with two "
    "validated fixes; and (6) a unified JSON-configured deployment architecture featuring a "
    "command-line runner and an interactive Gradio diagnostic web application."
)

section("Dataset and Exploratory Image Analysis")
sub("Data Partitioning and Leakage Prevention")
P(
    "Primary experiments use Kvasir-SEG [1], comprising 1,000 RGB colonoscopy frames ranging "
    "from 332\u00d7352 to 1920\u00d71072 pixels with expert polygonal ground-truth masks. To "
    "establish a consistent spatial grid without aspect distortion artifacts in area "
    "statistics, frames are resized to 512\u00d7512 using area interpolation for RGB images "
    "and nearest-neighbor interpolation for masks (binarized strictly at intensity &gt; 0). "
    "A deterministic split (seed 42) partitions Kvasir-SEG into 700 development frames and "
    "300 held-out test frames. Classical pipelines A\u2013C are tuned exclusively on the 700 "
    "development frames. For learned pipelines D and F, thumbnail perceptual correlation "
    "screening (&gt; 0.98 similarity) identifies two development frames that are near-duplicates "
    "of test frames (<font face='Courier' size=8>cju772304yw5t0818vbw8kkjf</font> and "
    "<font face='Courier' size=8>cju7avvi51iox0817ym55y6tt</font>); removing them yields 558 "
    "training and 140 validation frames. Feature standardization and data augmentation operate "
    "solely on training frames, model selection uses validation frames, and the 300-frame test "
    "set is executed once after freezing <font face='Courier' size=8>configs/final.json</font>.",
    body_first,
)
sub("Statistical Findings and Architectural Decisions")
P(
    "Exploratory measurements across all 700 development frames (implemented in "
    "<font face='Courier' size=8>notebooks/01_image_analysis.ipynb</font> and summarized in "
    "Table I) reveal why naive thresholding underperforms. Gray-level distributions of polyp "
    "mucosa and healthy colonic wall overlap heavily even in median-difficulty frames, placing "
    "a hard ceiling on purely intensity-based global thresholds. Intrinsic sensor noise is "
    "minimal (\u03c3 \u2248 3.3 gray levels, estimated from 3\u00d73 median residuals), whereas "
    "directional endoscope lighting creates severe quadrant brightness gradients (\u2265 45 "
    "gray levels in 72% of images) and saturated specular reflections.",
    body_first,
)
table(
    "Development-Set Image Statistics and Resulting Design Decisions",
    [
        ["Empirical Finding (700 Dev Frames)", "Architectural Decision"],
        [
            "Variable dimensions (332\u00d7352 to 1920\u00d71072), 8-bit RGB [0, 255]",
            "Standardize working grid to 512\u00d7512 RGB uint8; restore output mask to native size",
        ],
        [
            "Endoscopic black frame occupies ~16% of pixels plus corner text/insets",
            "Construct valid ROI mask (gray &gt; 20 eroded by 15\u00d715 ellipse) prior to statistics",
        ],
        [
            "Red channel achieves highest lesion-tissue separability (1.01 vs. 0.94 gray)",
            "Operate on red channel across Pipelines A, B, and C",
        ],
        [
            "Specular glare covers 1.8% mean area (reaching 14% in wet mucosa)",
            "Exclude gray \u2265 230 from ROI in C and recover interior cavities via hole filling",
        ],
        [
            "Low high-frequency noise (\u03c3 \u2248 3.3; &lt;3% DFT energy beyond D<sub>0</sub>=10)",
            "Heavy smoothing unnecessary; retain 5\u00d75 median filter for impulse robustness",
        ],
        [
            "72% of frames exhibit \u2265 45 gray-level brightness spread across quadrants",
            "Identify uneven illumination as dominant expected classical failure mode",
        ],
        [
            "Polyp footprint spans 0.6% to 82% of frame area (median 11%)",
            "Avoid upper area priors; prune only connected components &lt; 500 px",
        ],
        [
            "Oracle mask IoU remains 0.95 at 256\u00d7256 and 0.90 at 64\u00d764",
            "Use 512\u00d7512 for fast classical stages and 256\u00d7256 input grid for D and F",
        ],
    ],
    [COL_W * 0.51, COL_W * 0.49],
    align_numbers=False,
)
sub("Spatial and Radiometric Resolution Limits")
P(
    "Downsampling ground-truth masks to N\u00d7N and upsampling back to 512\u00d7512 quantifies "
    "the theoretical discretization ceiling: oracle IoU is 0.95 at 256\u00d7256 and 0.90 at "
    "64\u00d764. Evaluating Pipeline C across degraded grids confirms stable segmentation down "
    "to 32\u00d732 spatial resolution and 8 quantization gray levels before collapsing at 4 "
    "levels, justifying a 256\u00d7256 representation for compute-intensive learned models."
)
sub("External Cross-Hospital Dataset")
P(
    "To measure out-of-distribution domain shift across imaging hardware and clinical centers, "
    "all frozen pipelines are evaluated zero-shot on CVC-ClinicDB [2] (612 colonoscopy frames "
    "of 384\u00d7288 pixels). Masks are binarized at 127 to remove soft border interpolation "
    "before resizing, and perceptual hashing confirms zero image overlap with Kvasir-SEG."
)

diagram_figs = wide(
    "wide_diagram",
    [
        (
            DIAGRAM,
            "End-to-end architectural block diagram of the two baselines, classical pipelines "
            "(A, B, C), and learned pipelines (D, F). Array data types and value domains after "
            "each transformation appear in italics (blue: RGB input; gray: classical digital "
            "image processing; orange: learned models). Every pipeline terminates in identical "
            "8-connected component morphometry and frame-level detection logic.",
            0.93,
        )
    ],
)

section("Methodology and Pipeline Architecture")
sub("Reference Baselines")
P(
    f"Two unmasked full-frame baselines anchor experimental comparisons (Fig. {diagram_figs[0]}). "
    "The <i>Trivial Baseline</i> thresholds grayscale luminance at T = 127, whereas the "
    "<i>Simple Baseline</i> applies global Otsu thresholding [4] followed by a 3\u00d73 "
    "morphological opening. Because neither baseline masks the surrounding black endoscope "
    "housing, Otsu\u2019s between-class variance maximization bifurcates dark border from "
    "illuminated mucosa rather than polyp from normal tissue.",
    body_first,
)
sub("Classical Image-Processing Pipelines (A, B, and C)")
P(
    "<b>Pipeline A</b> constructs the valid endoscopic ROI (grayscale &gt; 20 eroded by a "
    "15\u00d715 elliptical element to strip border transition fringes), isolates the red "
    "channel, stretches intensities linearly between the 1st and 99th ROI percentiles, and "
    "computes Otsu\u2019s threshold strictly over in-ROI pixels. <b>Pipeline B</b> inserts a "
    "5\u00d75 spatial median filter prior to contrast stretching to suppress localized noise "
    "without blurring mucosal boundaries. <b>Pipeline C</b> addresses wet-surface glare and "
    "mask fragmentation by excluding saturated specular pixels (gray \u2265 230) from the ROI, "
    "applying morphological closing followed by opening with a 9\u00d79 elliptical structuring "
    "element (closing first bridges polyp sub-regions split by glare streaks), filling "
    "enclosed holes, discarding components smaller than 500 pixels, and retaining the single "
    "largest connected object."
)
sub("First-Principles NumPy Verification")
verify_figs = [state["fig"] + 1]
hand_fig = state["fig"] + 2
P(
    f"To guarantee mathematical transparency, 23 core image-processing and evaluation routines "
    f"in <font face='Courier' size=8>src/</font> include pure NumPy reference implementations "
    f"alongside production OpenCV calls. Forty-one automated unit tests (<font face='Courier' "
    f"size=8>tests/</font>) and <font face='Courier' size=8>notebooks/03_numpy_verification.ipynb"
    f"</font> validate exact numerical equivalence against OpenCV and 15 analytical hand-worked "
    f"examples (Table II, Fig. {hand_fig}). Across a full 512\u00d7512 frame, 20 of 23 "
    f"operations match with zero pixel discrepancy (Fig. {verify_figs[0]}), while 2D DFT and "
    f"floating-point convolutions agree within 10<super>\u221210</super> (IEEE-754 float64 "
    f"summation order). Boundary conditions are explicitly matched: replicate padding for "
    f"order-statistic filters, reflect-101 padding for linear convolutions and gradient "
    f"operators, periodic wrap-around for unpadded DFTs, and outside-foreground / "
    f"outside-background conventions for erosion and dilation."
)
table(
    "Analytical Hand-Worked Derivations Verified by Unit Tests",
    [
        ["Operation", "Test Input", "Exact Analytical Output"],
        [
            "Histogram equalization",
            "3\u00d73: 50 (\u00d74), 100 (\u00d74), 200 (\u00d71)",
            "CDF\u2212min = 0, 4, 5 \u2192 0, 204, 255",
        ],
        [
            "Laplacian sharpening",
            "Center 60, 4-neighbors 50",
            "60 + (4\u00b760 \u2212 4\u00b750) = 100",
        ],
        [
            "Median / mean / midpoint",
            "[10, 20, 30, 40, 255, 60, 70, 80, 90]",
            "60 / 655/9 \u2192 73 / 265/2 \u2192 132",
        ],
        ["Alpha-trimmed mean (d=2)", "Same 9-sample impulse window", "390 / 7 \u2192 56"],
        ["2D Discrete Fourier Transform", "4\u00d74 constant intensity 10", "F(0,0) = 160; all other bins 0"],
        [
            "Low-pass H(u,v) at D = D<sub>0</sub>",
            "Ideal / Butterworth (n=2) / Gaussian",
            "1.0 / 0.5 / e<super>\u22120.5</super> \u2248 0.6065",
        ],
        ["Sobel horizontal gradient", "Vertical step of height 100", "G<sub>x</sub> = (1+2+1)\u00b7100 = 400"],
        ["Otsu threshold", "Bimodal columns [20, 20, 200, 200]", "Binary mask [0, 0, 1, 1]"],
        ["Morphological erosion 3\u00d73", "3\u00d73 block inside 5\u00d75 frame", "Single center pixel survives"],
        ["Morphological opening", "3\u00d73 block + 1 isolated impulse", "Impulse eliminated; block preserved"],
        ["IoU and Dice scores", "TP = 2, FP = 2, FN = 1", "IoU = 2/5 = 0.40; Dice = 4/7 \u2248 0.571"],
        [
            "2D spatial convolution",
            "5\u00d75 ramp 1..25, 3\u00d73 ones, S=1",
            "Size 5 (P=1) or 3 (P=0); center 117, corner 45",
        ],
        ["Gradient sharpening", "Vertical step of 100 (k=0.5)", "0 + 0.5\u00b7400/4 = 50"],
        ["Global threshold (T=127)", "Gray intensities 127 vs. 128", "0 vs. 1"],
        [
            "MSE and PSNR",
            "[0, 10, 20, 30] vs. [0, 12, 23, 34]",
            "MSE = 7.25; PSNR = 39.53 dB (= cv2.PSNR)",
        ],
    ],
    [COL_W * 0.34, COL_W * 0.32, COL_W * 0.34],
    align_numbers=False,
)

verify_figs = wide(
    "wide_verify",
    [
        (
            EXP / "figures" / "numpy_vs_opencv.png",
            "Direct pixel-level verification comparing custom NumPy implementations (top row) "
            "against OpenCV library routines (middle row) and 50\u00d7 amplified absolute "
            "differences (bottom row) on a 512\u00d7512 development frame.",
            0.82,
        )
    ],
)

figure(
    EXP / "figures" / "hand_convolution.png",
    "Analytical 2D convolution verification on a 5\u00d75 patch with a 3\u00d73 averaging "
    "sum kernel under reflect-101 padding (P=1), matching Table II values (117 center, 45 corner).",
)

freq_figs = wide(
    "wide_freq",
    [
        (
            EXP / "figures" / "enhancement.png",
            "Comparison of spatial intensity enhancement transforms on a development image "
            "(top) and corresponding gray-level histograms truncated above the black-border "
            "spike (bottom). Percentile contrast stretching expands dynamic range monotonically "
            "without amplifying normal mucosal vascularity.",
            0.98,
        ),
        (
            EXP / "figures" / "frequency.png",
            "Frequency-domain low-pass filtering analysis. Row 1: spatial outputs illustrating "
            "Gibbs ringing under an Ideal cutoff (D<sub>0</sub>=30) versus smooth 2nd-order "
            "Butterworth attenuation (D<sub>0</sub>=30, 60). Row 2: centered log-magnitude "
            "Fourier spectra and high-frequency energy retention. Row 3: equivalence between "
            "frequency-domain Gaussian filtering (D<sub>0</sub>=30) and spatial Gaussian blur "
            "(\u03c3 = N/(2\u03c0D<sub>0</sub>) = 2.72, interior mean discrepancy 0.03 gray levels) "
            "plus 1D edge ringing profile.",
            0.62,
        ),
    ],
)

sub("Spatial Enhancement and Frequency-Domain Analysis")
P(
    f"Fig. {freq_figs[0]} illustrates why monotonic percentile stretching outperforms global "
    "histogram equalization and CLAHE [6] prior to Otsu thresholding: local contrast expansion "
    "accentuates mucosal folds and blood vessels, causing Otsu to fragment healthy tissue. In "
    f"the Fourier domain (Fig. {freq_figs[1]}), endoscopic energy concentrates heavily near DC; "
    "an Ideal low-pass transfer function induces severe spatial ringing across the sharp ROI "
    "boundary, whereas a 2nd-order Butterworth filter provides smooth roll-off.",
    body_first,
)
sub("Learned Segmentation Pipelines (D and F)")
P(
    "To overcome the color-overlap ceiling of unsupervised thresholding, two supervised "
    "pipelines operate on 256\u00d7256 inputs before upsampling predicted probability maps "
    "back to 512\u00d7512. <b>Pipeline D</b> extracts 21 engineered features per pixel: raw "
    "RGB, CIE Lab, HSV saturation, percentile-stretched red, multi-scale Gaussian blurs "
    "(\u03c3 = 5, 15) and local difference, 7\u00d77 local standard deviation, Sobel gradient "
    "magnitude, frame-centered RGB offsets, and normalized (x, y) coordinates. An L2-"
    "regularized logistic regression classifier is fitted on standardized training pixels, "
    "thresholded at p &gt; 0.65, and refined with Pipeline C\u2019s morphology."
)
P(
    "<b>Pipeline F</b> employs a four-stage encoder-decoder U-Net [5] (16 base channels, "
    "1.9M trainable parameters) taking [-1, 1]-scaled RGB inputs. The network is trained from "
    "scratch for 60 epochs using AdamW [10] with linear warm-up and cosine learning-rate decay, "
    "minimizing an equal-weighted binary cross-entropy plus soft Dice loss [11]. Geometric "
    "(flips, rotations, zoom, translation) and photometric (brightness, contrast, color tint) "
    "augmentations are applied exclusively to the 558 training frames. Validation IoU peaks at "
    "epoch 56 (0.7285 with probability threshold p &gt; 0.45 and Pipeline C morphological "
    "refinement), selecting Pipeline F as the final production model."
)
sub("Connected-Component Morphometry and Decision Logic")
P(
    "Final binary masks undergo 8-connected component labeling (<font face='Courier' size=8>"
    "src/morphology.py</font>) to extract object count, total and largest lesion area in "
    "pixels, and bounding box coordinates (x, y, w, h), triggering \u201cpolyp detected\u201d "
    "whenever count &gt; 0."
)

section("Experimental Protocol, Ablations, and Restoration")
sub("Controlled Evaluation Protocol")
P(
    "All classical hyperparameter sweeps and ablations vary a single factor around Pipeline C "
    "on the 700 development images, logging timestamp, author, pipeline, stage, parameters, "
    "seed, runtime, and IoU to <font face='Courier' size=8>experiments/experiment_log.csv</font>. "
    "Post-training sensitivity studies on Pipeline F use only the 140 held-out validation frames.",
    body_first,
)
sub("Hyperparameter Sensitivity Studies")
table(
    "One-Factor-at-a-Time Parameter Sweeps Around Pipeline C (700 Dev Frames)",
    [
        ["Stage", "Evaluated Configurations (Mean Dev IoU)", "Selected"],
        [
            "Enhancement",
            "none .282, negative .045, log .264, gamma .276, stretch .282, "
            "hist_eq .270, CLAHE .264, Laplacian .280, gradient .282, unsharp .282",
            "stretch",
        ],
        [
            "Denoising",
            "none .281, mean .281, Gaussian .281, median .282, alpha-trimmed .281, "
            "Butterworth .281",
            "median",
        ],
        ["Filter kernel", "3\u00d73: .282, 5\u00d75: .282, 7\u00d77: .282", "5\u00d75"],
        ["Butterworth D<sub>0</sub>", "30: .281, 60: .281, 90: .281", "60"],
        ["Thresholding", "Global (127): .243, Otsu: .282, Adaptive: .152", "Otsu"],
        [
            "Edge detectors",
            "Roberts, Prewitt, Sobel, Laplacian, LoG, Canny [7]: all &lt; .002",
            "none",
        ],
        ["SE diameter", "5 px: .280, 9 px: .282, 15 px: .281", "9 px"],
        ["SE geometry", "Ellipse: .282, Rectangle: .282", "ellipse"],
        [
            "Morph. order",
            "none .279, open .279, close .280, open-close .280, close-open .282",
            "close-open",
        ],
    ],
    [COL_W * 0.22, COL_W * 0.60, COL_W * 0.18],
    align_numbers=False,
)
P(
    "Table III confirms that low-level smoothing variations shift mean IoU by less than 0.002 "
    "because native Kvasir-SEG frames are nearly noise-free. Conversely, adaptive local "
    "thresholding fragments uniform mucosal walls (IoU 0.152), and pure edge-contour filling "
    "collapses (&lt; 0.002) because intestinal haustral folds exhibit sharper gradients than "
    "sessile polyp borders."
)
sub("Component Ablation Study")
table(
    "Ablation Analysis Relative to Pipeline C (Dev Mean IoU = 0.2815)",
    [
        ["Ablated Variant", "Mean IoU", "\u0394 IoU"],
        ["Remove contrast stretching", "0.2817", "+0.0002"],
        ["Replace 5\u00d75 median with Butterworth low-pass (D<sub>0</sub>=60)", "0.2814", "\u22120.0001"],
        ["Disable morphological refinement &amp; hole filling", "0.2691", "\u22120.0124"],
        ["Reverse order to opening-then-closing", "0.2804", "\u22120.0011"],
        ["Disable ROI mask (include black border)", "0.2377", "\u22120.0438"],
        ["Use luminance grayscale instead of red channel", "0.2802", "\u22120.0013"],
    ],
    [COL_W * 0.66, COL_W * 0.16, COL_W * 0.18],
)
P(
    "As quantified in Table IV, ROI border exclusion contributes the largest classical gain "
    "(+0.0438 IoU), followed by morphological refinement (+0.0124 IoU). Contrast stretching "
    "is retained despite neutral mean impact because it improves under-exposed frames at a "
    "negligible 3.7 ms cost."
)
resto_fig_number = state["fig"] + 2
sub("Image Degradation and Restoration Benchmark")
P(
    f"Ten development frames were synthetically corrupted across four noise distributions at "
    f"three intensities (three seeds each) and restored using 21 spatial and frequency filters "
    f"(Table V, Fig. {resto_fig_number}). The 3\u00d73 median filter achieves a +19.3 dB PSNR "
    f"gain on medium salt-and-pepper noise (17.6 \u2192 36.9 dB), whereas Butterworth "
    f"(D<sub>0</sub>=90) and Gaussian smoothing lead under Gaussian, speckle, and Poisson "
    f"noise. Under motion/defocus blur, Wiener deconvolution improves medium-blur PSNR from "
    f"34.4 to 35.6 dB."
)
table(
    "Restoration PSNR (dB) Under Medium Synthetic Noise (10 Frames \u00d7 3 Seeds)",
    [
        ["Restoration Filter", "Gauss.", "S&amp;P", "Speckle", "Poisson"],
        ["Degraded (unfiltered)", "20.8", "17.6", "27.2", "25.7"],
        ["Median 3\u00d73", "27.6", "<b>36.9</b>", "32.4", "31.4"],
        ["Arithmetic mean 3\u00d73", "28.3", "26.1", "32.6", "32.0"],
        ["Spatial Gaussian 3\u00d73", "28.0", "25.5", "<b>33.1</b>", "<b>32.3</b>"],
        ["Alpha-trimmed mean (d=2)", "28.6", "32.1", "33.0", "<b>32.3</b>"],
        ["Contraharmonic (Q=1.5)", "22.4", "13.0", "29.5", "28.8"],
        ["Ideal low-pass (D<sub>0</sub>=60)", "27.2", "26.4", "28.5", "28.4"],
        ["Butterworth low-pass (D<sub>0</sub>=90)", "<b>28.9</b>", "27.1", "32.2", "31.9"],
        ["Gaussian low-pass (D<sub>0</sub>=90)", "28.6", "26.5", "32.6", "32.1"],
    ],
    [COL_W * 0.42, COL_W * 0.145, COL_W * 0.145, COL_W * 0.145, COL_W * 0.145],
)
sub("Training Convergence of Learned Pipelines")
P(
    f"Fig. {state['fig'] + 1} tracks U-Net optimization across 60 epochs. Training and "
    "validation losses decrease smoothly in lockstep without divergence, while unrefined "
    "validation IoU climbs from 0.28 at epoch 1 to 0.72 at the saved checkpoint (epoch 56), "
    "confirming effective regularization via augmentation."
)
figure(
    EXP / "training" / "unet_training.png",
    "Pipeline F (U-Net) training dynamics: combined BCE + Dice loss on augmented training "
    "and clean validation splits (left) and validation IoU progression peaking at epoch 56 (right).",
)

resto_figs = wide(
    "wide_resto",
    [
        (
            EXP / "figures" / "restoration.png",
            "Qualitative restoration comparison under medium Gaussian noise (top row) and "
            "salt-and-pepper impulse noise (bottom row) annotated with per-frame PSNR.",
            0.98,
        )
    ],
)

results_figs = wide(
    "wide_results",
    [
        (
            EXP / "test" / "metrics.png",
            "Held-out Kvasir-SEG test benchmark (300 frames): mean IoU, Dice, precision, and "
            "recall across both baselines and Pipelines A\u2013F.",
            0.98,
        ),
        (
            EXP / "test" / "examples.png",
            "Qualitative masks on test frames sampled systematically at the 5th, 25th, 50th, "
            "75th, and 95th percentiles of pipeline-averaged IoU against expert ground truth.",
            0.50,
        ),
    ],
)

section("Quantitative and Cross-Dataset Results")
sub("Held-Out Test Benchmark and Statistical Significance")
P(
    f"Table VI and Fig. {results_figs[0]} report single-shot evaluation across the 300 "
    f"Kvasir-SEG test frames. Pipeline F attains 0.756 \u00b1 0.230 mean IoU (median 0.852, "
    f"maximum 0.965) and 0.834 Dice\u2014more than doubling Pipeline D (0.362 IoU) and nearly "
    f"tripling the strongest classical pipeline C (0.280 IoU), as visualized across difficulty "
    f"percentiles in Fig. {results_figs[1]}. Split-wise consistency across development, "
    f"validation, and test partitions (Table VII) rules out hyperparameter overfitting. "
    f"Non-parametric paired bootstrap [12] 95% confidence intervals on per-image test IoU "
    f"gains exclude zero for every increment: A \u2212 Simple Baseline +0.027 [0.019, 0.035], "
    f"B \u2212 A +0.002 [0.002, 0.003], C \u2212 B +0.010 [0.003, 0.017], D \u2212 C +0.082 "
    f"[0.059, 0.105], and F \u2212 D +0.394 [0.363, 0.425], with F outperforming D on 93% of "
    f"test frames.",
    body_first,
)
table(
    "Kvasir-SEG Held-Out Test Set Performance (300 Unseen Images, CPU Runtime)",
    [
        ["Pipeline", "IoU (Mean \u00b1 SD)", "Dice", "Prec.", "Rec.", "ms"],
        ["Trivial (T=127)", "0.238 \u00b1 0.181", "0.353", "0.310", "0.611", "0.1"],
        ["Simple (Otsu+open)", "0.241 \u00b1 0.184", "0.356", "0.259", "0.887", "0.8"],
        ["A: ROI + Otsu", "0.268 \u00b1 0.190", "0.390", "0.304", "0.817", "4.5"],
        ["B: A + median 5\u00d75", "0.270 \u00b1 0.192", "0.392", "0.306", "0.820", "4.8"],
        ["C: B + morphology", "0.280 \u00b1 0.214", "0.396", "0.320", "0.801", "8.0"],
        ["D: Logistic Regr.", "0.362 \u00b1 0.230", "0.488", "0.532", "0.596", "20.4"],
        [
            "<b>F: U-Net (Final)</b>",
            "<b>0.756 \u00b1 0.230</b>",
            "<b>0.834</b>",
            "<b>0.885</b>",
            "<b>0.841</b>",
            "38.9",
        ],
    ],
    [COL_W * 0.29, COL_W * 0.23, COL_W * 0.12, COL_W * 0.12, COL_W * 0.12, COL_W * 0.12],
)
table(
    "Mean IoU Consistency Across Partitions (Dev: 700, Val: 140, Test: 300)",
    [
        ["Pipeline", "Dev", "Val", "Test"],
        ["Trivial baseline", "0.248", "0.252", "0.238"],
        ["Simple baseline", "0.244", "0.241", "0.241"],
        ["Pipeline A", "0.272", "0.268", "0.268"],
        ["Pipeline B", "0.273", "0.269", "0.270"],
        ["Pipeline C", "0.282", "0.282", "0.280"],
        ["Pipeline D (learned)", "\u2013", "0.358", "0.362"],
        ["Pipeline F (learned)", "\u2013", "0.728", "0.756"],
    ],
    [COL_W * 0.36, COL_W * 0.21, COL_W * 0.21, COL_W * 0.22],
)
P(
    "Error decomposition highlights a fundamental structural shift: classical thresholding "
    "exhibits high recall (~0.80) but low precision (~0.32) because Otsu captures all brightly "
    "lit mucosa alongside the lesion. Pixel-level logistic regression (D) raises precision to "
    "0.532 via multi-scale spatial context, while U-Net (F) learns multi-resolution shape and "
    "boundary cues to achieve balanced 0.885 precision and 0.841 recall (only 7 of 300 test "
    "polyps are completely missed)."
)
sub("Noise Stress Testing and Prefilter Mitigation")
noise_fig = state["fig"] + 2
P(
    "Evaluating additive Gaussian noise (\u03c3 = 10, 25, 40; 3 seeds) on the 140 "
    "validation frames reveals that Pipeline F degrades gracefully up to \u03c3 = 25 (0.633 "
    "IoU) before dropping to 0.323 at \u03c3 = 40 due to clean-image training bias, whereas "
    "Pipeline C remains invariant (0.281) owing to its 5\u00d75 median stage (Table VIII, "
    f"Fig. {noise_fig}). Prepending an optional 5\u00d75 median prefilter ahead of U-Net "
    "restores \u03c3 = 40 performance to 0.573 IoU without harming clean-frame accuracy "
    f"(0.730). Fig. {noise_fig + 1} contrasts the full per-image test IoU distributions."
)
table(
    "Validation Mean IoU Under Additive Gaussian Noise (\u00b1 SD Over 3 Seeds)",
    [
        ["Model Variant", "\u03c3 = 0", "\u03c3 = 10", "\u03c3 = 25", "\u03c3 = 40"],
        ["Pipeline F (final)", "0.729", "0.699 \u00b1 .003", "0.633 \u00b1 .003", "0.323 \u00b1 .011"],
        [
            "Pipeline F + 5\u00d75 median",
            "0.730",
            "0.718 \u00b1 .005",
            "0.662 \u00b1 .005",
            "<b>0.573 \u00b1 .008</b>",
        ],
        ["Pipeline C (classical)", "0.282", "0.282 \u00b1 .000", "0.282 \u00b1 .001", "0.281 \u00b1 .000"],
    ],
    [COL_W * 0.30, COL_W * 0.14, COL_W * 0.18, COL_W * 0.19, COL_W * 0.19],
)
ext_fig = state["fig"] + 1
sub("Zero-Shot Cross-Hospital Generalization (CVC-ClinicDB)")
P(
    f"Across all 612 external CVC-ClinicDB frames (Table IX, Fig. {ext_fig}), relative "
    "pipeline rankings remain identical despite cross-device color and illumination shift. "
    "Pipeline F achieves 0.613 \u00b1 0.301 mean IoU and 0.876 precision, demonstrating strong "
    "specificity on unseen hardware, with residual errors concentrated in missed low-contrast "
    "flat lesions rather than false alarms."
)
table(
    "Zero-Shot Cross-Dataset Generalization on CVC-ClinicDB (612 Images)",
    [
        ["Pipeline", "IoU (Mean \u00b1 SD)", "Dice", "Prec.", "Rec."],
        ["Simple baseline", "0.174 \u00b1 0.158", "0.269", "0.182", "0.889"],
        ["C: B + morphology", "0.206 \u00b1 0.202", "0.302", "0.227", "0.787"],
        ["D: Logistic Regr.", "0.237 \u00b1 0.212", "0.341", "0.297", "0.664"],
        [
            "<b>F: U-Net (Final)</b>",
            "<b>0.613 \u00b1 0.301</b>",
            "<b>0.704</b>",
            "<b>0.876</b>",
            "<b>0.715</b>",
        ],
    ],
    [COL_W * 0.31, COL_W * 0.24, COL_W * 0.15, COL_W * 0.15, COL_W * 0.15],
)

figure(
    EXP / "external" / "examples.png",
    "Zero-shot CVC-ClinicDB predictions across five difficulty percentiles alongside ground truth.",
)
figure(
    EXP / "figures" / "noise_robustness.png",
    "Validation mean IoU under escalating Gaussian noise comparing Pipeline F, median-prefiltered "
    "Pipeline F, and classical Pipeline C.",
)
figure(
    EXP / "test" / "iou_distribution.png",
    "Per-image test IoU box-and-whisker distributions across all baselines and pipelines.",
)

fail_figs = wide(
    "wide_fail",
    [
        (
            EXP / "test" / "failures.png",
            "Automated failure-mode taxonomy across the 20 lowest-IoU test frames of each "
            "pipeline (uneven illumination, small polyp, missed polyp, over-segmentation, "
            "wrong boundary, fragmented mask).",
            0.85,
        ),
        (
            EXP / "figures" / "object_choice.png",
            "Confidence-based component selection on Pipeline F\u2019s worst test frame: the "
            "U-Net assigns high probability to the true polyp, but largest-area filtering "
            "selects a larger spurious region inside the endoscope UI inset (IoU 0.00). "
            "Selecting the highest-confidence component recovers the true polyp (IoU 0.80).",
            0.85,
        ),
        (
            EXP / "figures" / "failure_stages.png",
            "Stage-by-stage error trace on the worst uneven-illumination test case for "
            "Pipeline C (top) and Pipeline F (bottom), illustrating how largest-object "
            "filtering discards valid upstream detections.",
            0.96,
        ),
    ],
)

section("Failure Mode Analysis and Mitigation Strategies")
P(
    f"Sorting the 20 lowest-IoU test images of each pipeline via deterministic diagnostic "
    f"thresholds (<font face='Courier' size=8>configs/settings.json</font>, Fig. {fail_figs[0]}) "
    f"and tracing intermediate stage outputs (Fig. {fail_figs[2]}) identifies <b>uneven "
    f"illumination</b> as the primary failure mode across every paradigm (13/20 in C, 12/20 "
    f"in D, 9/20 in F), followed by diminutive polyps (&lt; 2% frame area). Crucially, "
    f"stage inspection reveals a shared downstream bottleneck: both Otsu in C and U-Net in F "
    f"frequently assign strong response to the true lesion, yet retaining the single "
    f"<b>largest connected component</b> discards the polyp whenever an illuminated mucosal "
    f"ridge or picture-in-picture navigation inset forms a larger contiguous region.",
    body_first,
)
P(
    f"Two targeted mitigations were implemented in <font face='Courier' size=8>"
    f"configs/pipeline_f.json</font> and validated strictly on the 140 validation frames to "
    f"preserve test-set integrity: (1) replacing largest-area selection with highest-mean-"
    f"probability selection (<font face='Courier' size=8>object_choice=\"confident\"</font>, "
    f"Fig. {fail_figs[1]}), which raises validation IoU from 0.7285 to 0.7308 and resolves "
    f"inset-induced failures (0.00 \u2192 0.80 IoU); and (2) enabling the 5\u00d75 median "
    f"prefilter under severe sensor noise. Both options remain configurable flags rather than "
    f"retroactive test-set edits, adhering to strict single-shot evaluation discipline."
)

section("System Deployment and Runtime Benchmarks")
table(
    "Stage-Level CPU Inference Latency Breakdown (Mean of 30 Frames, No GPU)",
    [
        ["Pipeline", "Per-Stage Latency Breakdown (ms)", "Total (ms)"],
        [
            "Pipeline C",
            "ROI 0.8, red channel 0.1, median 0.5, stretch 3.7, Otsu 0.8, morphology 3.8, "
            "morphometry 1.1",
            "10.8",
        ],
        [
            "Pipeline F",
            "Resize 0.1, U-Net forward pass 40.3, threshold &amp; morphology 3.6, "
            "morphometry 0.8",
            "44.7",
        ],
    ],
    [COL_W * 0.18, COL_W * 0.64, COL_W * 0.18],
    align_numbers=False,
)
P(
    "All pipeline parameters inherit cleanly through modular JSON descriptors in "
    "<font face='Courier' size=8>configs/</font>, with <font face='Courier' size=8>"
    "configs/final.json</font> binding production inference to Pipeline F. The CLI entry point "
    "(<font face='Courier' size=8>python src/run_pipeline.py image.jpg --output mask.png</font>) "
    "executes native-resolution loading, 512\u00d7512 inference, mask rescaling, morphometric "
    "measurement, and per-stage timing. Complementing CLI execution, an interactive Gradio "
    "web dashboard (<font face='Courier' size=8>python app/app.py</font>) visualizes blue "
    "prediction overlays against optional orange ground-truth contours, renders a complete "
    "intermediate stage gallery, and tabulates live IoU, Dice, precision, recall, and latency. "
    "At 44.7 ms per frame (~22.4 FPS) for Pipeline F and 10.8 ms (~92.6 FPS) for Pipeline C on "
    "a standard laptop CPU (Table X), both pipelines support responsive clinical frame review.",
    body_first,
)

section("Limitations, Ethical Considerations, and Conclusion")
bullets(
    [
        "<b>Clinical boundary.</b> This software is a research and computer-aided exploration "
        "prototype, not a certified medical diagnostic device; clinical authority must remain "
        "with the examining endoscopist, particularly given non-zero false-negative rates on "
        "small or flat lesions (7/300 in Kvasir-SEG; 17/20 worst cases in CVC-ClinicDB).",
        "<b>Dataset domain shift and annotation artifacts.</b> Training on a single clinical "
        "center reduces IoU under cross-hospital camera shift (0.756 \u2192 0.613), and minor "
        "JPEG compression speckles inside raw Kvasir-SEG masks inflate raw component-count "
        "discrepancies independently of segmentation quality.",
        "<b>Future directions.</b> Promising extensions include multi-center domain-generalized "
        "training, homomorphic illumination normalization for classical pipelines, validation "
        "of confidence-weighted component selection on an independent prospective test cohort, "
        "and temporal state consistency across continuous endoscopic video streams.",
    ]
)
P(
    "In summary, systematic benchmarking from classical digital image processing through "
    "deep encoder-decoder learning demonstrates that while ROI masking and morphological "
    "glare refinement substantially improve unsupervised segmentation, multi-scale learned "
    "representations are essential to resolve polyp-mucosa chromatic overlap in colonoscopy."
)

story.append(Paragraph("R<font size=8>EFERENCES</font>", h1))
for i, ref in enumerate(
    [
        "D. Jha, P. H. Smedsrud, M. A. Riegler, P. Halvorsen, T. de Lange, D. Johansen, and "
        "H. D. Johansen, \u201cKvasir-SEG: A segmented polyp dataset,\u201d in <i>Proc. Int. "
        "Conf. MultiMedia Modeling (MMM)</i>, LNCS 11962, 2020, pp. 451\u2013462.",
        "J. Bernal, F. J. S\u00e1nchez, G. Fern\u00e1ndez-Esparrach, D. Gil, C. Rodr\u00edguez, "
        "and F. Vilari\u00f1o, \u201cWM-DOVA maps for accurate polyp highlighting in "
        "colonoscopy: Validation vs. saliency maps from physicians,\u201d <i>Comput. Med. "
        "Imaging Graph.</i>, vol. 43, pp. 99\u2013111, 2015.",
        "R. C. Gonzalez and R. E. Woods, <i>Digital Image Processing</i>, 4th ed. Pearson, 2018.",
        "N. Otsu, \u201cA threshold selection method from gray-level histograms,\u201d <i>IEEE "
        "Trans. Syst., Man, Cybern.</i>, vol. 9, no. 1, pp. 62\u201366, 1979.",
        "O. Ronneberger, P. Fischer, and T. Brox, \u201cU-Net: Convolutional networks for "
        "biomedical image segmentation,\u201d in <i>Proc. MICCAI</i>, LNCS 9351, 2015, "
        "pp. 234\u2013241.",
        "K. Zuiderveld, \u201cContrast limited adaptive histogram equalization,\u201d in "
        "<i>Graphics Gems IV</i>, Academic Press, 1994, pp. 474\u2013485.",
        "J. Canny, \u201cA computational approach to edge detection,\u201d <i>IEEE Trans. "
        "Pattern Anal. Mach. Intell.</i>, vol. 8, no. 6, pp. 679\u2013698, 1986.",
        "F. Pedregosa <i>et al.</i>, \u201cScikit-learn: Machine learning in Python,\u201d "
        "<i>J. Mach. Learn. Res.</i>, vol. 12, pp. 2825\u20132830, 2011.",
        "G. Bradski, \u201cThe OpenCV library,\u201d <i>Dr. Dobb\u2019s J. Softw. Tools</i>, 2000.",
        "I. Loshchilov and F. Hutter, \u201cDecoupled weight decay regularization,\u201d in "
        "<i>Proc. ICLR</i>, 2019.",
        "F. Milletari, N. Navab, and S.-A. Ahmadi, \u201cV-Net: Fully convolutional neural "
        "networks for volumetric medical image segmentation,\u201d in <i>Proc. Int. Conf. 3D "
        "Vision (3DV)</i>, 2016, pp. 565\u2013571.",
        "B. Efron and R. J. Tibshirani, <i>An Introduction to the Bootstrap</i>. Chapman &amp; "
        "Hall, 1993.",
    ],
    start=1,
):
    story.append(Paragraph(f"[{i}]&nbsp;&nbsp;{ref}", refs_style))


def columns(top_used=0.0, first=False, title_h=0.0):
    height = BODY_H - top_used - title_h
    y = BOTTOM
    frames = []
    if first:
        frames.append(
            Frame(
                MARGIN_X,
                PAGE_H - TOP - title_h,
                FULL_W,
                title_h,
                id="title",
                leftPadding=0,
                rightPadding=0,
                topPadding=0,
                bottomPadding=0,
            )
        )
    frames += [
        Frame(
            MARGIN_X,
            y,
            COL_W,
            height,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        ),
        Frame(
            MARGIN_X + COL_W + GAP,
            y,
            COL_W,
            height,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        ),
    ]
    return frames


templates = [
    PageTemplate(
        "first",
        columns(first=True, title_h=1.80 * inch),
        onPage=footer,
        autoNextPageTemplate="body",
    ),
    PageTemplate("body", columns(), onPage=footer),
]
for name, items in WIDE.items():
    used = wide_height(items) + 6

    def on_page(canvas, doc, items=items, tname=name):
        RENDERED_WIDE.append((doc.page, tname))
        footer(canvas, doc)
        draw_wide(canvas, items)

    templates.append(
        PageTemplate(name, columns(top_used=used), onPage=on_page, autoNextPageTemplate="body")
    )

PLAN = dict(arg.split("=") for arg in sys.argv[4:])


class Doc(BaseDocTemplate):
    def handle_pageEnd(self):
        self.handle_nextPageTemplate(PLAN.get(str(self.page + 1), "body"))
        super().handle_pageEnd()


OUT.parent.mkdir(parents=True, exist_ok=True)
doc = Doc(
    str(OUT),
    pagesize=letter,
    leftMargin=MARGIN_X,
    rightMargin=MARGIN_X,
    topMargin=TOP,
    bottomMargin=BOTTOM,
    title="Polyp Segmentation: Benchmarking Classical Digital Image Processing Pipelines Against Pixel-Level and U-Net Architectures in Colonoscopy",
    author="Salah Saber",
)
doc.addPageTemplates(templates)
doc.build(story)
print(f"Written {OUT} | Total pages: {doc.page} | Wide templates rendered: {RENDERED_WIDE} | Expected: {list(WIDE.keys())}")
