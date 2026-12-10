"""
Visual check of the tissue segmentation of scripts/residual_prediction_tissueseg.py: one PDF
with one page per pre-operative exam of the residual glioma dataset
(<data_dir>/<patient>/preop/), default <data_dir>/tissueseg_visualization.pdf.

A page has one row per axial slice (-n_slices, default 5) and five columns, left to right:

    t1c | flair | wm_pbmap | gm_pbmap | csf_pbmap

The first column is the t1c, for an exam without one the native t1; the second column is the
flair, for an exam without one the t2 (ANATOMY_COLUMNS). A column whose images are all
missing stays empty. The column of the image the tissue segmentation was registered to is
marked in the column title: input_modality of <data_dir>/tissueseg_manifest.csv, for an exam
that is not in the manifest the first existing image of INPUT_MODALITY_PRIORITY, the rule of
residual_prediction_tissueseg.py.

Slices: equally spaced within the axial extent of preop/brain_mask.nii.gz (the outermost
sixth on either side is left out for five slices), most inferior slice in the top row. The
panels are cropped to the in-plane bounding box of the brain mask.

Display: every volume is reoriented to LAS by its header and drawn in radiological view (the
patient's right on the left, anterior up). The images are drawn in gray from 0 to the
-window_percentile of their non-zero voxels, the probability maps in gray from 0 to 1.
-tumor_contour outlines preop/tumor.nii.gz, the region the registration ignored, on every
panel.

An exam that cannot be drawn (missing brain mask or probability map, volumes on different
grids) gets a page with the error, so that the PDF always has one page per exam.
"""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from loguru import logger
from matplotlib.backends.backend_pdf import PdfPages
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
from numpy.typing import NDArray

DEFAULT_DATA_DIR = (
    "/mnt/Drive4/lucas/residual_tumor_prediction/residual_glioma_dataset_nowarp_v1.0"
)
EXAM_FOLDER = "preop"
BRAIN_MASK_FILE_NAME = "brain_mask.nii.gz"
TUMOR_FILE_NAME = "tumor.nii.gz"
PBMAP_FILE_NAME = "{tissue}_pbmap.nii.gz"
TISSUES = ("wm", "gm", "csf")
# Per image column the modalities in order of preference, the first that exists is drawn.
ANATOMY_COLUMNS = (("t1c", "t1"), ("flair", "t2"))
MANIFEST_FILE_NAME = "tissueseg_manifest.csv"
# Rule of residual_prediction_tissueseg.py, used for exams that are not in the manifest.
INPUT_MODALITY_PRIORITY = ("t1c", "t1", "flair", "t2")
DEFAULT_OUTPUT_FILE_NAME = "tissueseg_visualization.pdf"

TARGET_AXCODES = ("L", "A", "S")
DEFAULT_N_SLICES = 5
DEFAULT_WINDOW_PERCENTILE = 99.5

# Panel: width (left-right) to height (anterior-posterior) of the crop window, in voxels.
PANEL_ASPECT = (4, 5)
CROP_MARGIN = 4  # voxels around the bounding box of the brain mask
PANEL_GAP = 3  # mosaic pixels between two panels
GAP_VALUE = 255  # white, as the page

# Page layout in inches (A4 portrait).
PAGE_SIZE = (8.27, 11.69)
MOSAIC_LEFT = 0.75
MOSAIC_WIDTH = 7.1
MOSAIC_TOP_MARGIN = 0.95
TUMOR_CONTOUR_COLOR = "#ff3030"


@dataclass
class Page:
    """What the main process needs to draw the page of one exam."""

    patient_id: str
    error: str = ""
    mosaic: Optional[NDArray] = None  # uint8, (rows, columns) of panels with gaps
    tumor_mosaic: Optional[NDArray] = None  # bool, same shape, with -tumor_contour
    column_titles: List[str] = field(default_factory=list)
    slice_indices: List[int] = field(default_factory=list)
    panel_shape: Tuple[int, int] = (0, 0)  # (height, width) of one panel in mosaic pixels


def load_oriented(path: Path) -> NDArray:
    """A volume reoriented to TARGET_AXCODES by its header, float32."""
    image = nib.load(str(path))
    data = np.asarray(image.dataobj, dtype=np.float32)
    transform = ornt_transform(io_orientation(image.affine), axcodes2ornt(TARGET_AXCODES))
    return apply_orientation(data, transform)


def display_window(image: NDArray, percentile: float) -> float:
    """Upper display limit: the percentile of the non-zero voxels, 1.0 for an empty volume."""
    inside = image[image > 0]
    return float(np.percentile(inside, percentile)) if inside.size else 1.0


def slice_indices(brain_mask: NDArray, n_slices: int) -> List[int]:
    """n_slices axial slices equally spaced within the axial extent of the brain mask."""
    occupied = np.flatnonzero(brain_mask.any(axis=(0, 1)))
    z_low, z_high = int(occupied[0]), int(occupied[-1])
    return [
        int(round(z_low + (z_high - z_low) * i / (n_slices + 1))) for i in range(1, n_slices + 1)
    ]


def crop_window(brain_mask: NDArray) -> Tuple[int, int, int, int]:
    """
    In-plane crop window (x0, y0, width, height) of an LAS volume: the bounding box of the
    brain mask over all slices plus CROP_MARGIN, grown around its centre to PANEL_ASPECT. It
    may reach beyond the volume.
    """
    xs = np.flatnonzero(brain_mask.any(axis=(1, 2)))
    ys = np.flatnonzero(brain_mask.any(axis=(0, 2)))
    box_width = int(xs[-1] - xs[0]) + 1 + 2 * CROP_MARGIN
    box_height = int(ys[-1] - ys[0]) + 1 + 2 * CROP_MARGIN
    aspect_width, aspect_height = PANEL_ASPECT
    units = max(-(-box_width // aspect_width), -(-box_height // aspect_height))
    width, height = units * aspect_width, units * aspect_height
    x0 = int(round((xs[0] + xs[-1] + 1) / 2 - width / 2))
    y0 = int(round((ys[0] + ys[-1] + 1) / 2 - height / 2))
    return x0, y0, width, height


def axial_panel(volume: NDArray, z: int, window: Tuple[int, int, int, int]) -> NDArray:
    """The crop window of an axial slice of an LAS volume in radiological view (the
    patient's right on the left, anterior up), zero where the window leaves the volume."""
    x0, y0, width, height = window
    plane = np.zeros((width, height), dtype=volume.dtype)
    x_low, x_high = max(x0, 0), min(x0 + width, volume.shape[0])
    y_low, y_high = max(y0, 0), min(y0 + height, volume.shape[1])
    plane[x_low - x0 : x_high - x0, y_low - y0 : y_high - y0] = volume[
        x_low:x_high, y_low:y_high, z
    ]
    return np.rot90(plane)


def to_uint8(panel: NDArray, vmax: float) -> NDArray:
    return np.rint(np.clip(panel / vmax, 0.0, 1.0) * 255.0).astype(np.uint8)


def load_page(
    patient_id: str,
    data_dir: Path,
    registration_inputs: Dict[str, str],
    n_slices: int,
    window_percentile: float,
    tumor_contour: bool,
) -> Page:
    """Loads one exam and composes its mosaic. Never raises, a failure is returned as the
    page's error."""
    page = Page(patient_id=patient_id)
    exam_dir = data_dir / patient_id / EXAM_FOLDER
    try:
        brain_mask_file = exam_dir / BRAIN_MASK_FILE_NAME
        if not brain_mask_file.exists():
            raise FileNotFoundError(f"no {BRAIN_MASK_FILE_NAME} in {exam_dir}")
        brain_mask = load_oriented(brain_mask_file) > 0.5
        if not brain_mask.any():
            raise ValueError(f"{brain_mask_file} is empty")

        # (column title, file, upper display limit; None: the percentile window) per column.
        registration_input = registration_inputs.get(patient_id, "")
        columns: List[Tuple[str, Optional[Path], Optional[float]]] = []
        for modalities in ANATOMY_COLUMNS:
            modality = next(
                (m for m in modalities if (exam_dir / f"{m}.nii.gz").exists()), None
            )
            if modality is None:
                columns.append((f"no {' / '.join(modalities)}", None, None))
                continue
            title = modality
            if modality == registration_input:
                title += " (registration input)"
            columns.append((title, exam_dir / f"{modality}.nii.gz", None))
        for tissue in TISSUES:
            pbmap_file = exam_dir / PBMAP_FILE_NAME.format(tissue=tissue)
            if not pbmap_file.exists():
                raise FileNotFoundError(f"no {pbmap_file.name} in {exam_dir}")
            columns.append((f"{tissue} pbmap", pbmap_file, 1.0))

        page.slice_indices = slice_indices(brain_mask, n_slices)
        window = crop_window(brain_mask)
        _, _, panel_width, panel_height = window
        page.panel_shape = (panel_height, panel_width)
        page.column_titles = [title for title, _, _ in columns]

        mosaic_shape = (
            n_slices * panel_height + (n_slices - 1) * PANEL_GAP,
            len(columns) * panel_width + (len(columns) - 1) * PANEL_GAP,
        )
        mosaic = np.full(mosaic_shape, GAP_VALUE, dtype=np.uint8)
        tumor_mosaic = np.zeros(mosaic_shape, dtype=bool)

        tumor: Optional[NDArray] = None
        if tumor_contour:
            tumor_file = exam_dir / TUMOR_FILE_NAME
            if not tumor_file.exists():
                raise FileNotFoundError(f"no {TUMOR_FILE_NAME} in {exam_dir}")
            tumor = load_oriented(tumor_file) > 0.5
            if tumor.shape != brain_mask.shape:
                raise ValueError(
                    f"{tumor_file.name} has shape {tumor.shape}, the brain mask {brain_mask.shape}"
                )

        for j, (_, volume_file, vmax) in enumerate(columns):
            if volume_file is None:
                continue
            volume = load_oriented(volume_file)
            if volume.shape != brain_mask.shape:
                raise ValueError(
                    f"{volume_file.name} has shape {volume.shape}, the brain mask {brain_mask.shape}"
                )
            if vmax is None:
                vmax = display_window(volume, window_percentile)
            left = j * (panel_width + PANEL_GAP)
            for i, z in enumerate(page.slice_indices):
                top = i * (panel_height + PANEL_GAP)
                target = (slice(top, top + panel_height), slice(left, left + panel_width))
                mosaic[target] = to_uint8(axial_panel(volume, z, window), vmax)
                if tumor is not None:
                    tumor_mosaic[target] = axial_panel(tumor, z, window)

        page.mosaic = mosaic
        if tumor is not None:
            page.tumor_mosaic = tumor_mosaic
    except Exception as e:
        page.error = " ".join(f"{type(e).__name__}: {e}".split())
    return page


def draw_page(pdf: PdfPages, page: Page, registration_input: str, tumor_contour: bool) -> None:
    """Adds the page of one exam to the PDF."""
    page_width, page_height = PAGE_SIZE
    fig = plt.figure(figsize=PAGE_SIZE)
    fig.text(
        MOSAIC_LEFT / page_width,
        1.0 - 0.36 / page_height,
        page.patient_id,
        fontsize=14,
        fontweight="bold",
        va="center",
    )
    if page.mosaic is None:
        fig.text(
            MOSAIC_LEFT / page_width,
            1.0 - 1.0 / page_height,
            f"Could not be drawn:\n{page.error}",
            fontsize=9,
            va="top",
            color="#b00020",
            wrap=True,
        )
        pdf.savefig(fig)
        plt.close(fig)
        return

    subtitle = f"registration input: {registration_input or 'unknown'}   |   radiological view (patient's right on the left)"
    if tumor_contour:
        subtitle += "   |   red: tumor mask"
    fig.text(
        MOSAIC_LEFT / page_width,
        1.0 - 0.6 / page_height,
        subtitle,
        fontsize=7.5,
        va="center",
        color="#444444",
    )

    n_rows, n_columns = page.mosaic.shape
    mosaic_height = MOSAIC_WIDTH * n_rows / n_columns
    ax = fig.add_axes(
        (
            MOSAIC_LEFT / page_width,
            1.0 - (MOSAIC_TOP_MARGIN + mosaic_height) / page_height,
            MOSAIC_WIDTH / page_width,
            mosaic_height / page_height,
        )
    )
    # interpolation "none": the PDF holds the mosaic at its voxel resolution.
    ax.imshow(page.mosaic, cmap="gray", vmin=0, vmax=255, interpolation="none", aspect="auto")
    if page.tumor_mosaic is not None and page.tumor_mosaic.any():
        ax.contour(page.tumor_mosaic, levels=[0.5], colors=TUMOR_CONTOUR_COLOR, linewidths=0.4)
    ax.set_axis_off()

    panel_height, panel_width = page.panel_shape
    for j, title in enumerate(page.column_titles):
        x = j * (panel_width + PANEL_GAP) + panel_width / 2 - 0.5
        ax.text(x, -0.5 - 0.02 * panel_height, title, fontsize=8.5, ha="center", va="bottom")
        if title.startswith("no "):
            y = n_rows / 2 - 0.5
            ax.text(x, y, "not available", fontsize=8, ha="center", va="center", color="#888888")
    for i, z in enumerate(page.slice_indices):
        y = i * (panel_height + PANEL_GAP) + panel_height / 2 - 0.5
        ax.text(
            -0.5 - 0.04 * panel_width, y, f"z = {z}", fontsize=8, ha="right", va="center"
        )

    pdf.savefig(fig)
    plt.close(fig)


def read_registration_inputs(
    manifest_file: Path, data_dir: Path, patient_ids: List[str]
) -> Dict[str, str]:
    """patient -> input modality of the tissue segmentation: the one of the manifest, for a
    patient that is not in it the first existing image of INPUT_MODALITY_PRIORITY."""
    inputs: Dict[str, str] = {}
    if manifest_file.exists():
        with open(manifest_file, newline="") as f:
            inputs = {row["patient_id"]: row["input_modality"] for row in csv.DictReader(f)}
    else:
        logger.warning(
            f"No {manifest_file}, the registration input is taken from the priority "
            f"{' > '.join(INPUT_MODALITY_PRIORITY)}."
        )
    for patient_id in patient_ids:
        if not inputs.get(patient_id):
            exam_dir = data_dir / patient_id / EXAM_FOLDER
            inputs[patient_id] = next(
                (m for m in INPUT_MODALITY_PRIORITY if (exam_dir / f"{m}.nii.gz").exists()), ""
            )
    return inputs


if __name__ == "__main__":
    # Example:
    # python scripts/visualize_residual_prediction_tissueseg.py
    # python scripts/visualize_residual_prediction_tissueseg.py -patients Brigham1100 -output /tmp/check.pdf
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-data_dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help="Dataset directory with one folder per patient.",
    )
    parser.add_argument(
        "-patients",
        type=str,
        nargs="+",
        default=None,
        help="Patient folders to draw. Default: all patients with a preop folder.",
    )
    parser.add_argument(
        "-output",
        type=str,
        default=None,
        help=f"PDF file. Default: <data_dir>/{DEFAULT_OUTPUT_FILE_NAME}.",
    )
    parser.add_argument(
        "-n_slices", type=int, default=DEFAULT_N_SLICES, help="Axial slices per exam."
    )
    parser.add_argument(
        "-window_percentile",
        type=float,
        default=DEFAULT_WINDOW_PERCENTILE,
        help="Display window of the images: black at 0, white at this percentile of the "
        f"non-zero voxels (default {DEFAULT_WINDOW_PERCENTILE:g}).",
    )
    parser.add_argument(
        "-tumor_contour",
        action="store_true",
        help=f"Outline preop/{TUMOR_FILE_NAME} on every panel.",
    )
    parser.add_argument("-workers", type=int, default=8, help="Exams loaded in parallel.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    output_file = (
        Path(args.output).resolve()
        if args.output is not None
        else data_dir / DEFAULT_OUTPUT_FILE_NAME
    )
    if args.n_slices < 1:
        sys.exit("-n_slices must be at least 1.")

    if args.patients is not None:
        patient_ids = args.patients
        missing = [p for p in patient_ids if not (data_dir / p / EXAM_FOLDER).is_dir()]
        if missing:
            sys.exit(f"No {EXAM_FOLDER} folder in {data_dir} for: {', '.join(missing)}")
    else:
        patient_ids = sorted(
            p.name for p in data_dir.iterdir() if (p / EXAM_FOLDER).is_dir()
        )
    if not patient_ids:
        sys.exit(f"No patient with a {EXAM_FOLDER} folder in {data_dir}.")

    registration_inputs = read_registration_inputs(
        data_dir / MANIFEST_FILE_NAME, data_dir, patient_ids
    )
    logger.info(f"Drawing {len(patient_ids)} exams of {data_dir} into {output_file}.")

    load = partial(
        load_page,
        data_dir=data_dir,
        registration_inputs=registration_inputs,
        n_slices=args.n_slices,
        window_percentile=args.window_percentile,
        tumor_contour=args.tumor_contour,
    )
    # Written under a partial name, so that a PDF under its final name is always complete.
    output_file.parent.mkdir(parents=True, exist_ok=True)
    partial_file = output_file.with_name(output_file.name + ".partial")
    failed: List[str] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, PdfPages(str(partial_file)) as pdf:
        # pool.map returns the pages in the order of patient_ids.
        for n, page in enumerate(pool.map(load, patient_ids), start=1):
            draw_page(
                pdf, page, registration_inputs.get(page.patient_id, ""), args.tumor_contour
            )
            if page.error:
                failed.append(page.patient_id)
                logger.error(f"{page.patient_id}: {page.error}")
            if n % 50 == 0 or n == len(patient_ids):
                logger.info(f"[{n}/{len(patient_ids)}] pages written.")
    partial_file.replace(output_file)

    logger.info(
        f"Finished: {len(patient_ids)} pages, {len(failed)} of them error pages. PDF: {output_file}"
    )
    if failed:
        logger.error(f"Could not be drawn: {', '.join(failed)}")
        sys.exit(1)
