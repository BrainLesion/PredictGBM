"""
Visual check of the resectability maps of scripts/process_resectability_map.py: one PDF with
a cover page and one page per pre-operative exam of the residual glioma dataset
(<data_dir>/<patient>/preop/), default <data_dir>/resectability_map_visualization.pdf.

A page has one row per axial slice (-n_slices, default 5) and five columns, left to right:

    t1c | flair | resectability_map_affine | resectability_map_syn | syn map on the image

The first column is the t1c, for an exam without one the native t1; the second column is the
flair, for an exam without one the t2. The last column is the SyN map blended over the image
the atlas was registered to (the first existing image of INPUT_MODALITY_PRIORITY, the rule of
process_resectability_map.py), which is marked in its column title.

Maps: colour from score 1 to 4 (colour bar at the bottom of the page), black where the score
is below 1, i.e. where the exam has no score. The two map columns carry the outline of
preop/brain_mask.nii.gz in white, so that black inside the outline is brain without a score.
Every panel carries the outline of preop/tumor.nii.gz in red (the region the SyN step
ignored) unless -no_tumor_contour is given.

Slices: equally spaced within the axial extent of the brain mask, most inferior slice in the
top row; the slice closest to the largest axial cross-section of the tumor is moved onto it
and marked. The panels are cropped to the in-plane bounding box of the brain mask. Every
volume is reoriented to LAS by its header and drawn in radiological view (the patient's right
on the left, anterior up).

The header of a page lists, inside the brain mask, the share of voxels with a score below 1
and the mean absolute difference between the affine and the SyN map, and inside the tumor the
mean score and the share of voxels with a score below 1.

Exams: all (default), the ones of -patients, or with -n_sample a stratified random sample of
them: strata are cohort x registration input x tumor type (column "tumor" of
<data_dir>/included_patients.csv, if the file exists), every stratum gets at least
MIN_PER_STRATUM exams and the rest is allocated proportionally to the stratum sizes.
-extra_patients appends further exams after the sample, marked as such. The cover page lists
the strata with their sizes and the drawn exams.

An exam that cannot be drawn (missing file, volumes on different grids) gets a page with the
error, so that the PDF always has one page per exam.
"""

import argparse
import csv
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from numpy.typing import NDArray

# Same slice selection, cropping, orientation and page layout as the tissue segmentation PDF.
from visualize_residual_prediction_tissueseg import (
    ANATOMY_COLUMNS,
    BRAIN_MASK_FILE_NAME,
    DEFAULT_DATA_DIR,
    DEFAULT_N_SLICES,
    DEFAULT_WINDOW_PERCENTILE,
    EXAM_FOLDER,
    GAP_VALUE,
    INPUT_MODALITY_PRIORITY,
    MOSAIC_LEFT,
    MOSAIC_TOP_MARGIN,
    MOSAIC_WIDTH,
    PAGE_SIZE,
    PANEL_GAP,
    TUMOR_CONTOUR_COLOR,
    TUMOR_FILE_NAME,
    axial_panel,
    crop_window,
    display_window,
    load_oriented,
    slice_indices,
    to_uint8,
)

MAP_FILE_NAME = "resectability_map_{stage}.nii.gz"
STAGES = ("affine", "syn")
STAGE_TITLES = {"affine": "affine", "syn": "SyN"}
PATIENT_TABLE_FILE_NAME = "included_patients.csv"
TUMOR_TYPE_COLUMN = "tumor"
DEFAULT_OUTPUT_FILE_NAME = "resectability_map_visualization.pdf"

# Scores are in [1, 4]; a value below MIN_SCORE (the interpolated rim, 0 outside) is no score.
MIN_SCORE = 1.0
MAX_SCORE = 4.0
SCORE_COLORMAP = "viridis"
BLEND_ALPHA = 0.5  # weight of the map colour over the image in the last column
BRAIN_CONTOUR_COLOR = "#ffffff"

COHORT_PREFIXES = ("Brigham", "Director", "LumierePatient", "Rotterdam", "UCSF")
MIN_PER_STRATUM = 2
DEFAULT_SEED = 0


@dataclass
class Page:
    """What the main process needs to draw the page of one exam."""

    patient_id: str
    error: str = ""
    mosaic: Optional[NDArray] = None  # uint8, (rows, columns, 3) of panels with gaps
    tumor_mosaic: Optional[NDArray] = None  # bool, (rows, columns), all panels
    brain_mosaic: Optional[NDArray] = None  # bool, (rows, columns), the two map columns
    column_titles: List[str] = field(default_factory=list)
    slice_labels: List[str] = field(default_factory=list)
    panel_shape: Tuple[int, int] = (0, 0)  # (height, width) of one panel in mosaic pixels
    registration_input: str = ""
    stats: str = ""  # one header line per map


def cohort_of(patient_id: str) -> str:
    return next((c for c in COHORT_PREFIXES if patient_id.startswith(c)), "other")


def registration_input_of(exam_dir: Path) -> str:
    """The image the atlas was registered to, the rule of process_resectability_map.py."""
    return next(
        (m for m in INPUT_MODALITY_PRIORITY if (exam_dir / f"{m}.nii.gz").exists()), ""
    )


def read_tumor_types(data_dir: Path) -> Dict[str, str]:
    """patient -> tumor type of the patient table, empty if the table does not exist."""
    table_file = data_dir / PATIENT_TABLE_FILE_NAME
    if not table_file.exists():
        logger.warning(f"No {table_file}, the tumor type is not used.")
        return {}
    with open(table_file, newline="") as f:
        return {row["patient_id"]: row.get(TUMOR_TYPE_COLUMN, "") for row in csv.DictReader(f)}


def allocate(sizes: Dict[Tuple[str, ...], int], n_sample: int) -> Dict[Tuple[str, ...], int]:
    """
    Exams to draw per stratum: at least MIN_PER_STRATUM (or the whole stratum), the rest
    proportional to the stratum sizes, n_sample in total where the strata allow it.
    """
    total = sum(sizes.values())
    if n_sample >= total:
        return dict(sizes)
    keys = sorted(sizes)
    ideal = {k: n_sample * sizes[k] / total for k in keys}
    floor = {k: min(sizes[k], MIN_PER_STRATUM) for k in keys}
    counts = {k: min(sizes[k], max(floor[k], int(ideal[k]))) for k in keys}
    while sum(counts.values()) < n_sample:
        key = max((k for k in keys if counts[k] < sizes[k]), key=lambda k: ideal[k] - counts[k])
        counts[key] += 1
    while sum(counts.values()) > n_sample:
        candidates = [k for k in keys if counts[k] > floor[k]] or [k for k in keys if counts[k] > 0]
        key = min(candidates, key=lambda k: ideal[k] - counts[k])
        counts[key] -= 1
    return counts


def stratified_sample(
    strata: Dict[str, Tuple[str, ...]], n_sample: int, seed: int
) -> Tuple[List[str], Dict[Tuple[str, ...], Tuple[int, int]]]:
    """
    Draws n_sample patients, see allocate. Returns the patients in the order of the strata
    and per stratum (size, number drawn).
    """
    members: Dict[Tuple[str, ...], List[str]] = {}
    for patient_id in sorted(strata):
        members.setdefault(strata[patient_id], []).append(patient_id)
    counts = allocate({k: len(v) for k, v in members.items()}, n_sample)
    rng = random.Random(seed)
    sample: List[str] = []
    for key in sorted(members):
        sample.extend(sorted(rng.sample(members[key], counts[key])))
    return sample, {k: (len(members[k]), counts[k]) for k in sorted(members)}


def displayed_slices(brain_mask: NDArray, tumor: NDArray, n_slices: int) -> Tuple[List[int], int]:
    """
    The equally spaced slices of the tissue segmentation PDF, the one closest to the largest
    axial cross-section of the tumor moved onto it. Returns the slices and the position of
    the tumor slice in them (-1 for an empty tumor mask).
    """
    indices = slice_indices(brain_mask, n_slices)
    tumor_area = tumor.sum(axis=(0, 1))
    if not tumor_area.any():
        return indices, -1
    z_tumor = int(np.argmax(tumor_area))
    position = int(np.argmin([abs(z - z_tumor) for z in indices]))
    indices[position] = z_tumor
    return indices, position


def score_colors(panel: NDArray) -> NDArray:
    """uint8 RGB of a map panel: the colour map from MIN_SCORE to MAX_SCORE, black below."""
    colormap = matplotlib.colormaps[SCORE_COLORMAP]
    normalised = np.clip((panel - MIN_SCORE) / (MAX_SCORE - MIN_SCORE), 0.0, 1.0)
    colors = np.rint(colormap(normalised)[..., :3] * 255.0).astype(np.uint8)
    colors[panel < MIN_SCORE] = 0
    return colors


def blend(image_panel: NDArray, map_panel: NDArray) -> NDArray:
    """uint8 RGB of the image (uint8 gray) with the map colour blended in where there is a score."""
    gray = np.repeat(image_panel[..., None], 3, axis=-1).astype(np.float32)
    colors = score_colors(map_panel).astype(np.float32)
    blended = (1.0 - BLEND_ALPHA) * gray + BLEND_ALPHA * colors
    has_score = (map_panel >= MIN_SCORE)[..., None]
    return np.rint(np.where(has_score, blended, gray)).astype(np.uint8)


def load_page(
    patient_id: str,
    data_dir: Path,
    n_slices: int,
    window_percentile: float,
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

        def load(file_name: str) -> NDArray:
            file = exam_dir / file_name
            if not file.exists():
                raise FileNotFoundError(f"no {file_name} in {exam_dir}")
            volume = load_oriented(file)
            if volume.shape != brain_mask.shape:
                raise ValueError(
                    f"{file_name} has shape {volume.shape}, the brain mask {brain_mask.shape}"
                )
            return volume

        tumor = load(TUMOR_FILE_NAME) > 0.5
        maps = {stage: load(MAP_FILE_NAME.format(stage=stage)) for stage in STAGES}

        page.registration_input = registration_input_of(exam_dir)
        if not page.registration_input:
            raise FileNotFoundError(f"none of {', '.join(INPUT_MODALITY_PRIORITY)} in {exam_dir}")

        # Image columns: (modality or None, uint8 display window).
        images: Dict[str, NDArray] = {}
        column_modalities: List[Optional[str]] = []
        for modalities in ANATOMY_COLUMNS:
            modality = next((m for m in modalities if (exam_dir / f"{m}.nii.gz").exists()), None)
            column_modalities.append(modality)
            if modality is not None:
                images[modality] = load(f"{modality}.nii.gz")
        if page.registration_input not in images:
            images[page.registration_input] = load(f"{page.registration_input}.nii.gz")
        windows = {m: display_window(v, window_percentile) for m, v in images.items()}

        page.column_titles = [
            modality if modality is not None else f"no {' / '.join(modalities)}"
            for modality, modalities in zip(column_modalities, ANATOMY_COLUMNS)
        ]
        page.column_titles += [f"{STAGE_TITLES[stage]} map" for stage in STAGES]
        page.column_titles.append(f"SyN map on {page.registration_input} (registration input)")
        n_columns = len(page.column_titles)

        indices, tumor_position = displayed_slices(brain_mask, tumor, n_slices)
        page.slice_labels = [
            f"z = {z}" + ("\n(tumor)" if i == tumor_position else "") for i, z in enumerate(indices)
        ]
        window = crop_window(brain_mask)
        _, _, panel_width, panel_height = window
        page.panel_shape = (panel_height, panel_width)

        mosaic_shape = (
            n_slices * panel_height + (n_slices - 1) * PANEL_GAP,
            n_columns * panel_width + (n_columns - 1) * PANEL_GAP,
        )
        mosaic = np.full(mosaic_shape + (3,), GAP_VALUE, dtype=np.uint8)
        tumor_mosaic = np.zeros(mosaic_shape, dtype=bool)
        brain_mosaic = np.zeros(mosaic_shape, dtype=bool)

        for i, z in enumerate(indices):
            top = i * (panel_height + PANEL_GAP)
            tumor_panel = axial_panel(tumor, z, window)
            brain_panel = axial_panel(brain_mask, z, window)
            gray = {
                m: to_uint8(axial_panel(v, z, window), windows[m]) for m, v in images.items()
            }
            map_panels = {stage: axial_panel(maps[stage], z, window) for stage in STAGES}

            panels: List[Optional[NDArray]] = [
                np.repeat(gray[m][..., None], 3, axis=-1) if m is not None else None
                for m in column_modalities
            ]
            panels += [score_colors(map_panels[stage]) for stage in STAGES]
            panels.append(blend(gray[page.registration_input], map_panels["syn"]))

            for j, panel in enumerate(panels):
                if panel is None:
                    continue
                left = j * (panel_width + PANEL_GAP)
                target = (slice(top, top + panel_height), slice(left, left + panel_width))
                mosaic[target] = panel
                tumor_mosaic[target] = tumor_panel
                if len(column_modalities) <= j < len(column_modalities) + len(STAGES):
                    brain_mosaic[target] = brain_panel

        tumor_in_brain = tumor & brain_mask
        stats = []
        for stage in STAGES:
            text = (
                f"{STAGE_TITLES[stage]}: brain below 1 "
                f"{100.0 * float((maps[stage][brain_mask] < MIN_SCORE).mean()):.2f} %"
            )
            if tumor_in_brain.any():
                values = maps[stage][tumor_in_brain]
                text += (
                    f", tumor mean score {float(values.mean()):.2f}, tumor below 1 "
                    f"{100.0 * float((values < MIN_SCORE).mean()):.2f} %"
                )
            stats.append(text)
        difference = np.abs(maps["affine"] - maps["syn"])[brain_mask]
        stats[-1] += f"   |   mean |affine - SyN| in brain {float(difference.mean()):.3f}"
        page.stats = "\n".join(stats)

        page.mosaic = mosaic
        page.tumor_mosaic = tumor_mosaic
        page.brain_mosaic = brain_mosaic
    except Exception as e:
        page.error = " ".join(f"{type(e).__name__}: {e}".split())
    return page


def draw_page(pdf: PdfPages, page: Page, description: str, tumor_contour: bool) -> None:
    """Adds the page of one exam to the PDF. description: stratum of the exam."""
    page_width, page_height = PAGE_SIZE
    fig = plt.figure(figsize=PAGE_SIZE)
    fig.text(
        MOSAIC_LEFT / page_width,
        1.0 - 0.3 / page_height,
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

    legend = "radiological view (patient's right on the left)   |   white: brain mask"
    if tumor_contour:
        legend += "   |   red: tumor mask"
    for line, text in enumerate([description] + page.stats.split("\n")):
        fig.text(
            MOSAIC_LEFT / page_width,
            1.0 - (0.5 + 0.13 * line) / page_height,
            text,
            fontsize=6.5,
            va="center",
            color="#444444",
        )

    n_rows, n_columns = page.mosaic.shape[:2]
    mosaic_height = MOSAIC_WIDTH * n_rows / n_columns
    mosaic_bottom = MOSAIC_TOP_MARGIN + mosaic_height
    ax = fig.add_axes(
        (
            MOSAIC_LEFT / page_width,
            1.0 - mosaic_bottom / page_height,
            MOSAIC_WIDTH / page_width,
            mosaic_height / page_height,
        )
    )
    # interpolation "none": the PDF holds the mosaic at its voxel resolution.
    ax.imshow(page.mosaic, interpolation="none", aspect="auto")
    if page.brain_mosaic is not None and page.brain_mosaic.any():
        ax.contour(page.brain_mosaic, levels=[0.5], colors=BRAIN_CONTOUR_COLOR, linewidths=0.3)
    if tumor_contour and page.tumor_mosaic is not None and page.tumor_mosaic.any():
        ax.contour(page.tumor_mosaic, levels=[0.5], colors=TUMOR_CONTOUR_COLOR, linewidths=0.4)
    ax.set_axis_off()

    panel_height, panel_width = page.panel_shape
    for j, title in enumerate(page.column_titles):
        x = j * (panel_width + PANEL_GAP) + panel_width / 2 - 0.5
        ax.text(x, -0.5 - 0.02 * panel_height, title, fontsize=6.5, ha="center", va="bottom")
        if title.startswith("no "):
            y = n_rows / 2 - 0.5
            ax.text(x, y, "not available", fontsize=8, ha="center", va="center", color="#888888")
    for i, label in enumerate(page.slice_labels):
        y = i * (panel_height + PANEL_GAP) + panel_height / 2 - 0.5
        ax.text(-0.5 - 0.04 * panel_width, y, label, fontsize=7.5, ha="right", va="center")

    # Colour bar under the two map columns.
    column_width = MOSAIC_WIDTH / len(page.column_titles)
    colorbar_ax = fig.add_axes(
        (
            (MOSAIC_LEFT + 2 * column_width) / page_width,
            1.0 - (mosaic_bottom + 0.3) / page_height,
            2 * column_width / page_width,
            0.1 / page_height,
        )
    )
    colorbar = fig.colorbar(
        ScalarMappable(norm=Normalize(MIN_SCORE, MAX_SCORE), cmap=SCORE_COLORMAP),
        cax=colorbar_ax,
        orientation="horizontal",
        ticks=[1, 2, 3, 4],
    )
    colorbar.ax.tick_params(labelsize=7, length=2)
    colorbar.set_label("resectability score (black: below 1, no score)", fontsize=7)
    fig.text(
        MOSAIC_LEFT / page_width,
        1.0 - (mosaic_bottom + 0.9) / page_height,
        legend,
        fontsize=6.5,
        va="center",
        color="#444444",
    )

    pdf.savefig(fig)
    plt.close(fig)


def draw_cover(
    pdf: PdfPages,
    data_dir: Path,
    lines: List[str],
) -> None:
    """Adds the cover page: what the PDF shows and which exams were drawn."""
    page_width, page_height = PAGE_SIZE
    fig = plt.figure(figsize=PAGE_SIZE)
    fig.text(
        MOSAIC_LEFT / page_width,
        1.0 - 0.6 / page_height,
        "Resectability maps on the pre-operative exams",
        fontsize=14,
        fontweight="bold",
        va="center",
    )
    fig.text(
        MOSAIC_LEFT / page_width,
        1.0 - 0.95 / page_height,
        "\n".join([str(data_dir), ""] + lines),
        fontsize=7.5,
        va="top",
        family="monospace",
        linespacing=1.35,
    )
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    # Example:
    # python scripts/visualize_resectability_map.py
    # python scripts/visualize_resectability_map.py -n_sample 100 -output /tmp/check.pdf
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
        help="Patient folders to draw (or to sample from). Default: all patients with a preop folder.",
    )
    parser.add_argument(
        "-n_sample",
        type=int,
        default=None,
        help="Draw a stratified random sample of this many exams instead of all.",
    )
    parser.add_argument(
        "-seed", type=int, default=DEFAULT_SEED, help="Random seed of the sample."
    )
    parser.add_argument(
        "-extra_patients",
        type=str,
        nargs="+",
        default=[],
        help="Patient folders appended after the other exams, marked as extra.",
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
        "-no_tumor_contour",
        action="store_true",
        help=f"Do not outline preop/{TUMOR_FILE_NAME} on the panels.",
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
    if args.n_sample is not None and args.n_sample < 1:
        sys.exit("-n_sample must be at least 1.")

    all_patient_ids = sorted(p.name for p in data_dir.iterdir() if (p / EXAM_FOLDER).is_dir())
    missing = [
        p for p in (args.patients or []) + args.extra_patients if p not in all_patient_ids
    ]
    if missing:
        sys.exit(f"No {EXAM_FOLDER} folder in {data_dir} for: {', '.join(missing)}")
    patient_ids = args.patients if args.patients is not None else all_patient_ids
    if not patient_ids:
        sys.exit(f"No patient with a {EXAM_FOLDER} folder in {data_dir}.")

    tumor_types = read_tumor_types(data_dir)

    def stratum_of(patient_id: str) -> Tuple[str, ...]:
        key = (cohort_of(patient_id), registration_input_of(data_dir / patient_id / EXAM_FOLDER))
        return key + (tumor_types[patient_id],) if patient_id in tumor_types else key

    strata = {p: stratum_of(p) for p in set(patient_ids) | set(args.extra_patients)}

    cover_lines: List[str] = []
    if args.n_sample is not None:
        extras = list(dict.fromkeys(args.extra_patients))
        pool = {p: strata[p] for p in patient_ids if p not in extras}
        patient_ids, table = stratified_sample(pool, args.n_sample, args.seed)
        cover_lines += [
            f"Stratified random sample: {len(patient_ids)} of {len(pool)} exams, seed {args.seed},",
            f"at least {MIN_PER_STRATUM} per stratum, the rest proportional to the stratum size.",
            "",
            f"{'stratum (cohort, registration input, tumor type)':<58}{'exams':>7}{'drawn':>7}",
        ]
        cover_lines += [
            f"{', '.join(key):<58}{size:>7}{drawn:>7}" for key, (size, drawn) in table.items()
        ]
    else:
        extras = [p for p in dict.fromkeys(args.extra_patients) if p not in patient_ids]
        cover_lines.append(f"{len(patient_ids)} exams, in alphabetical order.")
    if extras:
        cover_lines += ["", f"Extra exams, appended after the others ({len(extras)}):"]
        cover_lines += [f"  {p}" for p in extras]
    page_ids = list(patient_ids) + extras
    cover_lines += [
        "",
        "Columns: t1c (else t1) | flair (else t2) | affine map | SyN map | SyN map on the",
        "image the atlas was registered to.",
        f"Map colours: score {MIN_SCORE:g} to {MAX_SCORE:g}, black below {MIN_SCORE:g} (no score).",
        "White outline on the map columns: brain mask. Red outline: tumor mask.",
        "Slices: equally spaced in the brain mask, one moved onto the largest tumor cross-section.",
        "Radiological view: the patient's right on the left, anterior up.",
    ]

    logger.info(f"Drawing {len(page_ids)} exams of {data_dir} into {output_file}.")

    load = partial(
        load_page,
        data_dir=data_dir,
        n_slices=args.n_slices,
        window_percentile=args.window_percentile,
    )
    # Written under a partial name, so that a PDF under its final name is always complete.
    output_file.parent.mkdir(parents=True, exist_ok=True)
    partial_file = output_file.with_name(output_file.name + ".partial")
    failed: List[str] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, PdfPages(str(partial_file)) as pdf:
        draw_cover(pdf, data_dir, cover_lines)
        # pool.map returns the pages in the order of page_ids.
        for n, page in enumerate(pool.map(load, page_ids), start=1):
            description = ", ".join(strata[page.patient_id])
            if page.patient_id in extras:
                description += "   |   extra exam" + (
                    " (not part of the sample)" if args.n_sample is not None else ""
                )
            draw_page(pdf, page, description, not args.no_tumor_contour)
            if page.error:
                failed.append(page.patient_id)
                logger.error(f"{page.patient_id}: {page.error}")
            if n % 50 == 0 or n == len(page_ids):
                logger.info(f"[{n}/{len(page_ids)}] pages written.")
    partial_file.replace(output_file)

    logger.info(
        f"Finished: {len(page_ids)} exam pages, {len(failed)} of them error pages. PDF: {output_file}"
    )
    if failed:
        logger.error(f"Could not be drawn: {', '.join(failed)}")
        sys.exit(1)
