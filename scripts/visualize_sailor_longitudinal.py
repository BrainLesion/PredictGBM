"""
Per-patient summary figures of the SAILOR patients of the patient sensitivity analysis
(pde_solver_development/scripts/patient_sensitivity_analysis.py). Every session is drawn
twice in one figure: in the patient's pre-op space with the segmentations that analysis
scores, and right of it in the atlas space, i.e. as the session's own rigid registration to
the atlas left it. By default every processed session of a
patient is drawn; -timeline analysis draws only the sessions the analysis scores. The figure
is built from the drawing code of scripts/visualize_respond_longitudinal.py: one row per MRI
session with, per space, axial and coronal slices of the T1c (or FLAIR), plain and with the
tumor segmentation overlaid (eight panels, no sagittal view), a segmentation-quality tick-box
column (a segmentation and a registration rating, RATINGS) left of each image row, four video
buttons right of it, a notes box and below it the
segmented core volume of both spaces against the clinical day relative to the post-op scan
with the treatment events marked. See that script for the layout, the form fields (read back
with pypdf, PdfReader.get_fields()), the radiological LAS view, the display window and the
video format.

Patients (PATIENTS): the six quality-controlled patients of
pde_solver_development/scripts/patient_sensitivity_analysis_sailor_qc.sh
(SENSITIVITY_ANALYSIS_SESSIONS) and the ADDITIONAL_PATIENTS, which that analysis does not
score and which therefore have the full timeline only. No other patient is drawn.

Sessions (-timeline, ``later_session_ids``), each with the patient's pre-op session:
  full (default): every session of the session labels after the pre-op scan whose
            segmentation and images exist in both spaces. A labelled session without them is
            left out with a warning; a missing session of the analysis is an error. A
            patient listed in FULL_TIMELINE_LAST_SESSION is drawn up to that session only
            (sub-21: ses-12), the later ones are left out.
  analysis: the --sessions arguments of that script (the later sessions within about one
            year of the pre-op scan; sub-22 has no ses-06). A missing file is an error, and
            so is a patient of ADDITIONAL_PATIENTS (left out when -patients is omitted).
The session types and dates come from -session_labels (default <data_dir>/session_labels.tsv,
columns subject, session, label, date; a trailing '*' marks an approximate date, which is
used as it is): the pre-op session is the patient's one row labelled preop, the later
sessions must be after it and hold exactly one session labelled postop, which is day 0
(``select_sessions``, the analysis's rule).

Spaces (SPACES; ``segmentation_file`` and ``image_file``), the two panel groups of a row.
The pre-op session is its own tumor segmentation and skull-stripped t1c / flair in both
spaces, so its two groups show the same data; the later sessions are
  pre-op space:  the files the analysis reads, warped to the patient's pre-op space:
            <data_dir>/<patient>/<session>/longitudinal/recurrence_preop.nii.gz
            <data_dir>/<patient>/<session>/longitudinal/{t1c,flair}_warped_longitudinal.nii.gz
  atlas space:   each session's own files, rigidly registered to the atlas (sri24) session by
            session, without the longitudinal warp:
            <data_dir>/<patient>/<session>/tumor_segmentation/tumor_seg.nii.gz
            <data_dir>/<patient>/<session>/skull_stripped/{t1c,flair}_skullstripped.nii.gz
In both spaces every volume must lie on the grid of the pre-op segmentation (``check_grid``:
another shape or affine is an error, nothing is resampled); the sessions' own files share
that grid, but there a voxel is the same anatomy across sessions only as far as the
sessions' own rigid atlas registrations agree.

Segmentations: the analysis's cavity correction is applied in memory, in each space on its
own (``correct_cavity_labels``): in a later session a necrotic voxel (label 1) that any
earlier later session labelled cavity (label 4, after that session's own correction) counts
as cavity. The files are not changed and the relabelled voxel counts are logged. The
corrected labels are the ones overlaid, shown in the videos, counted and used for the slice
centres. In the atlas space the correction is only approximate, for the reason above. A
pre-op segmentation with cavity voxels, which the analysis refuses, is drawn as it is with a
warning.

Ratings (RATINGS), one set of tick boxes per session, not one per space: "Segmentation:" with
Good / Fake enhancing / Bad and below it "Registration:" with Good / Minor / Bad (fields
<session>_segmentation_<option> and <session>_registration_<option>, e.g.
ses-03_segmentation_fake_enhancing).

Slices: in each space a row's slices go through the centre of mass of the session's
necrotic + enhancing labels (1 + 3) in that space, a session without such voxels uses the
pre-op session's centre. The two spaces of a row therefore show different slice indices.

Core volume (bottom panel), the analysis's reference core of the isotropic model: necrotic +
enhancing (labels 1 + 3) in the pre-op session, enhancing alone (label 3) in every later
session. One curve per space (SPACE_CURVES), "segmented core (pre-op space)" and "segmented
core (atlas space)": the warp to the pre-op space changes the volumes. The session ids stand above the higher curve.

Treatment events, the analysis's timeline relative to the post-op scan
(``treatment_events``): the resection 3 days before the post-op scan but not before the
pre-op scan, and the standard protocol anchored on the first follow-up after the post-op scan
(day t3): 30 fractions at t3 + 7 w + d (w = 0..5, d = 0..4) with 42 daily concomitant TMZ days
from t3, then up to 6 adjuvant TMZ cycles of 5 days every 28 days from 28 days after the last
CRT day, everything after the last drawn session dropped.

Videos: right of each row four buttons, "Video: T1c pre-op" and "Video: FLAIR pre-op" above
"Video: T1c atlas (rigid)" and "Video: FLAIR atlas (rigid)"
(<outdir>/videos/<patient>_<session>_<kind>_<space>.mp4, space = preop or atlas), the
axial slices of the row's image in that space over the extent of the pre-op brain mask, the
same slices in every video of a patient. There is no diffusion video. Existing mp4 files are
reused unless -override_videos; -no_videos draws no buttons.

Outputs: <outdir>/<patient>_patient_summary[_full]_{t1c,flair}.pdf, "_full" for the full
timeline (-outdir, default <data_dir>/patient_summaries). A patient whose figure fails is
logged and skipped.

python scripts/visualize_sailor_longitudinal.py
python scripts/visualize_sailor_longitudinal.py -patients sub-22
python scripts/visualize_sailor_longitudinal.py -timeline analysis
"""

import argparse
import csv
from datetime import date
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from loguru import logger
from numpy.typing import NDArray

from predict_gbm.utils.constants import (
    BRAIN_MASK_SCHEMA,
    LONGITUDINAL_WARP_SCHEMA,
    MODALITY_STRIPPED_SCHEMA,
    RECURRENCE_SCHEMA,
    TUMORSEG_SCHEMA,
)
from visualize_respond_longitudinal import (
    ADJUVANT_CYCLE_DAYS,
    ADJUVANT_CYCLES,
    ADJUVANT_DAYS_ON,
    ADJUVANT_DELAY_DAYS,
    CONCOMITANT_DAYS,
    CORE_CURVE_COLOR,
    DEFAULT_FPS,
    DEFAULT_OUTDIR_NAME,
    DEFAULT_VIDEO_SCALE,
    DEFAULT_WINDOW_PERCENTILE,
    FRACTIONS_PER_WEEK,
    LABEL_CAVITY,
    LABEL_NECROTIC,
    MODALITIES,
    N_FRACTIONS,
    RESECTION_DAYS_BEFORE_POSTOP,
    TIMEPOINT_FOLLOWUP,
    TIMEPOINT_POSTOP,
    TIMEPOINT_PREOP,
    VIDEO_DIRNAME,
    VIDEO_KINDS,
    VIDEO_LINK_KINDS,
    VIDEO_MARGIN_SLICES,
    PanelGroup,
    Row,
    Session,
    TreatmentEvents,
    assign_centers,
    core_labels,
    display_window,
    encode_video,
    load_oriented,
    load_segmentation,
    oriented_slices,
    render,
    video_frame,
)

# Data layout of scripts/process_sailor.py.
DEFAULT_DATA_DIR = Path("/mnt/Drive4/lucas/SAILOR/processed")
SESSION_LABELS_FILENAME = "session_labels.tsv"
SESSION_COLUMNS = ("subject", "session", "label", "date")
APPROXIMATE_DATE_MARK = "*"
# Patients of the patient sensitivity analysis and their later sessions: the PATIENTS and the
# SESSIONS (--sessions arguments) of
# pde_solver_development/scripts/patient_sensitivity_analysis_sailor_qc.sh. A range "02-09"
# is ses-02 to ses-09, a list holds session ids (``parse_sessions``).
SENSITIVITY_ANALYSIS_SESSIONS: Dict[str, str] = {
    "sub-08": "02-09",
    "sub-09": "02-10",
    "sub-15": "02-11",
    "sub-21": "02-10",
    "sub-22": "ses-02,ses-03,ses-04,ses-05,ses-07,ses-08",
    "sub-23": "02-10",
}
# Patients drawn although the analysis does not score them: full timeline only.
ADDITIONAL_PATIENTS: Tuple[str, ...] = ("sub-24",)
PATIENTS: Tuple[str, ...] = tuple(sorted({*SENSITIVITY_ANALYSIS_SESSIONS, *ADDITIONAL_PATIENTS}))
# Last session of a patient's full timeline: the sessions after it (by date) are not drawn.
# Patients not listed are drawn up to their last processed session.
FULL_TIMELINE_LAST_SESSION: Dict[str, str] = {"sub-21": "ses-12"}
AFFINE_TOLERANCE = 1e-3  # of the analysis's geometry check
# Later sessions drawn (-timeline): every processed one or the analysis's own.
TIMELINE_FULL, TIMELINE_ANALYSIS = "full", "analysis"
TIMELINES = (TIMELINE_FULL, TIMELINE_ANALYSIS)
# Spaces the later sessions are drawn in, the panel groups of the figure from the left: warped
# to the pre-op space, and as their own rigid atlas registration left them.
SPACE_PREOP, SPACE_ATLAS = "preop", "atlas"
SPACES = (SPACE_PREOP, SPACE_ATLAS)
SPACE_NAMES: Dict[str, str] = {SPACE_PREOP: "pre-op space", SPACE_ATLAS: "atlas space"}  # curve labels, log
SPACE_TITLES: Dict[str, str] = {SPACE_PREOP: "Pre-op space", SPACE_ATLAS: "Atlas space (rigid)"}  # headings
SPACE_BUTTON_NAMES: Dict[str, str] = {SPACE_PREOP: "pre-op", SPACE_ATLAS: "atlas (rigid)"}
SPACE_VIEWS = ("axial", "coronal")  # views of every space, no sagittal
# Core-volume curve of a space: (colour, line style).
SPACE_CURVES: Dict[str, Tuple[Tuple[float, ...], str]] = {
    SPACE_PREOP: (CORE_CURVE_COLOR, "o-"),
    SPACE_ATLAS: ((0.10, 0.35, 0.70, 1.0), "s--"),
}
CORE_CURVE_LABEL = "segmented core ({space})"
# Ratings of a session in its tick-box column: (label, field key, options).
RATINGS = (
    ("Segmentation:", "segmentation", ("Good", "Fake enhancing", "Bad")),
    ("Registration:", "registration", ("Good", "Minor", "Bad")),
)
OUTPUT_FILENAME = "{patient}_patient_summary{variant}_{modality}.pdf"
TIMELINE_SUFFIX: Dict[str, str] = {TIMELINE_FULL: "_full", TIMELINE_ANALYSIS: ""}
# Videos: one per row, VIDEO_KINDS entry and space; the buttons of a space in one line
# (BUTTON_GRID: buttons per line, button width in inches, which holds the longest label).
VIDEO_FILENAME = "{patient}_{session}_{kind}_{space}.mp4"
VIDEO_LABEL = "{label} {space}"  # of a button, space = SPACE_BUTTON_NAMES
BUTTON_GRID = (len(VIDEO_KINDS), 1.85)


class Grid(NamedTuple):
    """Shape and affine of the pre-op segmentation, which every drawn volume must have."""

    shape: Tuple[int, ...]
    affine: NDArray
    path: Path


def parse_sessions(text: str) -> List[str]:
    """The session ids of a sessions entry: a range "02-08" (ses-02 to ses-08) or a
    comma-separated list of ids ("ses-02,ses-04") or numbers ("2,4")."""
    text = text.strip()
    if not text:
        raise ValueError("a sessions entry must name at least one session.")
    if "," not in text and "-" in text and not text.startswith("ses"):
        first, _, last = text.partition("-")
        low, high = int(first), int(last)
        if low > high:
            raise ValueError(f"the session range {text!r} is empty.")
        return [f"ses-{n:02d}" for n in range(low, high + 1)]
    items = [part.strip() for part in text.split(",") if part.strip()]
    return [item if item.startswith("ses") else f"ses-{int(item):02d}" for item in items]


def normalise_label(text: str) -> str:
    """The session type without case, hyphens, underscores and spaces ("follow-up" ->
    "followup", the TIMEPOINT_* names)."""
    return "".join(ch for ch in text.strip().lower() if ch not in "-_ ")


def read_sessions(labels_file: Path, patient: str) -> List[Session]:
    """The patient's rows of the session-labels tsv, sorted by date; the preop-labelled ones
    are the reference sessions."""
    with open(labels_file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        missing = [column for column in SESSION_COLUMNS if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{labels_file}: lacks the column(s) {missing}; found {reader.fieldnames}.")
        rows = [row for row in reader if row["subject"].strip() == patient]
    if not rows:
        raise ValueError(f"{labels_file}: no row for subject {patient!r}.")
    sessions = []
    for row in rows:
        timepoint = normalise_label(row["label"])
        scan_date = date.fromisoformat(row["date"].strip().rstrip(APPROXIMATE_DATE_MARK))
        sessions.append(Session(row["session"].strip(), timepoint, scan_date, timepoint == TIMEPOINT_PREOP))
    return sorted(sessions, key=lambda s: s.date)


def preop_session(patient: str, sessions: Sequence[Session]) -> Session:
    """The patient's one session labelled preop."""
    preops = [s for s in sessions if s.timepoint == TIMEPOINT_PREOP]
    if len(preops) != 1:
        raise ValueError(f"{patient}: expected one session labelled {TIMEPOINT_PREOP}, got {[s.id for s in preops]}.")
    return preops[0]


def later_session_ids(patient_dir: Path, sessions: Sequence[Session], timeline: str) -> List[str]:
    """
    The ids of the later sessions to draw. TIMELINE_ANALYSIS: the patient's sessions of the
    sensitivity analysis (an error for a patient it does not score). TIMELINE_FULL: every
    labelled session after the pre-op scan whose segmentation and images exist in every
    space (SPACES), up to the patient's FULL_TIMELINE_LAST_SESSION if it has one; the others
    are left out with a warning, but a session of the analysis among them is an error.
    """
    patient = patient_dir.name
    scored = patient in SENSITIVITY_ANALYSIS_SESSIONS
    analysis_ids = parse_sessions(SENSITIVITY_ANALYSIS_SESSIONS[patient]) if scored else []
    if timeline == TIMELINE_ANALYSIS:
        if not scored:
            raise ValueError(f"{patient}: not a patient of the sensitivity analysis, only the {TIMELINE_FULL} timeline is drawn.")
        return analysis_ids
    preop = preop_session(patient, sessions)
    last_date = None
    if patient in FULL_TIMELINE_LAST_SESSION:
        last = [s for s in sessions if s.id == FULL_TIMELINE_LAST_SESSION[patient]]
        if len(last) != 1:
            raise ValueError(f"{patient}: last session {FULL_TIMELINE_LAST_SESSION[patient]} is not in the session labels.")
        last_date = last[0].date
    usable: List[str] = []
    left_out: List[str] = []
    after_last: List[str] = []
    for session in sessions:
        if session.date <= preop.date:
            continue
        if last_date is not None and session.date > last_date:
            after_last.append(session.id)
            continue
        files = [segmentation_file(patient_dir, session, space) for space in SPACES]
        files += [image_file(patient_dir, session, modality, space) for space in SPACES for modality in MODALITIES]
        (usable if all(f.is_file() for f in files) else left_out).append(session.id)
    missing = [sid for sid in analysis_ids if sid not in usable]
    if missing:
        raise ValueError(f"{patient}: session(s) {missing} of the analysis lack a segmentation or an image.")
    beyond = [sid for sid in usable if sid not in analysis_ids]
    logger.info(
        f"{patient}: full timeline {usable}, "
        + (f"beyond the analysis's sessions: {beyond or 'none'}." if scored else "not a patient of the sensitivity analysis.")
    )
    if left_out:
        logger.warning(f"{patient}: labelled session(s) {left_out} lack a segmentation or an image, left out.")
    if after_last:
        logger.info(f"{patient}: session(s) {after_last} are after the last drawn session {FULL_TIMELINE_LAST_SESSION[patient]}, left out.")
    return usable


def select_sessions(patient: str, sessions: Sequence[Session], later_ids: Sequence[str]) -> List[Session]:
    """
    The drawn sessions, as the analysis selects them: the pre-op session (the one row
    labelled preop) first, then the requested later sessions by date, which must all be after
    the pre-op scan and hold exactly one session labelled postop.
    """
    preop = preop_session(patient, sessions)
    by_id = {s.id: s for s in sessions}
    unknown = [sid for sid in later_ids if sid not in by_id]
    if unknown:
        raise ValueError(f"{patient}: session(s) {unknown} are not in the session labels; known: {sorted(by_id)}.")
    later = sorted((by_id[sid] for sid in dict.fromkeys(later_ids)), key=lambda s: s.date)
    early = [s.id for s in later if s.date <= preop.date]
    if early:
        raise ValueError(f"{patient}: session(s) {early} are not after the pre-op scan {preop.id} ({preop.date}).")
    postops = [s.id for s in later if s.timepoint == TIMEPOINT_POSTOP]
    if len(postops) != 1:
        raise ValueError(
            f"{patient}: the later sessions must hold exactly one session labelled {TIMEPOINT_POSTOP}, "
            f"got {postops} among {[s.id for s in later]}."
        )
    return [preop, *later]


def in_own_space(session: Session, space: str) -> bool:
    """Whether the session's own files are drawn: the pre-op session always, a later session
    with SPACE_ATLAS."""
    if space not in SPACES:
        raise ValueError(f"unknown space {space!r}; known: {SPACES}.")
    return session.timepoint == TIMEPOINT_PREOP or space == SPACE_ATLAS


def segmentation_file(patient_dir: Path, session: Session, space: str) -> Path:
    """The segmentation of a session in the space: the session's own tumor segmentation, or
    with SPACE_PREOP a later session's segmentation warped to the pre-op space (the one the
    analysis reads)."""
    schema = TUMORSEG_SCHEMA if in_own_space(session, space) else RECURRENCE_SCHEMA
    return schema.format(base_dir=patient_dir / session.id)


def image_file(patient_dir: Path, session: Session, modality: str, space: str) -> Path:
    """The image of a session in the space: the session's own skull-stripped one, or with
    SPACE_PREOP a later session's one warped to the pre-op space with its segmentation."""
    schema = MODALITY_STRIPPED_SCHEMA if in_own_space(session, space) else LONGITUDINAL_WARP_SCHEMA
    return schema.format(base_dir=patient_dir / session.id, modality=modality)


def check_grid(path: Path, image: nib.Nifti1Image, grid: Grid) -> None:
    """Raises unless the image has the pre-op segmentation's shape and affine."""
    shape = tuple(int(n) for n in image.shape[:3])
    if shape != grid.shape:
        raise ValueError(f"{path}: shape {shape} differs from the pre-op segmentation's {grid.shape} ({grid.path}).")
    if not np.allclose(image.affine, grid.affine, rtol=0.0, atol=AFFINE_TOLERANCE):
        raise ValueError(
            f"{path}: affine\n{image.affine}\ndiffers from the pre-op segmentation's\n{grid.affine}\n({grid.path}); "
            "every drawn volume must lie on the pre-op grid, nothing is resampled."
        )


def correct_cavity_labels(labels: NDArray, earlier_cavity: Optional[NDArray]) -> Tuple[NDArray, int]:
    """
    The analysis's cavity correction of a later session: every necrotic voxel
    (LABEL_NECROTIC) inside earlier_cavity (the union of the earlier later sessions' cavity
    after their correction; None for the first later session) relabelled LABEL_CAVITY;
    (corrected labels, number of relabelled voxels).
    """
    if earlier_cavity is None:
        return labels, 0
    relabel = (labels == LABEL_NECROTIC) & earlier_cavity
    corrected = labels.copy()
    corrected[relabel] = LABEL_CAVITY
    return corrected, int(relabel.sum())


def load_rows(patient_dir: Path, sessions: Sequence[Session], postop: Session, space: str) -> Tuple[List[Row], Grid]:
    """
    The sessions' segmentations in the space, corrected as the analysis corrects them
    (cavity-corrected later sessions), with their core volumes, and the pre-op grid. Every
    segmentation and image file of every session must exist and every segmentation must lie
    on the pre-op grid.
    """
    patient = patient_dir.name
    files = [segmentation_file(patient_dir, s, space) for s in sessions]
    files += [image_file(patient_dir, s, m, space) for s in sessions for m in MODALITIES]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"{patient}: file(s) not found:\n  " + "\n  ".join(missing))
    rows: List[Row] = []
    grid: Optional[Grid] = None
    earlier_cavity: Optional[NDArray] = None
    for session in sessions:
        path = segmentation_file(patient_dir, session, space)
        labels, voxel_ml = load_segmentation(path)
        image = nib.load(str(path))
        if grid is None:  # the pre-op session is the first one
            grid = Grid(tuple(int(n) for n in image.shape[:3]), np.asarray(image.affine, dtype=np.float64), path)
        check_grid(path, image, grid)
        if session.timepoint == TIMEPOINT_PREOP:
            if (labels == LABEL_CAVITY).any():
                logger.warning(
                    f"{patient}/{session.id} ({SPACE_NAMES[space]}): pre-op segmentation has {int((labels == LABEL_CAVITY).sum())} cavity "
                    f"voxels (label {LABEL_CAVITY}), which the analysis refuses; drawn as they are, not counted as core."
                )
        else:
            labels, n_relabelled = correct_cavity_labels(labels, earlier_cavity)
            cavity = labels == LABEL_CAVITY
            earlier_cavity = cavity if earlier_cavity is None else earlier_cavity | cavity
            if n_relabelled:
                logger.info(
                    f"{patient}/{session.id} ({SPACE_NAMES[space]}): cavity correction relabelled {n_relabelled} "
                    "necrotic voxels as cavity."
                )
        core_ml = float(np.isin(labels, core_labels(session)).sum()) * voxel_ml
        rows.append(Row(session, (session.date - postop.date).days, labels, core_ml))
    return rows, grid


def load_slices(patient_dir: Path, rows: List[Row], grid: Grid, window_percentile: float, space: str) -> None:
    """The oriented background slices and display maxima of every row (one volume in memory
    at a time) and the overlay slices of its segmentation."""
    for row in rows:
        for modality in MODALITIES:
            path = image_file(patient_dir, row.session, modality, space)
            volume, image = load_oriented(path)
            check_grid(path, image, grid)
            row.vmax[modality] = display_window(volume, window_percentile)
            row.slices[modality] = oriented_slices(volume, row.center)
        row.overlays = oriented_slices(row.labels, row.center)


def write_videos(
    patient_dir: Path,
    rows: Dict[str, List[Row]],
    preop: Session,
    grid: Grid,
    video_dir: Path,
    window_percentile: float,
    fps: int,
    scale: int,
    override: bool,
) -> None:
    """The videos of every session in every space (rows: space -> the sessions' rows), one
    per VIDEO_KINDS entry: the axial slices of the image over the pre-op brain mask's extent
    plus VIDEO_MARGIN_SLICES, inferior to superior, windowed like the panels, with the
    segmentation of that space overlaid. All videos of a session are recorded in the videos
    of its SPACE_PREOP row, space by space (the button order). Existing files are reused
    unless override."""
    video_dir.mkdir(parents=True, exist_ok=True)
    mask_file = BRAIN_MASK_SCHEMA.format(base_dir=patient_dir / preop.id)
    mask, mask_image = load_oriented(mask_file)
    check_grid(mask_file, mask_image, grid)
    z_mask = np.where(mask.any(axis=(0, 1)))[0]
    if z_mask.size == 0:
        raise ValueError(f"{mask_file}: empty brain mask.")
    z_range = range(
        max(int(z_mask[0]) - VIDEO_MARGIN_SLICES, 0),
        min(int(z_mask[-1]) + VIDEO_MARGIN_SLICES, mask.shape[2] - 1) + 1,
    )
    for space in SPACES:
        for row, button_row in zip(rows[space], rows[SPACE_PREOP]):
            for kind, kind_label in VIDEO_KINDS:
                label = VIDEO_LABEL.format(label=kind_label, space=SPACE_BUTTON_NAMES[space])
                outfile = video_dir / VIDEO_FILENAME.format(
                    patient=patient_dir.name, session=row.session.id, kind=kind, space=space
                )
                button_row.videos[f"{kind}_{space}"] = (label, outfile)
                if outfile.is_file() and not override:
                    continue
                path = image_file(patient_dir, row.session, kind, space)
                volume, image = load_oriented(path)
                check_grid(path, image, grid)
                vmax = display_window(volume, window_percentile)
                heading = f"{row.session.id} {row.session.timepoint} (day {row.day})   {kind_label}   {SPACE_TITLES[space]}"
                n_frames = encode_video(
                    (video_frame(volume, row.labels, z, vmax, f"{heading}   z={z}", scale) for z in z_range), outfile, fps
                )
                logger.info(f"{patient_dir.name}/{row.session.id}: wrote {outfile.name} ({n_frames} slices).")


def treatment_events(patient: str, rows: Sequence[Row], preop: Session, postop: Session) -> TreatmentEvents:
    """
    The analysis's timeline in days relative to the post-op scan, cut at the last drawn
    session: the resection RESECTION_DAYS_BEFORE_POSTOP days before the post-op scan but not
    before the pre-op scan, and the protocol of the module docstring anchored on the first
    follow-up after the post-op scan (the analysis's CRT start session).
    """
    horizon = max(row.day for row in rows)
    postop_after_preop = (postop.date - preop.date).days
    if postop_after_preop <= 0:
        raise ValueError(f"{patient}: the post-op scan {postop.id} is not after the pre-op scan {preop.id}.")
    resection = -min(RESECTION_DAYS_BEFORE_POSTOP, postop_after_preop)
    crt = next((r for r in rows if r.session.timepoint == TIMEPOINT_FOLLOWUP and r.day > 0), None)
    if crt is None:
        logger.warning(f"{patient}: no follow-up after the post-op scan, only the resection is drawn.")
        return TreatmentEvents(resection, [], [])
    rt_all = [crt.day + 7 * (i // FRACTIONS_PER_WEEK) + i % FRACTIONS_PER_WEEK for i in range(N_FRACTIONS)]
    concomitant_all = [crt.day + i for i in range(CONCOMITANT_DAYS)]
    adjuvant: List[int] = []
    number, start = 1, max(rt_all[-1], concomitant_all[-1]) + ADJUVANT_DELAY_DAYS
    while start <= horizon and number <= ADJUVANT_CYCLES:
        adjuvant.extend(d for d in range(start, start + ADJUVANT_DAYS_ON) if d <= horizon)
        number += 1
        start += ADJUVANT_CYCLE_DAYS
    rt_days = [d for d in rt_all if d <= horizon]
    chemo_days = sorted([d for d in concomitant_all if d <= horizon] + adjuvant)
    logger.info(
        f"{patient}: resection day {resection}, CRT start day {crt.day} ({crt.session.id}), {len(rt_days)} fractions, "
        f"{number - 1} adjuvant cycle(s) started by the last session (day {horizon})."
    )
    return TreatmentEvents(resection, rt_days, chemo_days)


def summarize_patient(
    patient_dir: Path,
    timeline: str,
    labels_file: Path,
    outdir: Path,
    window_percentile: float,
    yscale: Optional[Tuple[float, float]],
    video_dir: Optional[Path] = None,
    link_kind: str = VIDEO_LINK_KINDS[0],
    fps: int = DEFAULT_FPS,
    video_scale: int = DEFAULT_VIDEO_SCALE,
    override_videos: bool = False,
) -> None:
    """Both figures of one patient, with the later sessions of the timeline (TIMELINES) drawn
    in every space (SPACES), and, with video_dir, the videos of its sessions."""
    if timeline not in TIMELINES:
        raise ValueError(f"unknown timeline {timeline!r}; known: {TIMELINES}.")
    patient = patient_dir.name
    if not patient_dir.is_dir():
        raise FileNotFoundError(f"{patient}: patient directory {patient_dir} not found.")
    labelled = read_sessions(labels_file, patient)
    sessions = select_sessions(patient, labelled, later_session_ids(patient_dir, labelled, timeline))
    preop = sessions[0]
    postop = next(s for s in sessions if s.timepoint == TIMEPOINT_POSTOP)
    rows: Dict[str, List[Row]] = {}
    for space in SPACES:
        rows[space], grid = load_rows(patient_dir, sessions, postop, space)  # the same pre-op grid in every space
        assign_centers(patient, rows[space])
        load_slices(patient_dir, rows[space], grid, window_percentile, space)
    events = treatment_events(patient, rows[SPACE_PREOP], preop, postop)
    for space in SPACES:
        for row in rows[space]:
            x, y, z = row.center
            logger.info(
                f"{patient}/{row.session.id} {row.session.timepoint} (day {row.day}), {SPACE_NAMES[space]}: "
                f"core {row.core_ml:.2f} mL, slices x={x} y={y} z={z} ({row.center_source})"
            )
    if video_dir is not None:
        write_videos(patient_dir, rows, preop, grid, video_dir, window_percentile, fps, video_scale, override_videos)
    groups = [
        PanelGroup(
            rows[space], SPACE_VIEWS, SPACE_TITLES[space], CORE_CURVE_LABEL.format(space=SPACE_NAMES[space]),
            *SPACE_CURVES[space],
        )
        for space in SPACES
    ]
    for modality in MODALITIES:
        outfile = outdir / OUTPUT_FILENAME.format(patient=patient, variant=TIMELINE_SUFFIX[timeline], modality=modality)
        n_fields = render(
            outfile, modality, rows[SPACE_PREOP], events, yscale, link_kind if video_dir is not None else None,
            diffusion_note=False, groups=groups, button_grid=BUTTON_GRID, ratings=RATINGS,
        )
        logger.info(f"{patient}: wrote {outfile} ({n_fields} annotations)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-data_dir", type=str, default=str(DEFAULT_DATA_DIR), help="Directory with one directory per patient.")
    parser.add_argument("-session_labels", type=str, default=None, help=f"Session labels tsv (default <data_dir>/{SESSION_LABELS_FILENAME}).")
    parser.add_argument("-patients", type=str, nargs="+", default=None, choices=PATIENTS, help=f"Patients to draw. If omitted: all with -timeline {TIMELINE_FULL}, the patients of the sensitivity analysis with -timeline {TIMELINE_ANALYSIS}.")
    parser.add_argument("-timeline", type=str, choices=TIMELINES, default=TIMELINE_FULL, help=f"Later sessions to draw: '{TIMELINE_FULL}' every processed session after the pre-op scan, '{TIMELINE_ANALYSIS}' the sessions the sensitivity analysis scores (default {TIMELINE_FULL}).")
    parser.add_argument("-outdir", type=str, default=None, help=f"Output directory of the PDFs (default <data_dir>/{DEFAULT_OUTDIR_NAME}).")
    parser.add_argument("-window_percentile", type=float, default=DEFAULT_WINDOW_PERCENTILE, help=f"Display window: black at 0, white at this percentile of the non-zero voxels (default {DEFAULT_WINDOW_PERCENTILE:g}).")
    parser.add_argument("-yscale", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"), help="y limits in mL of the volume panel (default: autoscale).")
    parser.add_argument("-no_videos", action="store_true", help="Write no videos and draw no video buttons.")
    parser.add_argument("-video_links", type=str, choices=VIDEO_LINK_KINDS, default=VIDEO_LINK_KINDS[0], help="How a button reaches its video: 'embed' embeds the mp4 in the PDF (opened by Acrobat Reader, listed in the attachment panel elsewhere), 'launch' opens the file in the videos folder next to the PDF (default embed).")
    parser.add_argument("-override_videos", action="store_true", help="Rewrite existing mp4 files (default: reuse them).")
    parser.add_argument("-fps", type=int, default=DEFAULT_FPS, help=f"Slices per second of the videos (default {DEFAULT_FPS}).")
    parser.add_argument("-video_scale", type=int, default=DEFAULT_VIDEO_SCALE, help=f"Upscaling of the slices in the videos (default {DEFAULT_VIDEO_SCALE}).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    data_dir = Path(args.data_dir)
    labels_file = Path(args.session_labels) if args.session_labels else data_dir / SESSION_LABELS_FILENAME
    if not labels_file.is_file():
        raise FileNotFoundError(f"Session labels {labels_file} not found.")
    default_patients = PATIENTS if args.timeline == TIMELINE_FULL else sorted(SENSITIVITY_ANALYSIS_SESSIONS)
    patients = sorted(args.patients) if args.patients else list(default_patients)
    logger.info(
        f"Drawing {len(patients)} patients from {data_dir} (sessions: {labels_file}, "
        f"timeline: {args.timeline})."
    )
    outdir = Path(args.outdir) if args.outdir else data_dir / DEFAULT_OUTDIR_NAME
    outdir.mkdir(parents=True, exist_ok=True)
    yscale = tuple(args.yscale) if args.yscale else None
    video_dir = None if args.no_videos else outdir / VIDEO_DIRNAME
    failed = []
    for patient in patients:
        try:
            summarize_patient(
                data_dir / patient, args.timeline, labels_file, outdir, args.window_percentile, yscale,
                video_dir, args.video_links, args.fps, args.video_scale, args.override_videos,
            )
        except Exception:
            logger.exception(f"{patient}: figure failed, skipping.")
            failed.append(patient)
    logger.info(f"Done: {len(patients) - len(failed)} of {len(patients)} patients drawn, failed: {failed or 'none'}.")
