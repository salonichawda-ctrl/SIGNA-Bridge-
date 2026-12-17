"""
Prepare the cleaned ISLVT processed dataset for SIGNa Bridge.

Reads the raw ISLVT ZIP directly from `data/raw/islvt/` without modifying,
deleting, renaming, or extracting the original archive in-place.

Key steps performed by this script:
1. Checks the output folder (`data/processed/islvt/`) using an explicit
   overwrite-safety strategy (`--on-existing`: `abort`, `skip`, or `timestamped`,
   defaulting to `abort`). Never deletes, replaces, or overwrites existing
   processed data or backups.
2. Reads the Excel workbook directly from the ZIP with `openpyxl`, extracting
   only sentence number, English sentence, and ISL gloss (Marathi is ignored)
   while preserving original text without spellchecking or rewriting.
3. Streams video entries from the ZIP to compute SHA-256 hashes directly from
   ZIP contents (never deduplicating by filename alone).
4. Deduplicates only within the same sentence number using SHA-256. If identical
   hashes occur across different sentence numbers, stops preparation and reports
   the conflicting files without silently excluding them. Retains both videos
   whenever a sentence's two videos have different SHA-256 hashes.
5. Stages extracted videos and `manifest.csv` in a temporary staging folder,
   decodes every frame of each video until end-of-stream with OpenCV to
   detect decoding failures and record the actual decoded frame count, runs
   full final manifest & disk integrity validation, and promotes the
   validated dataset only to a non-existent output directory.

Run from the project root:
    python src/prepare_islvt_dataset.py
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile


RAW_RELATIVE_DIR = Path("data") / "raw" / "islvt"
PROCESSED_PARENT_RELATIVE = Path("data") / "processed"
PROCESSED_FOLDER_NAME = "islvt"
DEFAULT_ZIP_NAME = (
    "Indian Sign Language Video and Text dataset for sentences (ISLVT).zip"
)

VIDEO_EXTENSIONS = frozenset(
    {
        ".mov",
        ".mp4",
        ".avi",
        ".mkv",
        ".webm",
        ".m4v",
        ".wmv",
        ".flv",
        ".mpeg",
        ".mpg",
        ".3gp",
    }
)
EXCEL_EXTENSIONS = frozenset({".xlsx", ".xlsm"})

LEADING_SENTENCE_NUM_RE = re.compile(r"^\s*(\d+)(?:\D|$)")
STREAM_CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming buffer

MANIFEST_FIELDNAMES = [
    "sample_id",
    "sentence_number",
    "english_sentence",
    "isl_gloss",
    "video_filename",
    "video_relative_path",
    "original_zip_path",
    "sha256",
    "file_size_bytes",
    "duration_sec",
    "fps",
    "frame_count",
    "width",
    "height",
    "resolution",
    "retained_videos_for_sentence",
    "duplicate_pair_deduplicated",
]


@dataclass(frozen=True)
class AnnotationRecord:
    """Stores a single annotation row with original, unmodified text."""

    excel_row: int
    sentence_number: int | None
    english_sentence: str | None
    isl_gloss: str | None


@dataclass(frozen=True)
class ZipVideoCandidate:
    """Metadata and content SHA-256 computed directly from a ZIP video entry."""

    zip_path: str
    filename: str
    sentence_number: int | None
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ExcludedDuplicate:
    """Records an exact within-sentence SHA-256 duplicate video excluded during preparation."""

    sentence_number: int | None
    excluded_filename: str
    excluded_zip_path: str
    retained_filename: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class ManifestRow:
    """Represents one validated retained video and its aligned annotation."""

    sample_id: str
    sentence_number: int
    english_sentence: str
    isl_gloss: str
    video_filename: str
    video_relative_path: str
    original_zip_path: str
    sha256: str
    file_size_bytes: int
    duration_sec: float
    fps: float
    frame_count: int
    width: int
    height: int
    resolution: str
    retained_videos_for_sentence: int
    duplicate_pair_deduplicated: bool


def get_project_root() -> Path:
    """Return the project root, preferring cwd when run from the repo root."""
    cwd = Path.cwd()
    if (cwd / "data").exists() and (cwd / "src").exists():
        return cwd
    return Path(__file__).resolve().parent.parent


def maybe_reexec_with_venv() -> None:
    """
    If `openpyxl` or `cv2` is missing in the active interpreter and `.venv`
    exists, re-execute this script with `.venv` without installing any packages.
    """
    missing_deps = False
    try:
        import cv2  # noqa: F401
        import openpyxl  # noqa: F401
    except ImportError:
        missing_deps = True

    if not missing_deps or os.environ.get("SIGNA_PREPARE_REEXEC") == "1":
        return

    project_root = get_project_root()
    candidates = [
        project_root / ".venv" / "Scripts" / "python.exe",
        project_root / ".venv" / "bin" / "python",
    ]
    for venv_python in candidates:
        if (
            venv_python.is_file()
            and venv_python.resolve() != Path(sys.executable).resolve()
        ):
            env = os.environ.copy()
            env["SIGNA_PREPARE_REEXEC"] = "1"
            completed = subprocess.run(
                [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]],
                env=env,
            )
            sys.exit(completed.returncode)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments controlling existing-output safety behavior."""
    parser = argparse.ArgumentParser(
        description=(
            "Prepare the deduplicated ISLVT dataset under data/processed/islvt/ "
            "without modifying data/raw/islvt/ or overwriting existing processed data."
        )
    )
    parser.add_argument(
        "--on-existing",
        choices=("abort", "skip", "timestamped"),
        default="abort",
        help=(
            "Safe strategy when data/processed/islvt/ already contains data: "
            "'abort' (default, refuse to overwrite), "
            "'skip' (exit cleanly without changes), or "
            "'timestamped' (write to data/processed/islvt_<timestamp>/)."
        ),
    )
    return parser.parse_args(argv)


def find_islvt_zip(raw_dir: Path) -> Path:
    """Locate the original ISLVT ZIP archive inside `data/raw/islvt/`."""
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: '{raw_dir}'")

    preferred = raw_dir / DEFAULT_ZIP_NAME
    if preferred.is_file():
        return preferred

    zips = sorted(
        p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() == ".zip"
    )
    if not zips:
        raise FileNotFoundError(f"No ZIP archive found inside '{raw_dir}'.")

    for candidate in zips:
        if "islvt" in candidate.name.lower():
            return candidate
    return zips[0]


def is_ignored_zip_entry(entry_name: str) -> bool:
    """Ignore macOS metadata folders and Office lock files."""
    parts = PurePosixPath(entry_name).parts
    if any(part == "__MACOSX" for part in parts):
        return True
    basename = PurePosixPath(entry_name).name
    return basename.startswith("._") or basename.startswith("~$")


def find_excel_member(zf: zipfile.ZipFile) -> str:
    """Find the Excel annotation workbook inside the ZIP archive."""
    candidates = sorted(
        (
            info.filename
            for info in zf.infolist()
            if not info.is_dir()
            and not is_ignored_zip_entry(info.filename)
            and PurePosixPath(info.filename).suffix.lower() in EXCEL_EXTENSIONS
        ),
        key=str.lower,
    )
    if not candidates:
        raise FileNotFoundError(
            "No .xlsx/.xlsm Excel workbook found inside the ZIP archive."
        )
    return candidates[0]


def normalize_header_text(value: object) -> str:
    """Normalize header cell text only for matching target column names."""
    if value is None:
        return ""
    return " ".join(str(value).strip().lower().split())


def detect_target_columns(rows: list[tuple[object, ...]]) -> tuple[int, dict[str, int]]:
    """
    Locate header row and return column indices ONLY for:
    - sentence number (`sr_no`)
    - English sentence (`english`)
    - ISL gloss (`gloss`)

    Any Marathi column is intentionally left unmapped and never read.
    """
    for row_idx, row in enumerate(rows[:25]):
        col_map: dict[str, int] = {}
        for col_idx, cell in enumerate(row):
            header = normalize_header_text(cell)
            if not header:
                continue
            if header in {
                "sr.no",
                "sr no",
                "s.no",
                "sno",
                "sentence no",
                "sentence number",
                "id",
            }:
                col_map.setdefault("sr_no", col_idx)
            elif "english" in header:
                col_map.setdefault("english", col_idx)
            elif "gloss" in header:
                col_map.setdefault("gloss", col_idx)

        if {"sr_no", "english", "gloss"}.issubset(col_map.keys()):
            return row_idx, col_map

    raise ValueError(
        "Could not locate required columns (sentence number, English sentence, ISL gloss) "
        "in the Excel workbook."
    )


def safe_cell(row: tuple[object, ...], idx: int) -> object:
    """Return cell value at `idx`, or None if the row is shorter."""
    return row[idx] if idx < len(row) else None


def is_blank_value(value: object) -> bool:
    """Return True if a cell is None or whitespace-only."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    return False


def preserve_original_text(value: object) -> str | None:
    """Preserve original annotation text without spellchecking or rewriting."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return str(value)


def parse_sentence_number(value: object) -> int | None:
    """Parse an integer sentence number safely."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
    return None


def read_annotations_from_zip(
    zf: zipfile.ZipFile,
    excel_member: str,
) -> tuple[str, list[AnnotationRecord]]:
    """
    Read only sentence number, English sentence, and ISL gloss from the Excel
    workbook inside the ZIP. Completely ignores the Marathi column.
    """
    import openpyxl

    excel_bytes = zf.read(excel_member)
    wb = openpyxl.load_workbook(
        io.BytesIO(excel_bytes),
        read_only=True,
        data_only=True,
    )
    try:
        sheet_name = wb.sheetnames[0]
        ws = wb[sheet_name]
        all_rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()

    header_idx, col_map = detect_target_columns(all_rows)
    sr_col = col_map["sr_no"]
    eng_col = col_map["english"]
    gloss_col = col_map["gloss"]

    records: list[AnnotationRecord] = []
    for row_idx in range(header_idx + 1, len(all_rows)):
        row = all_rows[row_idx]
        raw_sr = safe_cell(row, sr_col)
        raw_eng = safe_cell(row, eng_col)
        raw_gloss = safe_cell(row, gloss_col)

        # Skip blank separator rows across the three target columns.
        if (
            is_blank_value(raw_sr)
            and is_blank_value(raw_eng)
            and is_blank_value(raw_gloss)
        ):
            continue

        records.append(
            AnnotationRecord(
                excel_row=row_idx + 1,
                sentence_number=parse_sentence_number(raw_sr),
                english_sentence=preserve_original_text(raw_eng),
                isl_gloss=preserve_original_text(raw_gloss),
            )
        )

    return sheet_name, records


def extract_sentence_number(filename: str) -> int | None:
    """Extract the leading integer sentence number from a video filename."""
    match = LEADING_SENTENCE_NUM_RE.match(filename)
    return int(match.group(1)) if match else None


def compute_zip_member_sha256(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> str:
    """Compute SHA-256 directly from a ZIP entry stream without writing to disk."""
    hasher = hashlib.sha256()
    with zf.open(info, "r") as stream:
        while True:
            chunk = stream.read(STREAM_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def scan_and_hash_zip_videos(zf: zipfile.ZipFile) -> list[ZipVideoCandidate]:
    """Read all video entries from the ZIP and compute their SHA-256 hashes."""
    infos = [
        info
        for info in zf.infolist()
        if not info.is_dir()
        and not is_ignored_zip_entry(info.filename)
        and PurePosixPath(info.filename).suffix.lower() in VIDEO_EXTENSIONS
    ]
    infos.sort(
        key=lambda info: (
            extract_sentence_number(PurePosixPath(info.filename).name) is None,
            extract_sentence_number(PurePosixPath(info.filename).name) or 0,
            PurePosixPath(info.filename).name.lower(),
        )
    )

    candidates: list[ZipVideoCandidate] = []
    total = len(infos)
    print(
        f"Hashing {total} video(s) directly from ZIP stream for SHA-256 deduplication..."
    )
    for idx, info in enumerate(infos, start=1):
        if idx == 1 or idx % 25 == 0 or idx == total:
            print(f"  SHA-256 scan: {idx}/{total}")
        basename = PurePosixPath(info.filename).name
        candidates.append(
            ZipVideoCandidate(
                zip_path=info.filename,
                filename=basename,
                sentence_number=extract_sentence_number(basename),
                size_bytes=info.file_size,
                sha256=compute_zip_member_sha256(zf, info),
            )
        )
    return candidates


def canonical_sort_key(candidate: ZipVideoCandidate) -> tuple[int, int, str]:
    """
    Order candidates deterministically when two files within the same sentence
    share the exact same SHA-256 hash so the cleaner filename is retained.
    """
    lower_name = candidate.filename.lower()
    copy_penalty = 1 if ("- copy" in lower_name or "copy-" in lower_name) else 0
    return (copy_penalty, len(candidate.filename), lower_name)


def find_cross_sentence_hash_conflicts(
    candidates: list[ZipVideoCandidate],
) -> dict[str, list[ZipVideoCandidate]]:
    """
    Detect any SHA-256 hash that appears across different sentence numbers
    (or mixes numbered and unnumbered videos). These must never be silently excluded.
    """
    by_hash: dict[str, list[ZipVideoCandidate]] = defaultdict(list)
    for item in candidates:
        by_hash[item.sha256].append(item)

    conflicts: dict[str, list[ZipVideoCandidate]] = {}
    for sha256, items in by_hash.items():
        distinct_sentences = {item.sentence_number for item in items}
        if len(distinct_sentences) > 1:
            conflicts[sha256] = sorted(
                items,
                key=lambda c: (
                    c.sentence_number is None,
                    c.sentence_number or 0,
                    c.filename.lower(),
                ),
            )
    return conflicts


def deduplicate_videos_by_sha256(
    candidates: list[ZipVideoCandidate],
) -> tuple[list[ZipVideoCandidate], list[ExcludedDuplicate], set[int]]:
    """
    Deduplicate videos ONLY within the same sentence number using SHA-256.

    - First checks for identical SHA-256 hashes across different sentence numbers;
      if any exist, raises RuntimeError listing all conflicting files so nothing
      is silently excluded.
    - Within each sentence, if multiple videos share an identical SHA-256 hash,
      retains one copy and excludes the redundant copy/copies.
    - If a sentence's two videos have different SHA-256 hashes, retains both.
    """
    cross_conflicts = find_cross_sentence_hash_conflicts(candidates)
    if cross_conflicts:
        lines = [
            "Identical SHA-256 hash(es) detected across DIFFERENT sentence numbers. "
            "Stopping without silently excluding conflicting files:"
        ]
        for sha256, items in sorted(cross_conflicts.items()):
            lines.append(f"  SHA-256 {sha256}:")
            for item in items:
                lines.append(
                    f"    - Sentence {item.sentence_number}: '{item.zip_path}'"
                )
        raise RuntimeError("\n".join(lines))

    retained: list[ZipVideoCandidate] = []
    excluded: list[ExcludedDuplicate] = []
    dedup_sentences: set[int] = set()

    by_sentence: dict[int | None, list[ZipVideoCandidate]] = defaultdict(list)
    for item in candidates:
        by_sentence[item.sentence_number].append(item)

    sorted_keys = sorted(k for k in by_sentence if k is not None)
    if None in by_sentence:
        sorted_keys.append(None)  # type: ignore[arg-type]

    for sentence_num in sorted_keys:
        group = sorted(by_sentence[sentence_num], key=canonical_sort_key)
        kept_hashes_in_sentence: dict[str, ZipVideoCandidate] = {}

        for item in group:
            existing = kept_hashes_in_sentence.get(item.sha256)
            if existing is not None:
                excluded.append(
                    ExcludedDuplicate(
                        sentence_number=sentence_num,
                        excluded_filename=item.filename,
                        excluded_zip_path=item.zip_path,
                        retained_filename=existing.filename,
                        sha256=item.sha256,
                        size_bytes=item.size_bytes,
                    )
                )
                if sentence_num is not None:
                    dedup_sentences.add(sentence_num)
                continue

            kept_hashes_in_sentence[item.sha256] = item
            retained.append(item)

    return retained, excluded, dedup_sentences


def validate_pre_extraction(
    annotations: list[AnnotationRecord],
    retained_videos: list[ZipVideoCandidate],
    excluded_duplicates: list[ExcludedDuplicate],
) -> tuple[dict[int, AnnotationRecord], list[str]]:
    """
    Validate annotations, video alignment, duplicate hashes, and filename
    uniqueness before writing any files to `data/processed/`.
    """
    errors: list[str] = []
    ann_by_num: dict[int, AnnotationRecord] = {}

    for rec in annotations:
        if rec.sentence_number is None:
            errors.append(
                f"Annotation row {rec.excel_row} has missing/invalid sentence number."
            )
            continue
        if rec.sentence_number in ann_by_num:
            errors.append(
                f"Duplicate annotation for sentence {rec.sentence_number} (row {rec.excel_row})."
            )
            continue
        if is_blank_value(rec.english_sentence):
            errors.append(
                f"Sentence {rec.sentence_number} (row {rec.excel_row}) has empty English sentence."
            )
        if is_blank_value(rec.isl_gloss):
            errors.append(
                f"Sentence {rec.sentence_number} (row {rec.excel_row}) has empty ISL gloss."
            )
        ann_by_num[rec.sentence_number] = rec

    retained_hashes: set[str] = set()
    retained_filenames: set[str] = set()
    videos_per_sentence: dict[int, int] = defaultdict(int)

    for vid in retained_videos:
        if vid.sentence_number is None:
            errors.append(
                f"Retained video '{vid.filename}' has no leading sentence number."
            )
        else:
            videos_per_sentence[vid.sentence_number] += 1
            if vid.sentence_number not in ann_by_num:
                errors.append(
                    f"Retained video '{vid.filename}' (sentence {vid.sentence_number}) "
                    "has no matching annotation."
                )

        if vid.sha256 in retained_hashes:
            errors.append(
                f"Duplicate SHA-256 hash detected in retained set: {vid.sha256}"
            )
        retained_hashes.add(vid.sha256)

        if vid.filename in retained_filenames:
            errors.append(
                f"Duplicate output video filename collision: '{vid.filename}'"
            )
        retained_filenames.add(vid.filename)

    for sentence_num in sorted(ann_by_num):
        if videos_per_sentence[sentence_num] == 0:
            errors.append(f"Annotated sentence {sentence_num} has no retained videos.")

    # Verify excluded duplicates actually match retained hashes in the same sentence.
    retained_by_sentence_hash = {
        (vid.sentence_number, vid.sha256) for vid in retained_videos
    }
    for dup in excluded_duplicates:
        if (dup.sentence_number, dup.sha256) not in retained_by_sentence_hash:
            errors.append(
                f"Excluded duplicate '{dup.excluded_filename}' (sentence {dup.sentence_number}) "
                f"hash {dup.sha256} not found among retained videos for that sentence."
            )

    return ann_by_num, errors


def inspect_written_video_opencv(video_path: Path) -> dict[str, object]:
    """
    Open the video with OpenCV and decode EVERY frame until normal end-of-stream
    to detect empty/invalid frames and genuine decoding failures, while recording
    the actual decoded frame count and video metadata.
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(
                f"OpenCV failed to open written video '{video_path.name}'."
            )

        raw_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        raw_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        raw_reported_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

        reported_frames = (
            int(round(raw_reported_frames))
            if raw_reported_frames is not None and raw_reported_frames > 0
            else None
        )
        width = int(round(raw_width)) if raw_width and raw_width > 0 else 0
        height = int(round(raw_height)) if raw_height and raw_height > 0 else 0
        fps = float(raw_fps) if raw_fps and raw_fps > 0 else 0.0

        decoded_frames = 0
        expected_shape: tuple[int, int] | None = None

        # Use grab() + retrieve() instead of read() so packet demuxing is
        # separated from frame decoding:
        # - grab() returns False at normal end-of-stream (or fatal demux/I/O end).
        # - If grab() succeeds, retrieve() failing indicates a genuine frame
        #   decoding failure on an existing video packet.
        #
        # Limitation of OpenCV's Python VideoCapture API:
        # OpenCV does not expose the underlying backend (e.g. FFmpeg) EOF flag
        # vs. I/O or truncation error codes. Consequently, a file truncated
        # cleanly on a packet boundary will cause grab() to return False early
        # without raising an exception. Likewise, CAP_PROP_FRAME_COUNT comes from
        # container header metadata and can be inaccurate (e.g., VFR or B-frame
        # reordering), so a mismatch with reported_frames alone must not classify
        # a successfully decoded video as corrupt.
        while True:
            grabbed = cap.grab()
            if not grabbed:
                break

            retrieved, frame = cap.retrieve()
            if not retrieved:
                raise RuntimeError(
                    f"Decoding failure at frame {decoded_frames} in '{video_path.name}': "
                    "packet was grabbed but could not be decoded."
                )

            if frame is None or getattr(frame, "size", 0) == 0:
                raise RuntimeError(
                    f"Empty/corrupt decoded frame at index {decoded_frames} in '{video_path.name}'."
                )

            frame_h, frame_w = frame.shape[:2]
            if frame_w <= 0 or frame_h <= 0:
                raise RuntimeError(
                    f"Invalid frame dimensions {frame_w}x{frame_h} at frame {decoded_frames} "
                    f"in '{video_path.name}'."
                )

            if expected_shape is None:
                expected_shape = (frame_h, frame_w)
                if width == 0:
                    width = frame_w
                if height == 0:
                    height = frame_h
            elif (frame_h, frame_w) != expected_shape:
                raise RuntimeError(
                    f"Inconsistent frame dimensions in '{video_path.name}' at frame "
                    f"{decoded_frames}: expected {expected_shape[1]}x{expected_shape[0]}, "
                    f"got {frame_w}x{frame_h}."
                )

            decoded_frames += 1

        if decoded_frames == 0:
            raise RuntimeError(
                f"Zero frames could be decoded from '{video_path.name}'."
            )

        if reported_frames is not None and decoded_frames != reported_frames:
            print(
                f"  [NOTE] '{video_path.name}': container reported {reported_frames} frame(s), "
                f"actual decoded frame count is {decoded_frames} (using actual count)."
            )

        if width <= 0 or height <= 0 or fps <= 0:
            raise RuntimeError(
                f"Invalid video metadata for '{video_path.name}': "
                f"res={width}x{height}, fps={fps}, decoded_frames={decoded_frames}."
            )

        duration_sec = decoded_frames / fps
        return {
            "width": width,
            "height": height,
            "fps": round(fps, 4),
            "frame_count": decoded_frames,
            "duration_sec": round(duration_sec, 4),
            "resolution": f"{width}x{height}",
        }
    finally:
        cap.release()


def compute_disk_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hash of a file written on disk to verify integrity."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(STREAM_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def extract_and_build_manifest(
    zf: zipfile.ZipFile,
    staging_dir: Path,
    retained_videos: list[ZipVideoCandidate],
    ann_by_num: dict[int, AnnotationRecord],
    dedup_sentences: set[int],
) -> list[ManifestRow]:
    """
    Stream each retained video into `staging_dir/videos/`, verify disk SHA-256
    and complete-video OpenCV decoding, and write `staging_dir/manifest.csv`.
    """
    videos_dir = staging_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    counts_per_sentence: dict[int, int] = defaultdict(int)
    for vid in retained_videos:
        if vid.sentence_number is not None:
            counts_per_sentence[vid.sentence_number] += 1

    manifest_rows: list[ManifestRow] = []
    total = len(retained_videos)
    print(f"Extracting and fully decoding {total} retained video(s) in staging area...")

    for idx, vid in enumerate(retained_videos, start=1):
        assert vid.sentence_number is not None
        ann = ann_by_num[vid.sentence_number]
        assert ann.english_sentence is not None and ann.isl_gloss is not None

        if idx == 1 or idx % 20 == 0 or idx == total:
            print(f"  Staging & full decode: {idx}/{total} ({vid.filename})")

        dest_path = videos_dir / vid.filename
        write_hasher = hashlib.sha256()
        with zf.open(vid.zip_path, "r") as src, dest_path.open("wb") as dst:
            while True:
                chunk = src.read(STREAM_CHUNK_SIZE)
                if not chunk:
                    break
                write_hasher.update(chunk)
                dst.write(chunk)

        if write_hasher.hexdigest() != vid.sha256:
            raise RuntimeError(
                f"Stream SHA-256 mismatch while writing '{vid.filename}'."
            )

        disk_size = dest_path.stat().st_size
        if disk_size != vid.size_bytes:
            raise RuntimeError(
                f"File size mismatch for '{vid.filename}': expected {vid.size_bytes}, got {disk_size}."
            )

        disk_sha256 = compute_disk_file_sha256(dest_path)
        if disk_sha256 != vid.sha256:
            raise RuntimeError(
                f"Disk verification SHA-256 mismatch for '{vid.filename}'."
            )

        meta = inspect_written_video_opencv(dest_path)

        manifest_rows.append(
            ManifestRow(
                sample_id=f"islvt_{idx:03d}",
                sentence_number=vid.sentence_number,
                english_sentence=ann.english_sentence,
                isl_gloss=ann.isl_gloss,
                video_filename=vid.filename,
                video_relative_path=f"videos/{vid.filename}",
                original_zip_path=vid.zip_path,
                sha256=disk_sha256,
                file_size_bytes=disk_size,
                duration_sec=float(meta["duration_sec"]),
                fps=float(meta["fps"]),
                frame_count=int(meta["frame_count"]),
                width=int(meta["width"]),
                height=int(meta["height"]),
                resolution=str(meta["resolution"]),
                retained_videos_for_sentence=counts_per_sentence[vid.sentence_number],
                duplicate_pair_deduplicated=(vid.sentence_number in dedup_sentences),
            )
        )

    manifest_path = staging_dir / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=MANIFEST_FIELDNAMES)
        writer.writeheader()
        for row in manifest_rows:
            writer.writerow(
                {
                    "sample_id": row.sample_id,
                    "sentence_number": row.sentence_number,
                    "english_sentence": row.english_sentence,
                    "isl_gloss": row.isl_gloss,
                    "video_filename": row.video_filename,
                    "video_relative_path": row.video_relative_path,
                    "original_zip_path": row.original_zip_path,
                    "sha256": row.sha256,
                    "file_size_bytes": row.file_size_bytes,
                    "duration_sec": row.duration_sec,
                    "fps": row.fps,
                    "frame_count": row.frame_count,
                    "width": row.width,
                    "height": row.height,
                    "resolution": row.resolution,
                    "retained_videos_for_sentence": row.retained_videos_for_sentence,
                    "duplicate_pair_deduplicated": row.duplicate_pair_deduplicated,
                }
            )

    return manifest_rows


def validate_final_output(
    output_dir: Path,
    expected_rows: list[ManifestRow],
    ann_by_num: dict[int, AnnotationRecord],
    retained_videos: list[ZipVideoCandidate],
) -> None:
    """
    Perform strict final validation against `manifest.csv`, disk files, and
    source workbook annotations:
    - Exact sentence number -> English sentence & ISL gloss match
    - Every referenced video file exists on disk
    - Recalculated SHA-256 and file size match every manifest entry and source ZIP
    - Retained video counts per sentence match manifest & expectations
    - No missing or unexpected files exist in `videos/`
    """
    manifest_path = output_dir / "manifest.csv"
    videos_dir = output_dir / "videos"
    if not manifest_path.is_file():
        raise RuntimeError(f"Missing manifest file at '{manifest_path}'.")
    if not videos_dir.is_dir():
        raise RuntimeError(f"Missing videos directory at '{videos_dir}'.")

    with manifest_path.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames != MANIFEST_FIELDNAMES:
            raise RuntimeError(
                f"Manifest header mismatch: expected {MANIFEST_FIELDNAMES}, got {reader.fieldnames}."
            )
        csv_rows = list(reader)

    if len(csv_rows) != len(expected_rows) or len(csv_rows) != len(retained_videos):
        raise RuntimeError(
            f"Manifest row count mismatch: csv={len(csv_rows)}, "
            f"expected={len(expected_rows)}, retained={len(retained_videos)}."
        )

    expected_by_filename = {vid.filename: vid for vid in retained_videos}
    expected_counts_per_sentence: dict[int, int] = defaultdict(int)
    for vid in retained_videos:
        assert vid.sentence_number is not None
        expected_counts_per_sentence[vid.sentence_number] += 1

    seen_hashes: set[str] = set()
    seen_filenames: set[str] = set()
    actual_counts_per_sentence: dict[int, int] = defaultdict(int)

    print("Running final manifest & disk integrity validation...")
    for row in csv_rows:
        filename = row["video_filename"]
        rel_path = row["video_relative_path"]
        if rel_path != f"videos/{filename}":
            raise RuntimeError(
                f"Inconsistent video_relative_path for '{filename}': '{rel_path}'."
            )

        video_path = output_dir / rel_path
        if not video_path.is_file():
            raise RuntimeError(
                f"Manifest references missing video file: '{video_path}'."
            )

        if filename in seen_filenames:
            raise RuntimeError(f"Duplicate video_filename in manifest: '{filename}'.")
        seen_filenames.add(filename)

        if filename not in expected_by_filename:
            raise RuntimeError(f"Unexpected video in manifest: '{filename}'.")
        source_vid = expected_by_filename[filename]

        try:
            sentence_num = int(row["sentence_number"])
        except ValueError as exc:
            raise RuntimeError(
                f"Invalid sentence_number in manifest for '{filename}': {exc}"
            ) from exc

        if sentence_num != source_vid.sentence_number:
            raise RuntimeError(
                f"Sentence number mismatch for '{filename}': manifest={sentence_num}, "
                f"expected={source_vid.sentence_number}."
            )

        if sentence_num not in ann_by_num:
            raise RuntimeError(
                f"Sentence {sentence_num} in manifest has no workbook annotation."
            )
        ann = ann_by_num[sentence_num]

        # Verify exact unmodified English sentence and ISL gloss against workbook.
        if row["english_sentence"] != ann.english_sentence:
            raise RuntimeError(
                f"English sentence mismatch for sentence {sentence_num} ('{filename}'): "
                f"manifest={row['english_sentence']!r}, workbook={ann.english_sentence!r}."
            )
        if row["isl_gloss"] != ann.isl_gloss:
            raise RuntimeError(
                f"ISL gloss mismatch for sentence {sentence_num} ('{filename}'): "
                f"manifest={row['isl_gloss']!r}, workbook={ann.isl_gloss!r}."
            )
        if is_blank_value(row["english_sentence"]) or is_blank_value(row["isl_gloss"]):
            raise RuntimeError(
                f"Blank annotation found in manifest row {row['sample_id']}."
            )

        # Recalculate and verify file size and SHA-256 on disk.
        actual_size = video_path.stat().st_size
        manifest_size = int(row["file_size_bytes"])
        if actual_size != manifest_size or actual_size != source_vid.size_bytes:
            raise RuntimeError(
                f"File size verification failed for '{filename}': "
                f"disk={actual_size}, manifest={manifest_size}, source={source_vid.size_bytes}."
            )

        actual_sha256 = compute_disk_file_sha256(video_path)
        if actual_sha256 != row["sha256"] or actual_sha256 != source_vid.sha256:
            raise RuntimeError(
                f"SHA-256 verification failed for '{filename}': "
                f"disk={actual_sha256}, manifest={row['sha256']}, source={source_vid.sha256}."
            )

        if actual_sha256 in seen_hashes:
            raise RuntimeError(
                f"Duplicate SHA-256 found in final manifest: {actual_sha256}."
            )
        seen_hashes.add(actual_sha256)

        actual_counts_per_sentence[sentence_num] += 1

    # Verify retained video counts per sentence match both manifest column and expectations.
    for row in csv_rows:
        sentence_num = int(row["sentence_number"])
        declared_count = int(row["retained_videos_for_sentence"])
        actual_count = actual_counts_per_sentence[sentence_num]
        expected_count = expected_counts_per_sentence[sentence_num]
        if declared_count != actual_count or actual_count != expected_count:
            raise RuntimeError(
                f"Retained video count mismatch for sentence {sentence_num}: "
                f"manifest_col={declared_count}, actual={actual_count}, expected={expected_count}."
            )

    missing_sentences = sorted(
        set(ann_by_num.keys()) - set(actual_counts_per_sentence.keys())
    )
    if missing_sentences:
        raise RuntimeError(
            f"Annotated sentences missing from final manifest: {missing_sentences}"
        )

    # Verify no unexpected or missing files exist inside videos/.
    disk_entries = list(videos_dir.iterdir())
    non_files = [p.name for p in disk_entries if not p.is_file()]
    if non_files:
        raise RuntimeError(
            f"Unexpected non-file entries in '{videos_dir}': {non_files}"
        )

    disk_filenames = {p.name for p in disk_entries}
    expected_filenames = set(expected_by_filename.keys())
    missing_on_disk = sorted(expected_filenames - disk_filenames)
    unexpected_on_disk = sorted(disk_filenames - expected_filenames)
    if missing_on_disk or unexpected_on_disk:
        raise RuntimeError(
            f"Video directory mismatch: missing={missing_on_disk}, unexpected={unexpected_on_disk}"
        )


def resolve_target_output_dir(
    default_output_dir: Path,
    on_existing: str,
) -> Path | None:
    """
    Apply the explicit existing-folder safety policy before creating outputs.

    Refuses to reuse any already-existing target directory (even if empty),
    never merges into an existing folder, and never deletes, replaces, or
    overwrites existing files or folders.
    """
    if not default_output_dir.exists() and not default_output_dir.is_symlink():
        return default_output_dir

    if on_existing == "abort":
        print(
            f"[ERROR] Output path already exists: '{default_output_dir}'\n"
            "Refusing to merge into, delete, replace, or overwrite an existing path.\n"
            "Re-run with an explicit safe strategy:\n"
            "  --on-existing skip         Leave existing path untouched\n"
            "  --on-existing timestamped  Write to a new unique data/processed/islvt_<timestamp>/ folder"
        )
        return None

    if on_existing == "skip":
        print(
            f"[INFO] Output path already exists: '{default_output_dir}'.\n"
            "Skipping preparation (--on-existing skip). Existing data was NOT modified."
        )
        return None

    if on_existing == "timestamped":
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = default_output_dir.parent / f"{PROCESSED_FOLDER_NAME}_{stamp}"
        suffix_idx = 1
        while candidate.exists() or candidate.is_symlink():
            candidate = (
                default_output_dir.parent
                / f"{PROCESSED_FOLDER_NAME}_{stamp}_{suffix_idx}"
            )
            suffix_idx += 1
        print(f"[INFO] Writing new unique versioned output folder: '{candidate}'")
        return candidate

    raise ValueError(f"Unsupported --on-existing mode: {on_existing}")


def promote_staging_directory(
    staging_dir: Path,
    target_output_dir: Path,
) -> None:
    """
    Safely promote validated staging output to a brand-new `target_output_dir`.

    Refuses promotion if `target_output_dir` already exists (even if empty),
    never merges staged files into an existing directory, and never deletes,
    replaces, or overwrites existing files or folders.
    """
    if target_output_dir.exists() or target_output_dir.is_symlink():
        raise RuntimeError(
            f"Refusing promotion: target output path '{target_output_dir}' already exists "
            "(even if empty). Existing folders are never merged, deleted, replaced, or overwritten."
        )

    shutil.move(str(staging_dir), str(target_output_dir))


def print_summary(
    zip_path: Path,
    excel_member: str,
    sheet_name: str,
    output_dir: Path,
    annotations: list[AnnotationRecord],
    all_candidates: list[ZipVideoCandidate],
    excluded_duplicates: list[ExcludedDuplicate],
    manifest_rows: list[ManifestRow],
) -> None:
    """Print a clear summary of dataset preparation and validation results."""
    total_size_gb = sum(r.file_size_bytes for r in manifest_rows) / (1024**3)
    unique_sentences = len({r.sentence_number for r in manifest_rows})
    two_video_sentences = len(
        {
            r.sentence_number
            for r in manifest_rows
            if r.retained_videos_for_sentence == 2
        }
    )
    one_video_sentences = len(
        {
            r.sentence_number
            for r in manifest_rows
            if r.retained_videos_for_sentence == 1
        }
    )

    print()
    print("=" * 82)
    print("ISLVT DATASET PREPARATION SUMMARY")
    print("=" * 82)
    print(f"Source ZIP (unchanged)    : {zip_path}")
    print(f"Excel workbook (in ZIP)   : {excel_member} ({sheet_name})")
    print(
        "Columns extracted         : sentence_number, english_sentence, isl_gloss (Marathi ignored)"
    )
    print(f"Processed output folder   : {output_dir}")
    print(f"Manifest CSV              : {output_dir / 'manifest.csv'}")
    print(f"Processed videos folder   : {output_dir / 'videos'}")
    print(f"Annotations loaded        : {len(annotations)}")
    print(f"Original ZIP videos       : {len(all_candidates)}")
    print(f"SHA-256 duplicates removed: {len(excluded_duplicates)}")
    print(f"Retained videos           : {len(manifest_rows)} ({total_size_gb:.4f} GB)")
    print(f"Unique sentences covered  : {unique_sentences}")
    print(f"  - 2 videos retained     : {two_video_sentences} sentence(s)")
    print(f"  - 1 video retained      : {one_video_sentences} sentence(s)")

    print("\nExcluded within-sentence SHA-256 duplicate copies:")
    if not excluded_duplicates:
        print("  None")
    else:
        for dup in excluded_duplicates:
            print(
                f"  - Sentence {dup.sentence_number}: excluded '{dup.excluded_filename}' "
                f"(identical SHA-256 {dup.sha256[:12]}... to retained '{dup.retained_filename}')"
            )

    print(
        "\nValidation status         : PASSED "
        "(annotations, within-sentence SHA-256 dedup, full OpenCV decode, "
        "disk SHA-256 & manifest verification)"
    )
    print("=" * 82)


def main(argv: list[str] | None = None) -> int:
    """Execute the ISLVT dataset preparation workflow safely."""
    maybe_reexec_with_venv()
    args = parse_args(argv)

    print("SIGNa Bridge - ISLVT Dataset Preparation")
    print("-" * 82)

    try:
        import cv2  # noqa: F401
        import openpyxl  # noqa: F401
    except ImportError as exc:
        print(
            f"[ERROR] Missing required dependency ({exc}).\n"
            "Do not install packages automatically here; run with the project's .venv:\n"
            "    .venv\\Scripts\\python.exe src/prepare_islvt_dataset.py"
        )
        return 1

    project_root = get_project_root()
    raw_dir = project_root / RAW_RELATIVE_DIR
    processed_parent = project_root / PROCESSED_PARENT_RELATIVE
    default_output_dir = processed_parent / PROCESSED_FOLDER_NAME

    target_output_dir = resolve_target_output_dir(default_output_dir, args.on_existing)
    if target_output_dir is None:
        return 0 if args.on_existing == "skip" else 1

    try:
        zip_path = find_islvt_zip(raw_dir)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}")
        return 1

    processed_parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=".islvt_staging_", dir=processed_parent))

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            excel_member = find_excel_member(zf)
            sheet_name, annotations = read_annotations_from_zip(zf, excel_member)
            all_candidates = scan_and_hash_zip_videos(zf)
            retained_videos, excluded_duplicates, dedup_sentences = (
                deduplicate_videos_by_sha256(all_candidates)
            )

            ann_by_num, validation_errors = validate_pre_extraction(
                annotations=annotations,
                retained_videos=retained_videos,
                excluded_duplicates=excluded_duplicates,
            )
            if validation_errors:
                print("\n[ERROR] Pre-extraction validation failed:")
                for err in validation_errors:
                    print(f"  - {err}")
                return 1

            manifest_rows = extract_and_build_manifest(
                zf=zf,
                staging_dir=staging_dir,
                retained_videos=retained_videos,
                ann_by_num=ann_by_num,
                dedup_sentences=dedup_sentences,
            )

        validate_final_output(
            output_dir=staging_dir,
            expected_rows=manifest_rows,
            ann_by_num=ann_by_num,
            retained_videos=retained_videos,
        )
        promote_staging_directory(staging_dir, target_output_dir)
    except zipfile.BadZipFile as exc:
        print(f"[ERROR] Invalid or corrupted ZIP archive '{zip_path}': {exc}")
        return 1
    except Exception as exc:
        print(
            f"[ERROR] Dataset preparation failed cleanly (existing data preserved): {exc}"
        )
        return 1
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    print_summary(
        zip_path=zip_path,
        excel_member=excel_member,
        sheet_name=sheet_name,
        output_dir=target_output_dir,
        annotations=annotations,
        all_candidates=all_candidates,
        excluded_duplicates=excluded_duplicates,
        manifest_rows=manifest_rows,
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[INFO] Preparation cancelled by user.")
        sys.exit(130)
