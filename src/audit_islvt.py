"""
Read-only audit script for the ISLVT dataset ZIP in SIGNa Bridge.

Reads `data/raw/islvt/*.zip` directly in memory without extracting, moving,
renaming, deleting, or modifying any dataset files.

Audit scope:
- Locate the Excel workbook inside the ZIP
- Read only sentence number, English sentence, and ISL gloss columns
  (completely ignoring the Marathi column)
- Count non-empty annotation records and preserve original label text
- Extract sentence numbers from video filenames and group videos by sentence
- Report videos per sentence, unmatched annotations/videos, duplicate or
  missing sentence numbers, and empty English/gloss labels

Run from the project root:
    python src/audit_islvt.py
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import io
from pathlib import Path, PurePosixPath
import re
import sys
import zipfile

try:
    import openpyxl
except ImportError:
    print(
        "[ERROR] 'openpyxl' is required to read Excel workbooks inside the ZIP.\n"
        "Please run this script using your project virtual environment, e.g.:\n"
        "    .venv\\Scripts\\python.exe src/audit_islvt.py"
    )
    sys.exit(1)


DATASET_RELATIVE_DIR = Path("data") / "raw" / "islvt"
DEFAULT_ZIP_NAME = "Indian Sign Language Video and Text dataset for sentences (ISLVT).zip"

VIDEO_EXTENSIONS = frozenset({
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
})

EXCEL_EXTENSIONS = frozenset({".xlsx", ".xlsm"})

# Leading integer at the start of a video filename (e.g., "12 grandmother ... .MOV").
LEADING_SENTENCE_NUM_RE = re.compile(r"^\s*(\d+)(?:\D|$)")


@dataclass(frozen=True)
class AnnotationRecord:
    """Stores a single non-empty annotation row with original, unmodified text."""

    excel_row: int
    sentence_number: int | None
    raw_sentence_number: object
    english_sentence: str | None
    isl_gloss: str | None


@dataclass(frozen=True)
class VideoEntry:
    """Stores read-only metadata for a video entry inside the ZIP archive."""

    zip_path: str
    filename: str
    sentence_number: int | None
    size_bytes: int


def resolve_dataset_dir() -> Path:
    """
    Resolve `data/raw/islvt/` relative to the project root.

    Uses the current working directory first (for running from project root)
    and falls back to the repository root derived from `__file__`.
    """
    cwd_candidate = Path.cwd() / DATASET_RELATIVE_DIR
    if cwd_candidate.exists():
        return cwd_candidate

    repo_root = Path(__file__).resolve().parent.parent
    repo_candidate = repo_root / DATASET_RELATIVE_DIR
    if repo_candidate.exists():
        return repo_candidate

    return cwd_candidate


def find_islvt_zip(dataset_dir: Path) -> Path | None:
    """Locate the ISLVT ZIP file inside `dataset_dir` without modifying anything."""
    preferred = dataset_dir / DEFAULT_ZIP_NAME
    if preferred.is_file():
        return preferred

    zip_files = sorted(
        p for p in dataset_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".zip"
    )
    if not zip_files:
        return None

    for candidate in zip_files:
        if "islvt" in candidate.name.lower():
            return candidate
    return zip_files[0]


def is_ignored_zip_entry(entry_name: str) -> bool:
    """Ignore macOS metadata folders and temporary Office lock files."""
    parts = PurePosixPath(entry_name).parts
    if any(part == "__MACOSX" for part in parts):
        return True
    basename = PurePosixPath(entry_name).name
    return basename.startswith("._") or basename.startswith("~$")


def find_excel_member(zf: zipfile.ZipFile) -> str | None:
    """Find the Excel workbook entry inside the open ZIP archive."""
    candidates: list[str] = []
    for info in zf.infolist():
        if info.is_dir() or is_ignored_zip_entry(info.filename):
            continue
        suffix = PurePosixPath(info.filename).suffix.lower()
        if suffix in EXCEL_EXTENSIONS:
            candidates.append(info.filename)

    if not candidates:
        return None

    candidates.sort(key=str.lower)
    return candidates[0]


def normalize_header_text(value: object) -> str:
    """Normalize a header cell ONLY for matching column names."""
    if value is None:
        return ""
    return " ".join(str(value).strip().lower().split())


def detect_target_columns(
    rows: list[tuple[object, ...]],
) -> tuple[int, dict[str, int]]:
    """
    Find the header row and map column indices for:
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

            if header in {"sr.no", "sr no", "s.no", "sno", "sentence no", "sentence number", "id"}:
                col_map.setdefault("sr_no", col_idx)
            elif "english" in header:
                col_map.setdefault("english", col_idx)
            elif "gloss" in header:
                col_map.setdefault("gloss", col_idx)

        if {"sr_no", "english", "gloss"}.issubset(col_map.keys()):
            return row_idx, col_map

    raise ValueError(
        "Could not locate required header columns "
        "(sentence number, English sentence, ISL gloss) in the Excel workbook."
    )


def safe_cell(row: tuple[object, ...], idx: int) -> object:
    """Safely read cell at `idx` from a potentially short Excel row."""
    return row[idx] if idx < len(row) else None


def is_blank_value(value: object) -> bool:
    """Return True if a cell is None or contains only whitespace."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    return False


def preserve_original_text(value: object) -> str | None:
    """
    Preserve the original label string exactly without spelling correction or rewriting.

    Returns None when the cell is None; otherwise returns exact `str` (converting
    non-string primitives if needed).
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return str(value)


def parse_sentence_number(value: object) -> int | None:
    """Parse an integer sentence number safely, returning None if invalid."""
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
) -> tuple[str, int, int, list[AnnotationRecord]]:
    """
    Read only sentence number, English sentence, and ISL gloss from the Excel
    workbook inside the ZIP (read-only, in memory). Marathi is completely ignored.

    Returns:
        (sheet_name, header_excel_row_num, blank_data_rows, non_empty_records)
    """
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
    blank_rows = 0

    for row_idx in range(header_idx + 1, len(all_rows)):
        row = all_rows[row_idx]
        excel_row_num = row_idx + 1

        # Read ONLY the three target columns; never access the Marathi column.
        raw_sr = safe_cell(row, sr_col)
        raw_eng = safe_cell(row, eng_col)
        raw_gloss = safe_cell(row, gloss_col)

        if is_blank_value(raw_sr) and is_blank_value(raw_eng) and is_blank_value(raw_gloss):
            blank_rows += 1
            continue

        records.append(
            AnnotationRecord(
                excel_row=excel_row_num,
                sentence_number=parse_sentence_number(raw_sr),
                raw_sentence_number=raw_sr,
                english_sentence=preserve_original_text(raw_eng),
                isl_gloss=preserve_original_text(raw_gloss),
            )
        )

    return sheet_name, header_idx + 1, blank_rows, records


def extract_video_sentence_number(filename: str) -> int | None:
    """Extract the leading sentence number from a video filename."""
    match = LEADING_SENTENCE_NUM_RE.match(filename)
    if not match:
        return None
    return int(match.group(1))


def read_videos_from_zip(zf: zipfile.ZipFile) -> list[VideoEntry]:
    """List all video files inside the ZIP and extract their sentence numbers."""
    videos: list[VideoEntry] = []
    for info in zf.infolist():
        if info.is_dir() or is_ignored_zip_entry(info.filename):
            continue
        basename = PurePosixPath(info.filename).name
        suffix = PurePosixPath(basename).suffix.lower()
        if suffix not in VIDEO_EXTENSIONS:
            continue

        videos.append(
            VideoEntry(
                zip_path=info.filename,
                filename=basename,
                sentence_number=extract_video_sentence_number(basename),
                size_bytes=info.file_size,
            )
        )

    videos.sort(key=lambda v: (v.sentence_number is None, v.sentence_number or 0, v.filename.lower()))
    return videos


def print_section(title: str) -> None:
    """Print a structured report section header."""
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def find_missing_numbers_in_range(numbers: set[int], start: int, end: int) -> list[int]:
    """Return sorted integers in [start, end] absent from `numbers`."""
    if not numbers or end < start:
        return []
    return [n for n in range(start, end + 1) if n not in numbers]


def print_audit_report(
    zip_path: Path,
    excel_member: str,
    sheet_name: str,
    header_row_num: int,
    blank_rows: int,
    records: list[AnnotationRecord],
    videos: list[VideoEntry],
) -> None:
    """Analyze extracted read-only metadata and print the structured audit report."""
    # Group annotations by sentence number.
    ann_by_num: dict[int, list[AnnotationRecord]] = defaultdict(list)
    invalid_num_records: list[AnnotationRecord] = []
    empty_english_records: list[AnnotationRecord] = []
    empty_gloss_records: list[AnnotationRecord] = []

    for rec in records:
        if rec.sentence_number is None:
            invalid_num_records.append(rec)
        else:
            ann_by_num[rec.sentence_number].append(rec)

        if is_blank_value(rec.english_sentence):
            empty_english_records.append(rec)
        if is_blank_value(rec.isl_gloss):
            empty_gloss_records.append(rec)

    # Group videos by sentence number.
    videos_by_num: dict[int, list[VideoEntry]] = defaultdict(list)
    unparsed_videos: list[VideoEntry] = []
    for vid in videos:
        if vid.sentence_number is None:
            unparsed_videos.append(vid)
        else:
            videos_by_num[vid.sentence_number].append(vid)

    ann_nums = set(ann_by_num.keys())
    vid_nums = set(videos_by_num.keys())
    all_nums = ann_nums | vid_nums

    duplicate_ann_nums = {
        num: recs for num, recs in sorted(ann_by_num.items()) if len(recs) > 1
    }

    annotations_without_videos = sorted(ann_nums - vid_nums)
    videos_without_annotations = sorted(vid_nums - ann_nums)
    matched_nums = sorted(ann_nums & vid_nums)

    max_num = max(all_nums) if all_nums else 0
    missing_from_annotations = find_missing_numbers_in_range(ann_nums, 1, max_num)
    missing_from_videos = find_missing_numbers_in_range(vid_nums, 1, max_num)
    missing_from_both = find_missing_numbers_in_range(all_nums, 1, max_num)

    total_video_bytes = sum(v.size_bytes for v in videos)
    videos_per_sentence_dist = Counter(len(vlist) for vlist in videos_by_num.values())

    # 1. Overview
    print_section("1. AUDIT OVERVIEW")
    print(f"ZIP archive              : {zip_path}")
    print(f"Excel workbook (in ZIP)  : {excel_member}")
    print(f"Worksheet / header row   : {sheet_name} (row {header_row_num})")
    print("Columns read             : sentence number, English sentence, ISL gloss (Marathi ignored)")
    print(f"Non-empty annotations    : {len(records)}")
    print(f"Blank separator rows     : {blank_rows}")
    print(f"Unique annotated numbers : {len(ann_nums)}")
    print(f"Total video files        : {len(videos)} ({total_video_bytes / (1024 ** 3):.4f} GB uncompressed)")
    print(f"Unique video numbers     : {len(vid_nums)}")
    print(f"Matched sentence numbers : {len(matched_nums)}")

    # 2. Videos per sentence
    print_section("2. VIDEOS PER SENTENCE SUMMARY & GROUPING")
    if not videos_by_num:
        print("No videos with valid sentence numbers were found.")
    else:
        print("Video count distribution across sentences:")
        for count_val, sentence_tally in sorted(videos_per_sentence_dist.items()):
            print(f"  - {sentence_tally:>3} sentence(s) have {count_val} video(s)")

        print("\nGrouped videos by sentence number:")
        for num in sorted(videos_by_num.keys()):
            vlist = videos_by_num[num]
            status = "" if num in ann_by_num else " [NO MATCHING ANNOTATION]"
            print(f"  Sentence {num:>3} ({len(vlist)} video(s)){status}:")
            for vid in vlist:
                print(f"      - {vid.filename}")

    # 3. Cross-check mismatches
    print_section("3. ANNOTATION vs. VIDEO MISMATCHES")
    print(f"Annotations with NO matching videos ({len(annotations_without_videos)}):")
    if not annotations_without_videos:
        print("  None")
    else:
        for num in annotations_without_videos:
            rec = ann_by_num[num][0]
            print(
                f"  - Sentence {num} (row {rec.excel_row}): "
                f"English={rec.english_sentence!r} | Gloss={rec.isl_gloss!r}"
            )

    print(f"\nVideo sentence numbers with NO matching annotation ({len(videos_without_annotations)}):")
    if not videos_without_annotations:
        print("  None")
    else:
        for num in videos_without_annotations:
            names = ", ".join(v.filename for v in videos_by_num[num])
            print(f"  - Sentence {num}: {names}")

    print(f"\nVideos with unparseable sentence numbers ({len(unparsed_videos)}):")
    if not unparsed_videos:
        print("  None")
    else:
        for vid in unparsed_videos:
            print(f"  - {vid.zip_path}")

    # 4. Duplicate & missing sentence numbers
    print_section("4. DUPLICATE & MISSING SENTENCE NUMBERS")
    print(f"Duplicate sentence numbers in annotations ({len(duplicate_ann_nums)}):")
    if not duplicate_ann_nums:
        print("  None")
    else:
        for num, recs in duplicate_ann_nums.items():
            row_list = ", ".join(str(r.excel_row) for r in recs)
            print(f"  - Sentence {num} appears {len(recs)} times (Excel rows: {row_list})")

    print(f"\nAnnotation rows with missing/invalid sentence numbers ({len(invalid_num_records)}):")
    if not invalid_num_records:
        print("  None")
    else:
        for rec in invalid_num_records:
            print(
                f"  - Excel row {rec.excel_row}: raw_sr={rec.raw_sentence_number!r} | "
                f"English={rec.english_sentence!r} | Gloss={rec.isl_gloss!r}"
            )

    print(f"\nMissing numbers in annotation sequence 1..{max_num} ({len(missing_from_annotations)}):")
    print(f"  {missing_from_annotations if missing_from_annotations else 'None'}")

    print(f"\nMissing numbers in video sequence 1..{max_num} ({len(missing_from_videos)}):")
    print(f"  {missing_from_videos if missing_from_videos else 'None'}")

    print(f"\nMissing from BOTH annotations and videos in 1..{max_num} ({len(missing_from_both)}):")
    print(f"  {missing_from_both if missing_from_both else 'None'}")

    # 5. Empty English sentences and empty gloss labels
    print_section("5. EMPTY ENGLISH SENTENCES & EMPTY GLOSS LABELS")
    print(f"Empty English sentences ({len(empty_english_records)}):")
    if not empty_english_records:
        print("  None")
    else:
        for rec in empty_english_records:
            print(
                f"  - Excel row {rec.excel_row} (sentence {rec.sentence_number}): "
                f"English={rec.english_sentence!r} | Gloss={rec.isl_gloss!r}"
            )

    print(f"\nEmpty ISL gloss labels ({len(empty_gloss_records)}):")
    if not empty_gloss_records:
        print("  None")
    else:
        for rec in empty_gloss_records:
            print(
                f"  - Excel row {rec.excel_row} (sentence {rec.sentence_number}): "
                f"English={rec.english_sentence!r} | Gloss={rec.isl_gloss!r}"
            )

    # 6. Sample preserved original labels (sanity check, no rewriting)
    print_section("6. SAMPLE PRESERVED ORIGINAL LABELS (FIRST 5 & LAST 5)")
    if not records:
        print("No annotation records found.")
    else:
        sample = records[:5] + (records[-5:] if len(records) > 5 else [])
        for idx, rec in enumerate(sample):
            if idx == 5 and len(records) > 10:
                print("  ...")
            print(
                f"  Row {rec.excel_row:>2} | #{rec.sentence_number!s:>3} | "
                f"English={rec.english_sentence!r} | Gloss={rec.isl_gloss!r}"
            )

    print()
    print("=" * 78)
    print("Audit complete. ZIP archive and dataset files were NOT extracted or modified.")
    print("=" * 78)


def main() -> int:
    """Run the read-only ISLVT ZIP audit and return an exit code."""
    print("SIGNa Bridge - ISLVT Dataset Audit (Read-Only)")
    print("-" * 78)

    dataset_dir = resolve_dataset_dir()
    if not dataset_dir.is_dir():
        print(f"[ERROR] Dataset directory not found: '{dataset_dir}'")
        print(f"Expected relative path from project root: '{DATASET_RELATIVE_DIR}'")
        return 1

    zip_path = find_islvt_zip(dataset_dir)
    if zip_path is None:
        print(f"[ERROR] No ZIP archive found inside '{dataset_dir}'.")
        return 1

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            excel_member = find_excel_member(zf)
            if excel_member is None:
                print(f"[ERROR] No .xlsx/.xlsm Excel workbook found inside '{zip_path.name}'.")
                return 1

            sheet_name, header_row_num, blank_rows, records = read_annotations_from_zip(
                zf,
                excel_member,
            )
            videos = read_videos_from_zip(zf)
    except zipfile.BadZipFile as exc:
        print(f"[ERROR] Invalid or corrupted ZIP file '{zip_path}': {exc}")
        return 1
    except (OSError, KeyError, ValueError) as exc:
        print(f"[ERROR] Failed to audit '{zip_path}': {exc}")
        return 1

    print_audit_report(
        zip_path=zip_path,
        excel_member=excel_member,
        sheet_name=sheet_name,
        header_row_num=header_row_num,
        blank_rows=blank_rows,
        records=records,
        videos=videos,
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[INFO] Audit cancelled by user.")
        sys.exit(130)
    except Exception as exc:
        print(f"\n[ERROR] Unexpected error during audit: {exc}")
        sys.exit(1)
