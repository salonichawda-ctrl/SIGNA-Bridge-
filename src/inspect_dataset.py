"""
Dataset inspection script for the SIGNa Bridge project.

This script recursively scans `data/raw/islvt/` (read-only) and prints a
beginner-friendly summary of its contents, including:
- All files and their extensions
- Total file count, total size (in MB and GB), and counts per extension
- Archive files (ZIP, TAR, RAR, 7z, etc.) without extracting them
- Video files with their names and sizes
- CSV, Excel, and text/annotation files

No files or folders are ever modified, moved, renamed, deleted, or extracted.
Run from the project root:
    python src/inspect_dataset.py
"""

from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
import sys


# Relative path to the raw ISLVT dataset folder from the project root.
DATASET_RELATIVE_PATH = Path("data") / "raw" / "islvt"

# Supported file extension groups (all lowercase, including leading dot).
ARCHIVE_EXTENSIONS = frozenset(
    {
        ".zip",
        ".tar",
        ".gz",
        ".tgz",
        ".bz2",
        ".tbz2",
        ".xz",
        ".txz",
        ".zst",
        ".rar",
        ".7z",
        ".iso",
        ".tar.gz",
        ".tar.bz2",
        ".tar.xz",
        ".tar.zst",
    }
)

VIDEO_EXTENSIONS = frozenset(
    {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".webm",
        ".flv",
        ".wmv",
        ".m4v",
        ".mpeg",
        ".mpg",
        ".3gp",
        ".ts",
    }
)

CSV_EXTENSIONS = frozenset(
    {
        ".csv",
        ".tsv",
    }
)

EXCEL_EXTENSIONS = frozenset(
    {
        ".xlsx",
        ".xls",
        ".xlsm",
        ".xlsb",
        ".ods",
    }
)

TEXT_ANNOTATION_EXTENSIONS = frozenset(
    {
        ".txt",
        ".json",
        ".jsonl",
        ".xml",
        ".yaml",
        ".yml",
        ".srt",
        ".vtt",
        ".eaf",
        ".ann",
        ".md",
    }
)

COMPOUND_ARCHIVE_SUFFIXES = (
    ".tar.gz",
    ".tar.bz2",
    ".tar.xz",
    ".tar.zst",
)

BYTES_PER_KB = 1024
BYTES_PER_MB = 1024**2
BYTES_PER_GB = 1024**3


@dataclass(frozen=True)
class FileRecord:
    """Stores read-only metadata for a single discovered file."""

    name: str
    relative_path: str
    extension: str
    size_bytes: int | None
    error: str | None = None


def resolve_dataset_directory() -> Path:
    """
    Resolve the `data/raw/islvt/` path safely.

    Prefers the path relative to the current working directory (when run from
    the project root) and falls back to the repository root derived from this
    script's location (`src/inspect_dataset.py` -> project root).
    """
    cwd_candidate = Path.cwd() / DATASET_RELATIVE_PATH
    if cwd_candidate.exists():
        return cwd_candidate

    project_root = Path(__file__).resolve().parent.parent
    root_candidate = project_root / DATASET_RELATIVE_PATH
    if root_candidate.exists():
        return root_candidate

    # Return the expected project-root path so error messages stay clear.
    return cwd_candidate


def get_file_extension(file_path: Path) -> str:
    """
    Return the lowercase file extension, handling compound archive suffixes.

    Returns "[no extension]" when a file has no extension.
    """
    lower_name = file_path.name.lower()
    for compound in COMPOUND_ARCHIVE_SUFFIXES:
        if lower_name.endswith(compound) and len(lower_name) > len(compound):
            return compound

    suffix = file_path.suffix.lower()
    return suffix if suffix else "[no extension]"


def format_size(size_bytes: int | None) -> str:
    """Format a byte count into a clean, beginner-friendly size string."""
    if size_bytes is None:
        return "Unknown size"
    if size_bytes < BYTES_PER_KB:
        return f"{size_bytes} B"
    if size_bytes < BYTES_PER_MB:
        return f"{size_bytes / BYTES_PER_KB:.2f} KB"
    if size_bytes < BYTES_PER_GB:
        return f"{size_bytes / BYTES_PER_MB:.2f} MB"
    return f"{size_bytes / BYTES_PER_GB:.2f} GB"


def format_total_mb_gb(total_bytes: int) -> str:
    """Format a total byte count showing both MB and GB."""
    size_mb = total_bytes / BYTES_PER_MB
    size_gb = total_bytes / BYTES_PER_GB
    return f"{size_mb:,.2f} MB ({size_gb:,.4f} GB)"


def scan_directory_safely(dataset_dir: Path) -> tuple[list[FileRecord], int, list[str]]:
    """
    Recursively scan `dataset_dir` without modifying or extracting any files.

    Returns:
        - A sorted list of `FileRecord` objects for every discovered file
        - The number of subdirectories visited (excluding the root folder)
        - A list of human-readable warning/error messages encountered
    """
    records: list[FileRecord] = []
    errors: list[str] = []
    subfolder_count = 0

    def handle_walk_error(walk_err: OSError) -> None:
        """Record directory traversal errors without stopping the scan."""
        target = getattr(walk_err, "filename", None) or "unknown path"
        errors.append(f"Could not access folder '{target}': {walk_err}")

    # followlinks=False prevents infinite symlink loops and avoids leaving the folder.
    for current_root, dir_names, file_names in os.walk(
        dataset_dir,
        topdown=True,
        onerror=handle_walk_error,
        followlinks=False,
    ):
        # Sort names in-place for predictable, alphabetical traversal.
        dir_names.sort(key=str.lower)
        file_names.sort(key=str.lower)
        subfolder_count += len(dir_names)

        root_path = Path(current_root)
        for file_name in file_names:
            file_path = root_path / file_name
            try:
                rel_path = file_path.relative_to(dataset_dir).as_posix()
            except ValueError:
                rel_path = str(file_path)

            extension = get_file_extension(file_path)

            try:
                # lstat/stat only reads metadata; it never opens or modifies the file.
                size_bytes: int | None = file_path.stat().st_size
                file_error: str | None = None
            except OSError as exc:
                size_bytes = None
                file_error = str(exc)
                errors.append(f"Could not read file info for '{rel_path}': {exc}")

            records.append(
                FileRecord(
                    name=file_name,
                    relative_path=rel_path,
                    extension=extension,
                    size_bytes=size_bytes,
                    error=file_error,
                )
            )

    records.sort(key=lambda item: item.relative_path.lower())
    return records, subfolder_count, errors


def print_section_header(title: str) -> None:
    """Print a consistent, readable section header."""
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def print_all_files(records: list[FileRecord]) -> None:
    """Display every discovered file along with its extension and size."""
    print_section_header(f"1. ALL FILES FOUND ({len(records)})")
    if not records:
        print("No files were found in this folder.")
        return

    for index, record in enumerate(records, start=1):
        size_label = format_size(record.size_bytes)
        print(
            f"{index:>4}. {record.relative_path} "
            f"[ext: {record.extension} | size: {size_label}]"
        )


def print_summary_and_extensions(
    records: list[FileRecord],
    subfolder_count: int,
) -> None:
    """Display total file count, total size (MB/GB), and counts by extension."""
    print_section_header("2. DATASET SUMMARY & EXTENSION BREAKDOWN")

    total_files = len(records)
    total_bytes = sum(r.size_bytes for r in records if r.size_bytes is not None)
    unreadable_size_count = sum(1 for r in records if r.size_bytes is None)

    print(f"Total files       : {total_files:,}")
    print(f"Total subfolders  : {subfolder_count:,}")
    print(
        f"Total size        : {format_total_mb_gb(total_bytes)} ({total_bytes:,} bytes)"
    )
    if unreadable_size_count:
        print(f"Unreadable sizes  : {unreadable_size_count} file(s)")

    if not records:
        return

    ext_counts: Counter[str] = Counter()
    ext_bytes: Counter[str] = Counter()
    for record in records:
        ext_counts[record.extension] += 1
        if record.size_bytes is not None:
            ext_bytes[record.extension] += record.size_bytes

    print("\nFile counts by extension:")
    print(f"  {'Extension':<18} {'Count':>8} {'Total Size':>18}")
    print(f"  {'-' * 18} {'-' * 8} {'-' * 18}")

    sorted_extensions = sorted(
        ext_counts.items(),
        key=lambda item: (-item[1], item[0]),
    )
    for ext, count in sorted_extensions:
        size_str = format_size(ext_bytes[ext])
        print(f"  {ext:<18} {count:>8,} {size_str:>18}")


def print_archive_files(records: list[FileRecord]) -> None:
    """List ZIP and other archive files without extracting or opening them."""
    archives = [r for r in records if r.extension in ARCHIVE_EXTENSIONS]
    print_section_header(f"3. ARCHIVE FILES ({len(archives)}) [NOT EXTRACTED]")

    if not archives:
        print("No ZIP or other archive files found.")
        return

    print("Note: These files are listed as-is and were NOT extracted or modified.\n")
    for index, record in enumerate(archives, start=1):
        print(
            f"{index:>4}. {record.relative_path} "
            f"[{record.extension} | {format_size(record.size_bytes)}]"
        )


def print_video_files(records: list[FileRecord]) -> None:
    """List identified video files with their names and sizes."""
    videos = [r for r in records if r.extension in VIDEO_EXTENSIONS]
    total_video_bytes = sum(r.size_bytes for r in videos if r.size_bytes is not None)

    print_section_header(f"4. VIDEO FILES ({len(videos)})")
    if not videos:
        print("No video files found.")
        return

    print(f"Total video size: {format_total_mb_gb(total_video_bytes)}\n")
    for index, record in enumerate(videos, start=1):
        print(
            f"{index:>4}. {record.name} "
            f"(path: {record.relative_path} | size: {format_size(record.size_bytes)})"
        )


def classify_annotation_type(extension: str) -> str | None:
    """Return the human-readable category for CSV, Excel, or text/annotation files."""
    if extension in CSV_EXTENSIONS:
        return "CSV"
    if extension in EXCEL_EXTENSIONS:
        return "Excel"
    if extension in TEXT_ANNOTATION_EXTENSIONS:
        return "Text / Annotation"
    return None


def print_annotation_files(records: list[FileRecord]) -> None:
    """List CSV, Excel, and text/annotation files grouped clearly."""
    categorized: list[tuple[str, FileRecord]] = []
    for record in records:
        category = classify_annotation_type(record.extension)
        if category is not None:
            categorized.append((category, record))

    print_section_header(f"5. CSV, EXCEL & TEXT ANNOTATION FILES ({len(categorized)})")
    if not categorized:
        print("No CSV, Excel, or text annotation files found.")
        return

    category_counts = Counter(category for category, _ in categorized)
    print(
        "Breakdown: "
        f"CSV = {category_counts['CSV']}, "
        f"Excel = {category_counts['Excel']}, "
        f"Text / Annotation = {category_counts['Text / Annotation']}\n"
    )

    for index, (category, record) in enumerate(categorized, start=1):
        print(
            f"{index:>4}. [{category}] {record.relative_path} "
            f"(size: {format_size(record.size_bytes)})"
        )


def print_errors(errors: list[str]) -> None:
    """Display any non-fatal filesystem errors encountered during scanning."""
    if not errors:
        return

    print_section_header(f"WARNINGS / ERRORS ENCOUNTERED ({len(errors)})")
    for index, message in enumerate(errors, start=1):
        print(f"{index:>4}. {message}")


def main() -> int:
    """Run the read-only dataset inspection and return an exit status code."""
    print("SIGNa Bridge - Raw ISLVT Dataset Inspector (Read-Only)")
    print("-" * 70)

    dataset_dir = resolve_dataset_directory()
    print(f"Target folder (relative) : {DATASET_RELATIVE_PATH}")
    print(f"Target folder (resolved) : {dataset_dir}")

    # Safely check if the dataset directory exists and is actually a folder.
    if not dataset_dir.exists():
        print("\n[INFO] Dataset folder does not exist yet.")
        print(
            "Please make sure you run this script from the project root and that\n"
            f"the folder '{DATASET_RELATIVE_PATH}' has been created or populated."
        )
        return 0

    if not dataset_dir.is_dir():
        print(
            f"\n[ERROR] Expected a folder at '{dataset_dir}', but found a file instead."
        )
        return 1

    try:
        records, subfolder_count, errors = scan_directory_safely(dataset_dir)
    except OSError as exc:
        print(f"\n[ERROR] Failed to scan '{dataset_dir}': {exc}")
        return 1

    print_all_files(records)
    print_summary_and_extensions(records, subfolder_count)
    print_archive_files(records)
    print_video_files(records)
    print_annotation_files(records)
    print_errors(errors)

    print()
    print("=" * 70)
    print("Inspection complete. No files were modified, moved, deleted, or extracted.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[INFO] Inspection cancelled by user.")
        sys.exit(130)
    except Exception as exc:  # Safety net so beginners never see a raw crash.
        print(f"\n[ERROR] An unexpected error occurred: {exc}")
        sys.exit(1)
