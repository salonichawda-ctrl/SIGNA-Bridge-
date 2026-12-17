"""
Read-only video quality audit script for the ISLVT ZIP archive in SIGNa Bridge.

Target archive:
    data/raw/islvt/Indian Sign Language Video and Text dataset for sentences (ISLVT).zip

Behavior:
- Never extracts the full ZIP or modifies/deletes/moves/renames dataset files.
- Streams one video at a time from the ZIP into a temporary file, computes its
  SHA-256 hash directly from the ZIP video stream, inspects video quality via
  OpenCV (or FFprobe if OpenCV is unavailable), and immediately deletes the
  temporary file in a `finally` block even if an error occurs.
- Clearly reports if FFprobe is unavailable and never installs anything.
- Groups results by sentence number, compares video pairs per sentence for
  identical SHA-256 hashes, and flags unreadable/undecodable or duplicate files.

Run from the project root:
    python src/audit_video_quality.py
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile


TARGET_ZIP_RELATIVE = (
    Path("data")
    / "raw"
    / "islvt"
    / "Indian Sign Language Video and Text dataset for sentences (ISLVT).zip"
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

LEADING_SENTENCE_NUM_RE = re.compile(r"^\s*(\d+)(?:\D|$)")
STREAM_CHUNK_SIZE = 1024 * 1024  # 1 MiB chunks keep memory usage low.


@dataclass(frozen=True)
class VideoAuditResult:
    """Stores read-only quality and hash audit metrics for a single video."""

    zip_path: str
    filename: str
    sentence_number: int | None
    size_bytes: int
    sha256: str | None
    inspector_used: str
    can_open: bool
    can_decode: bool
    width: int | None
    height: int | None
    fps: float | None
    frame_count: int | None
    duration_sec: float | None
    error: str | None = None

    @property
    def resolution_str(self) -> str:
        """Return formatted resolution like '1920x1080' or 'N/A'."""
        if (
            self.width is not None
            and self.height is not None
            and self.width > 0
            and self.height > 0
        ):
            return f"{self.width}x{self.height}"
        return "N/A"

    @property
    def is_healthy(self) -> bool:
        """Return True when the video opened, decoded, and has no recorded error."""
        return self.can_open and self.can_decode and self.error is None


def get_project_root() -> Path:
    """Return the repository root derived from `src/audit_video_quality.py`."""
    return Path(__file__).resolve().parent.parent


def maybe_reexec_with_venv() -> None:
    """
    If OpenCV (`cv2`) is not installed in the active interpreter and the
    project `.venv` Python exists, re-run this script with `.venv` so
    `python src/audit_video_quality.py` works from the project root even when
    `.venv` has not been manually activated.
    """
    try:
        import cv2  # noqa: F401

        return
    except ImportError:
        pass

    if os.environ.get("SIGNA_AUDIT_REEXEC") == "1":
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
            env["SIGNA_AUDIT_REEXEC"] = "1"
            completed = subprocess.run(
                [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]],
                env=env,
            )
            sys.exit(completed.returncode)


def resolve_zip_path() -> Path:
    """Resolve the target ISLVT ZIP path relative to the project root."""
    cwd_candidate = Path.cwd() / TARGET_ZIP_RELATIVE
    if cwd_candidate.exists():
        return cwd_candidate

    repo_candidate = get_project_root() / TARGET_ZIP_RELATIVE
    if repo_candidate.exists():
        return repo_candidate

    return cwd_candidate


def is_ignored_zip_entry(entry_name: str) -> bool:
    """Ignore macOS metadata entries."""
    parts = PurePosixPath(entry_name).parts
    if any(part == "__MACOSX" for part in parts):
        return True
    return PurePosixPath(entry_name).name.startswith("._")


def extract_sentence_number(filename: str) -> int | None:
    """Extract the leading integer sentence number from a video filename."""
    match = LEADING_SENTENCE_NUM_RE.match(filename)
    return int(match.group(1)) if match else None


def inspect_with_opencv(temp_video_path: str) -> dict[str, object]:
    """
    Inspect video properties and decode the first frame using OpenCV.

    Ensures `cap.release()` is always called so Windows never retains a file
    handle before temporary file cleanup.
    """
    import cv2

    cap = cv2.VideoCapture(temp_video_path)
    try:
        can_open = bool(cap.isOpened())
        if not can_open:
            return {
                "can_open": False,
                "can_decode": False,
                "width": None,
                "height": None,
                "fps": None,
                "frame_count": None,
                "duration_sec": None,
                "error": "OpenCV VideoCapture failed to open video file.",
            }

        raw_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        raw_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        raw_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

        width = int(round(raw_width)) if raw_width and raw_width > 0 else None
        height = int(round(raw_height)) if raw_height and raw_height > 0 else None
        fps = float(raw_fps) if raw_fps and raw_fps > 0 else None
        frame_count = (
            int(round(raw_frames))
            if raw_frames is not None and raw_frames >= 0
            else None
        )

        duration_sec = (
            (frame_count / fps)
            if (frame_count is not None and fps is not None and fps > 0)
            else None
        )

        # Read one frame to verify actual video stream decoding works.
        decoded_ok, frame = cap.read()
        can_decode = bool(
            decoded_ok and frame is not None and getattr(frame, "size", 0) > 0
        )

        error = None
        if not can_decode:
            error = "Video opened, but decoding the first frame failed."
        elif width is None or height is None:
            error = "Video decoded, but width/height metadata is missing or zero."

        return {
            "can_open": can_open,
            "can_decode": can_decode,
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "duration_sec": duration_sec,
            "error": error,
        }
    finally:
        cap.release()


def parse_ffprobe_rate(rate_str: str | None) -> float | None:
    """Parse an FFprobe fraction string like '25/1' or '30000/1001' into float FPS."""
    if not rate_str or rate_str == "0/0":
        return None
    if "/" in rate_str:
        num_str, den_str = rate_str.split("/", 1)
        try:
            num = float(num_str)
            den = float(den_str)
            return num / den if den > 0 else None
        except ValueError:
            return None
    try:
        val = float(rate_str)
        return val if val > 0 else None
    except ValueError:
        return None


def inspect_with_ffprobe(ffprobe_path: str, temp_video_path: str) -> dict[str, object]:
    """Fallback video inspection using FFprobe (only used if OpenCV is unavailable)."""
    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        temp_video_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        err_detail = (
            proc.stderr.strip() or f"ffprobe exited with code {proc.returncode}"
        )
        return {
            "can_open": False,
            "can_decode": False,
            "width": None,
            "height": None,
            "fps": None,
            "frame_count": None,
            "duration_sec": None,
            "error": err_detail,
        }

    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams") or []
    if not streams:
        return {
            "can_open": False,
            "can_decode": False,
            "width": None,
            "height": None,
            "fps": None,
            "frame_count": None,
            "duration_sec": None,
            "error": "No video stream found by FFprobe.",
        }

    stream = streams[0]
    fmt = payload.get("format") or {}

    width = int(stream["width"]) if stream.get("width") else None
    height = int(stream["height"]) if stream.get("height") else None
    fps = parse_ffprobe_rate(stream.get("avg_frame_rate")) or parse_ffprobe_rate(
        stream.get("r_frame_rate")
    )

    nb_frames_raw = stream.get("nb_frames")
    frame_count = int(nb_frames_raw) if str(nb_frames_raw).isdigit() else None

    dur_raw = stream.get("duration") or fmt.get("duration")
    try:
        duration_sec = float(dur_raw) if dur_raw is not None else None
    except ValueError:
        duration_sec = None

    if duration_sec is None and frame_count is not None and fps:
        duration_sec = frame_count / fps
    if frame_count is None and duration_sec is not None and fps:
        frame_count = int(round(duration_sec * fps))

    has_dims = width is not None and height is not None and width > 0 and height > 0
    return {
        "can_open": True,
        "can_decode": has_dims,
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
        "duration_sec": duration_sec,
        "error": None if has_dims else "FFprobe returned missing/zero dimensions.",
    }


def audit_single_zip_video(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    inspector_mode: str,
    ffprobe_path: str | None,
) -> VideoAuditResult:
    """
    Stream one video from the ZIP into a temporary file, compute its SHA-256
    hash directly from the ZIP stream, inspect it, and always delete the temp file.
    """
    basename = PurePosixPath(info.filename).name
    suffix = PurePosixPath(basename).suffix or ".mov"
    sentence_num = extract_sentence_number(basename)

    sha256_hasher = hashlib.sha256()
    temp_path: str | None = None

    try:
        fd, temp_path = tempfile.mkstemp(prefix="islvt_video_", suffix=suffix)
        with os.fdopen(fd, "wb") as temp_file, zf.open(info, "r") as zip_stream:
            while True:
                chunk = zip_stream.read(STREAM_CHUNK_SIZE)
                if not chunk:
                    break
                sha256_hasher.update(chunk)
                temp_file.write(chunk)

        sha256_hex = sha256_hasher.hexdigest()

        if inspector_mode == "opencv":
            metrics = inspect_with_opencv(temp_path)
        elif inspector_mode == "ffprobe" and ffprobe_path is not None:
            metrics = inspect_with_ffprobe(ffprobe_path, temp_path)
        else:
            raise RuntimeError("No video inspection backend available.")

        return VideoAuditResult(
            zip_path=info.filename,
            filename=basename,
            sentence_number=sentence_num,
            size_bytes=info.file_size,
            sha256=sha256_hex,
            inspector_used=inspector_mode,
            can_open=bool(metrics["can_open"]),
            can_decode=bool(metrics["can_decode"]),
            width=metrics["width"],  # type: ignore[arg-type]
            height=metrics["height"],  # type: ignore[arg-type]
            fps=metrics["fps"],  # type: ignore[arg-type]
            frame_count=metrics["frame_count"],  # type: ignore[arg-type]
            duration_sec=metrics["duration_sec"],  # type: ignore[arg-type]
            error=metrics["error"],  # type: ignore[arg-type]
        )
    except Exception as exc:
        return VideoAuditResult(
            zip_path=info.filename,
            filename=basename,
            sentence_number=sentence_num,
            size_bytes=info.file_size,
            sha256=None,
            inspector_used=inspector_mode,
            can_open=False,
            can_decode=False,
            width=None,
            height=None,
            fps=None,
            frame_count=None,
            duration_sec=None,
            error=f"Audit failed: {exc}",
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError as cleanup_err:
                print(
                    f"[WARNING] Could not delete temporary file '{temp_path}': {cleanup_err}",
                    file=sys.stderr,
                )


def print_section(title: str) -> None:
    """Print a clean section divider and title."""
    print()
    print("=" * 84)
    print(title)
    print("=" * 84)


def format_duration(seconds: float | None) -> str:
    """Format duration in seconds cleanly."""
    return f"{seconds:.2f}s" if seconds is not None else "N/A"


def format_fps(fps: float | None) -> str:
    """Format FPS cleanly."""
    return f"{fps:.2f}" if fps is not None else "N/A"


def format_size_mb(size_bytes: int) -> str:
    """Format byte size in MB."""
    return f"{size_bytes / (1024**2):.2f} MB"


def print_report(
    zip_path: Path,
    results: list[VideoAuditResult],
    opencv_available: bool,
    ffprobe_path: str | None,
    inspector_mode: str,
) -> None:
    """Print a structured summary and detailed per-sentence video quality report."""
    total = len(results)
    healthy = [r for r in results if r.is_healthy]
    failed = [r for r in results if not r.is_healthy]

    resolutions = Counter(r.resolution_str for r in results)
    fps_counts = Counter(format_fps(r.fps) for r in results)
    durations = [r.duration_sec for r in results if r.duration_sec is not None]
    frame_counts = [r.frame_count for r in results if r.frame_count is not None]

    # Group by SHA-256 hash globally to find exact duplicate files.
    by_hash: dict[str, list[VideoAuditResult]] = defaultdict(list)
    for res in results:
        if res.sha256:
            by_hash[res.sha256].append(res)
    duplicate_hash_groups = {h: items for h, items in by_hash.items() if len(items) > 1}

    # Group by sentence number.
    by_sentence: dict[int, list[VideoAuditResult]] = defaultdict(list)
    unparsed: list[VideoAuditResult] = []
    for res in results:
        if res.sentence_number is None:
            unparsed.append(res)
        else:
            by_sentence[res.sentence_number].append(res)

    identical_pairs = 0
    different_pairs = 0
    single_video_sentences = 0
    multi_other_sentences = 0

    for num, group in sorted(by_sentence.items()):
        if len(group) == 1:
            single_video_sentences += 1
        elif len(group) == 2:
            h1, h2 = group[0].sha256, group[1].sha256
            if h1 and h2 and h1 == h2:
                identical_pairs += 1
            else:
                different_pairs += 1
        else:
            multi_other_sentences += 1

    # 1. Summary
    print_section("1. VIDEO QUALITY AUDIT SUMMARY")
    print(f"ZIP archive              : {zip_path}")
    print(f"OpenCV (cv2) available   : {'Yes' if opencv_available else 'No'}")
    if ffprobe_path:
        print(f"FFprobe available        : Yes ({ffprobe_path})")
    else:
        print(
            "FFprobe available        : No (not installed / not found on PATH; nothing installed automatically)"
        )
    print(f"Active inspection backend: {inspector_mode}")
    print(f"Total videos audited     : {total}")
    print(f"Opened & decoded OK      : {len(healthy)}")
    print(f"Failed / undecodable     : {len(failed)}")
    print(
        f"Unique sentences         : {len(by_sentence)} (unparsed filenames: {len(unparsed)})"
    )
    print(
        f"Exact duplicate groups   : {len(duplicate_hash_groups)} unique SHA-256 hash(es) shared by >1 file"
    )

    if durations:
        avg_dur = sum(durations) / len(durations)
        print(
            f"Duration range (sec)     : min={min(durations):.2f}s | "
            f"max={max(durations):.2f}s | avg={avg_dur:.2f}s"
        )
    if frame_counts:
        avg_frames = sum(frame_counts) / len(frame_counts)
        print(
            f"Frame count range        : min={min(frame_counts)} | "
            f"max={max(frame_counts)} | avg={avg_frames:.1f}"
        )

    print(
        "Resolutions observed     : "
        + ", ".join(f"{k} ({v})" for k, v in resolutions.most_common())
    )
    print(
        "FPS values observed      : "
        + ", ".join(f"{k} ({v})" for k, v in fps_counts.most_common())
    )

    print("\nSentence pair hash comparison summary:")
    print(f"  - Sentences with 2 videos & IDENTICAL hashes : {identical_pairs}")
    print(f"  - Sentences with 2 videos & DIFFERENT hashes : {different_pairs}")
    print(f"  - Sentences with 1 video (no pair)           : {single_video_sentences}")
    if multi_other_sentences:
        print(
            f"  - Sentences with 3+ videos                   : {multi_other_sentences}"
        )

    # 2. Exact duplicates across the ZIP
    print_section(
        f"2. EXACT DUPLICATE FILES BY SHA-256 ({len(duplicate_hash_groups)} GROUP(S))"
    )
    if not duplicate_hash_groups:
        print("No exact duplicate video files found (all SHA-256 hashes are unique).")
    else:
        for idx, (digest, items) in enumerate(
            sorted(duplicate_hash_groups.items()), start=1
        ):
            print(f"  {idx:>2}. SHA-256: {digest} ({len(items)} identical files)")
            for item in items:
                print(
                    f"      - [Sentence {item.sentence_number}] {item.filename} "
                    f"({format_size_mb(item.size_bytes)})"
                )

    # 3. Detailed results grouped by sentence number
    print_section("3. DETAILED VIDEO AUDIT BY SENTENCE NUMBER")
    for num in sorted(by_sentence.keys()):
        group = sorted(by_sentence[num], key=lambda x: x.filename.lower())
        if len(group) == 2:
            h1, h2 = group[0].sha256, group[1].sha256
            if h1 and h2 and h1 == h2:
                pair_note = "Pair hash comparison: IDENTICAL SHA-256"
            elif h1 and h2:
                pair_note = "Pair hash comparison: DIFFERENT SHA-256"
            else:
                pair_note = "Pair hash comparison: UNAVAILABLE (hash error)"
        elif len(group) == 1:
            pair_note = "Single video only (no pair to compare)"
        else:
            unique_hashes = {g.sha256 for g in group if g.sha256}
            pair_note = (
                f"{len(group)} videos ({len(unique_hashes)} unique SHA-256 hash(es))"
            )

        print(f"\nSentence {num:>3} ({len(group)} video(s)) -> {pair_note}")
        for item in group:
            status = "OK" if item.is_healthy else "FAILED"
            short_hash = item.sha256[:12] if item.sha256 else "N/A"
            frames_str = (
                str(item.frame_count) if item.frame_count is not None else "N/A"
            )
            print(
                f"  - [{status}] {item.filename}\n"
                f"      size={format_size_mb(item.size_bytes)} | res={item.resolution_str} | "
                f"fps={format_fps(item.fps)} | frames={frames_str} | "
                f"dur={format_duration(item.duration_sec)} | sha256={short_hash}..."
            )
            if item.error:
                print(f"      error={item.error}")

    if unparsed:
        print("\nVideos without a leading sentence number:")
        for item in unparsed:
            status = "OK" if item.is_healthy else "FAILED"
            short_hash = item.sha256[:12] if item.sha256 else "N/A"
            print(
                f"  - [{status}] {item.filename} | res={item.resolution_str} | "
                f"fps={format_fps(item.fps)} | dur={format_duration(item.duration_sec)} | "
                f"sha256={short_hash}..."
            )

    # 4. Failed / undecodable videos
    print_section(f"4. VIDEOS THAT COULD NOT BE INSPECTED OR DECODED ({len(failed)})")
    if not failed:
        print("None. All videos opened and decoded successfully.")
    else:
        for idx, item in enumerate(failed, start=1):
            print(f"  {idx:>2}. {item.zip_path}")
            print(f"      Reason: {item.error or 'Unknown error'}")

    print()
    print("=" * 84)
    print(
        "Video quality audit complete. ZIP archive and dataset files were NOT modified."
    )
    print("=" * 84)


def main() -> int:
    """Run the read-only video quality audit and return an exit status code."""
    maybe_reexec_with_venv()

    print("SIGNa Bridge - ISLVT Video Quality Audit (Read-Only)")
    print("-" * 84)

    # Check available inspection tools without installing anything automatically.
    try:
        import cv2  # noqa: F401

        opencv_available = True
    except ImportError:
        opencv_available = False

    ffprobe_path = shutil.which("ffprobe")
    if ffprobe_path is None:
        print(
            "[INFO] FFprobe is not available on this system (not found on PATH). "
            "No packages or tools will be installed automatically."
        )

    if opencv_available:
        inspector_mode = "opencv"
    elif ffprobe_path is not None:
        inspector_mode = "ffprobe"
    else:
        print(
            "[ERROR] Neither OpenCV ('cv2') nor 'ffprobe' is available.\n"
            "Please activate the project virtual environment (.venv) with OpenCV installed,\n"
            "or install FFmpeg/FFprobe manually, then re-run:\n"
            "    python src/audit_video_quality.py"
        )
        return 1

    zip_path = resolve_zip_path()
    if not zip_path.is_file():
        print(f"[ERROR] Target ISLVT ZIP file not found: '{zip_path}'")
        print(f"Expected relative path from project root: '{TARGET_ZIP_RELATIVE}'")
        return 1

    print(f"Target ZIP : {zip_path}")
    print(f"Backend    : {inspector_mode}")

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            video_infos = [
                info
                for info in zf.infolist()
                if not info.is_dir()
                and not is_ignored_zip_entry(info.filename)
                and PurePosixPath(info.filename).suffix.lower() in VIDEO_EXTENSIONS
            ]
            video_infos.sort(
                key=lambda info: (
                    extract_sentence_number(PurePosixPath(info.filename).name) is None,
                    extract_sentence_number(PurePosixPath(info.filename).name) or 0,
                    PurePosixPath(info.filename).name.lower(),
                )
            )

            total_videos = len(video_infos)
            if total_videos == 0:
                print("[INFO] No video files found inside the ZIP archive.")
                return 0

            print(
                f"Found {total_videos} video file(s). Inspecting one at a time via temporary files..."
            )
            results: list[VideoAuditResult] = []

            for idx, info in enumerate(video_infos, start=1):
                if idx == 1 or idx % 25 == 0 or idx == total_videos:
                    print(
                        f"  Progress: {idx}/{total_videos} ({PurePosixPath(info.filename).name})"
                    )
                results.append(
                    audit_single_zip_video(
                        zf=zf,
                        info=info,
                        inspector_mode=inspector_mode,
                        ffprobe_path=ffprobe_path,
                    )
                )
    except zipfile.BadZipFile as exc:
        print(f"[ERROR] Invalid or corrupted ZIP file '{zip_path}': {exc}")
        return 1
    except OSError as exc:
        print(f"[ERROR] Failed to read '{zip_path}': {exc}")
        return 1

    print_report(
        zip_path=zip_path,
        results=results,
        opencv_available=opencv_available,
        ffprobe_path=ffprobe_path,
        inspector_mode=inspector_mode,
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[INFO] Video quality audit cancelled by user.")
        sys.exit(130)
    except Exception as exc:
        print(f"\n[ERROR] Unexpected error during video quality audit: {exc}")
        sys.exit(1)
