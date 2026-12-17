"""
Temporary diagnostic script to test MediaPipe 1.4.0 HolisticLandmarker on one
video from `data/processed/islvt/videos/`.

Requirements satisfied:
- Uses MediaPipe 1.4.0 Tasks API (`mp.tasks.vision.HolisticLandmarker`)
- Loads `models/holistic_landmarker.task`
- Selects the sample video from the first valid entry in
  `data/processed/islvt/manifest.csv` with strict path validation inside
  `data/processed/islvt/videos/`
- Reads the video using OpenCV, determines actual stream length safely (without
  relying on inaccurate/missing frame-count metadata or reading past EOF), and
  processes evenly spaced frames using `RunningMode.VIDEO` and `detect_for_video()`
- Reports left-hand, right-hand, face, and pose detection status and landmark
  counts per sampled frame, plus actual decoded/processed frame counts in summary
- Does not save any extracted features, modify the dataset, edit existing files,
  or install packages
- Cleans up OpenCV and MediaPipe resources properly

Run from the project root:
    python src/test_holistic.py
"""

from __future__ import annotations

import csv
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import subprocess
import sys


MODEL_RELATIVE_PATH = Path("models") / "holistic_landmarker.task"
PROCESSED_RELATIVE_DIR = Path("data") / "processed" / "islvt"
MANIFEST_RELATIVE_PATH = PROCESSED_RELATIVE_DIR / "manifest.csv"
VIDEOS_RELATIVE_DIR = PROCESSED_RELATIVE_DIR / "videos"
VIDEO_EXTENSIONS = frozenset({".mov", ".mp4", ".avi", ".mkv", ".webm", ".m4v"})
NUM_SAMPLE_FRAMES = 8


def get_project_root() -> Path:
    """Return the project root, preferring cwd when run from the repo root."""
    cwd = Path.cwd()
    if (cwd / "models").exists() and (cwd / "src").exists():
        return cwd
    return Path(__file__).resolve().parent.parent


def maybe_reexec_with_venv() -> None:
    """
    If `cv2` or `mediapipe` is missing in the active interpreter and `.venv`
    exists, re-execute this script with `.venv` without installing any packages.
    """
    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401

        return
    except ImportError:
        pass

    if os.environ.get("SIGNA_HOLISTIC_TEST_REEXEC") == "1":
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
            env["SIGNA_HOLISTIC_TEST_REEXEC"] = "1"
            completed = subprocess.run(
                [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]],
                env=env,
            )
            sys.exit(completed.returncode)


def validate_safe_video_path(
    raw_relative_path: str,
    processed_dir: Path,
    resolved_videos_dir: Path,
) -> tuple[Path | None, str | None]:
    """
    Validate that `raw_relative_path` resolves strictly inside `videos/`.

    Rejects empty paths, absolute/drive/UNC paths, `..` traversal, and symlinks
    or paths resolving outside `resolved_videos_dir`.
    """
    raw_rel = raw_relative_path.strip()
    if not raw_rel:
        return None, "empty video_relative_path"

    win_path = PureWindowsPath(raw_rel)
    posix_path = PurePosixPath(raw_rel)
    if (
        Path(raw_rel).is_absolute()
        or win_path.is_absolute()
        or posix_path.is_absolute()
        or bool(win_path.drive)
        or raw_rel.startswith(("/", "\\"))
    ):
        return None, f"unsafe absolute/drive path '{raw_rel}'"

    normalized_rel = raw_rel.replace("\\", "/")
    raw_parts = [part for part in normalized_rel.split("/") if part != ""]
    if ".." in raw_parts:
        return None, f"unsafe path traversal ('..') in '{raw_rel}'"

    candidate = processed_dir / PurePosixPath(*raw_parts)
    try:
        resolved_candidate = candidate.resolve()
    except OSError as exc:
        return None, f"could not resolve '{raw_rel}' ({exc})"

    if (
        not resolved_candidate.is_relative_to(resolved_videos_dir)
        or resolved_candidate == resolved_videos_dir
    ):
        return (
            None,
            f"path '{raw_rel}' resolves outside videos/ ('{resolved_candidate}')",
        )

    return resolved_candidate, None


def pick_first_valid_manifest_video(
    manifest_path: Path,
    processed_dir: Path,
    videos_dir: Path,
) -> tuple[Path, dict[str, str]]:
    """
    Select the first valid video entry from `manifest.csv` whose
    `video_relative_path` resolves safely inside `videos/` and exists on disk.
    """
    resolved_videos_dir = videos_dir.resolve()

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "video_relative_path" not in reader.fieldnames:
            raise ValueError(
                "manifest.csv is missing the required 'video_relative_path' column."
            )

        for csv_line, row in enumerate(reader, start=2):
            raw_rel = (row.get("video_relative_path") or "").strip()
            safe_path, err = validate_safe_video_path(
                raw_relative_path=raw_rel,
                processed_dir=processed_dir,
                resolved_videos_dir=resolved_videos_dir,
            )
            if err is not None or safe_path is None:
                print(f"[WARNING] Skipping CSV line {csv_line}: {err}")
                continue
            if not safe_path.is_file():
                print(
                    f"[WARNING] Skipping CSV line {csv_line}: file not found '{safe_path}'."
                )
                continue
            if safe_path.suffix.lower() not in VIDEO_EXTENSIONS:
                print(
                    f"[WARNING] Skipping CSV line {csv_line}: unsupported extension '{safe_path.name}'."
                )
                continue

            return safe_path, {k: (v or "") for k, v in row.items() if k is not None}

    raise FileNotFoundError(
        f"No valid video entry found in '{manifest_path}' inside '{videos_dir}'."
    )


def count_actual_video_frames(video_path: Path) -> int:
    """
    Determine the actual number of frames in `video_path` by grabbing packets
    until normal end-of-stream, avoiding reliance on inaccurate or missing
    container frame-count metadata.
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video '{video_path}'.")

    try:
        frame_total = 0
        while cap.grab():
            frame_total += 1
        return frame_total
    finally:
        cap.release()


def compute_even_frame_indices(total_frames: int, num_samples: int) -> list[int]:
    """Compute sorted unique evenly spaced 0-based frame indices across a video."""
    if total_frames <= 0:
        return []
    if total_frames <= num_samples:
        return list(range(total_frames))
    if num_samples <= 1:
        return [0]

    step = (total_frames - 1) / (num_samples - 1)
    indices = sorted({int(round(i * step)) for i in range(num_samples)})
    return indices


def main() -> int:
    """Run the read-only MediaPipe HolisticLandmarker diagnostic on one video."""
    maybe_reexec_with_venv()

    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        print(
            f"[ERROR] Missing required dependency ({exc}).\n"
            "Do not install packages automatically; run with the project's .venv:\n"
            "    .venv\\Scripts\\python.exe src/test_holistic.py"
        )
        return 1

    print("SIGNa Bridge - MediaPipe HolisticLandmarker Diagnostic (Read-Only)")
    print("-" * 78)
    print(f"MediaPipe version : {getattr(mp, '__version__', 'unknown')}")

    project_root = get_project_root()
    model_path = project_root / MODEL_RELATIVE_PATH
    processed_dir = project_root / PROCESSED_RELATIVE_DIR
    manifest_path = project_root / MANIFEST_RELATIVE_PATH
    videos_dir = project_root / VIDEOS_RELATIVE_DIR

    if not model_path.is_file():
        print(f"[ERROR] Holistic model file not found: '{model_path}'")
        return 1

    if not manifest_path.is_file():
        print(f"[ERROR] Manifest file not found: '{manifest_path}'")
        return 1

    if not videos_dir.is_dir():
        print(f"[ERROR] Processed videos folder not found: '{videos_dir}'")
        return 1

    try:
        video_path, manifest_row = pick_first_valid_manifest_video(
            manifest_path=manifest_path,
            processed_dir=processed_dir,
            videos_dir=videos_dir,
        )
    except (
        OSError,
        UnicodeDecodeError,
        csv.Error,
        ValueError,
        FileNotFoundError,
    ) as exc:
        print(f"[ERROR] Failed to select sample video from manifest: {exc}")
        return 1

    print(f"Model path        : {model_path}")
    print(f"Manifest path     : {manifest_path}")
    print(
        f"Sample video      : {video_path.name} "
        f"(sample_id={manifest_row.get('sample_id', 'N/A')}, "
        f"sentence={manifest_row.get('sentence_number', 'N/A')})"
    )

    try:
        actual_total_frames = count_actual_video_frames(video_path)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        return 1

    if actual_total_frames == 0:
        print(f"[ERROR] Video '{video_path.name}' contains 0 readable frames.")
        return 1

    options = mp.tasks.vision.HolisticLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] OpenCV could not open video '{video_path}'.")
        return 1

    try:
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = float(raw_fps) if raw_fps and raw_fps > 0 else 25.0
        reported_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))

        print(
            f"Video metadata    : {width}x{height} | fps={fps:.2f} | "
            f"reported_frames={reported_frames} | actual_frames={actual_total_frames}"
        )
        if reported_frames <= 0 or reported_frames != actual_total_frames:
            print(
                f"[NOTE] Container reported {reported_frames} frame(s); "
                f"using verified stream length ({actual_total_frames} frame(s))."
            )

        sample_indices = compute_even_frame_indices(
            actual_total_frames, NUM_SAMPLE_FRAMES
        )
        target_index_set = set(sample_indices)
        max_target_index = max(sample_indices) if sample_indices else -1

        decoded_frames = 0
        processed_frames = 0
        failed_decode_frames = 0
        last_timestamp_ms = -1
        detection_counts = {
            "left_hand": 0,
            "right_hand": 0,
            "face": 0,
            "pose": 0,
        }
        observed_landmark_sizes: dict[str, set[int]] = {
            "left_hand": set(),
            "right_hand": set(),
            "face": set(),
            "pose": set(),
        }

        print(
            f"\nSampling {len(sample_indices)} evenly spaced frame(s): {sample_indices}"
        )
        print("-" * 78)

        with mp.tasks.vision.HolisticLandmarker.create_from_options(
            options
        ) as detector:
            frame_idx = 0
            while frame_idx <= max_target_index:
                grabbed = cap.grab()
                if not grabbed:
                    # Stop safely at actual end-of-stream; never read past EOF.
                    break

                if frame_idx not in target_index_set:
                    frame_idx += 1
                    continue

                retrieved, bgr_frame = cap.retrieve()
                if (
                    not retrieved
                    or bgr_frame is None
                    or getattr(bgr_frame, "size", 0) == 0
                ):
                    failed_decode_frames += 1
                    print(f"Frame {frame_idx:>4}: [WARNING] Failed to decode frame.")
                    frame_idx += 1
                    continue

                decoded_frames += 1
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                # RunningMode.VIDEO requires strictly increasing integer timestamps (ms).
                timestamp_ms = int(round(frame_idx * 1000.0 / fps))
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms

                result = detector.detect_for_video(mp_image, timestamp_ms)
                processed_frames += 1

                left_count = (
                    len(result.left_hand_landmarks) if result.left_hand_landmarks else 0
                )
                right_count = (
                    len(result.right_hand_landmarks)
                    if result.right_hand_landmarks
                    else 0
                )
                face_count = len(result.face_landmarks) if result.face_landmarks else 0
                pose_count = len(result.pose_landmarks) if result.pose_landmarks else 0

                if left_count > 0:
                    detection_counts["left_hand"] += 1
                    observed_landmark_sizes["left_hand"].add(left_count)
                if right_count > 0:
                    detection_counts["right_hand"] += 1
                    observed_landmark_sizes["right_hand"].add(right_count)
                if face_count > 0:
                    detection_counts["face"] += 1
                    observed_landmark_sizes["face"].add(face_count)
                if pose_count > 0:
                    detection_counts["pose"] += 1
                    observed_landmark_sizes["pose"].add(pose_count)

                print(
                    f"Frame {frame_idx:>4} (t={timestamp_ms:>5} ms) | "
                    f"left_hand={'YES' if left_count else 'NO '} ({left_count:>2}) | "
                    f"right_hand={'YES' if right_count else 'NO '} ({right_count:>2}) | "
                    f"face={'YES' if face_count else 'NO '} ({face_count:>3}) | "
                    f"pose={'YES' if pose_count else 'NO '} ({pose_count:>2})"
                )

                frame_idx += 1

        print("\n" + "=" * 78)
        print("HOLISTIC LANDMARKER DIAGNOSTIC SUMMARY")
        print("=" * 78)
        print(f"Video tested            : {video_path.name}")
        print(f"Actual frames in stream : {actual_total_frames}")
        print(f"Target sampled frames   : {len(sample_indices)}")
        print(
            f"Decoded frames          : {decoded_frames} (decode failures: {failed_decode_frames})"
        )
        print(f"Processed frames        : {processed_frames}")
        for key, label in (
            ("left_hand", "Left hand"),
            ("right_hand", "Right hand"),
            ("face", "Face"),
            ("pose", "Pose"),
        ):
            sizes = sorted(observed_landmark_sizes[key])
            sizes_str = ", ".join(str(s) for s in sizes) if sizes else "0"
            print(
                f"{label:<24}: detected in {detection_counts[key]}/{processed_frames} frame(s) "
                f"(landmark count(s): {sizes_str})"
            )
        print("=" * 78)
        print(
            "Diagnostic complete. No features were saved and no dataset files were modified."
        )
        return 0 if processed_frames > 0 else 1
    finally:
        cap.release()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[INFO] Diagnostic cancelled by user.")
        sys.exit(130)
    except Exception as exc:
        print(f"\n[ERROR] Holistic diagnostic failed: {exc}")
        sys.exit(1)
