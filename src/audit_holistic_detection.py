import csv
import cv2
import mediapipe as mp

from pathlib import Path
from collections import defaultdict


# ============================================================
# SIGNa Bridge - Holistic Detection Audit
# Read-only diagnostic. No dataset files are modified.
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed" / "islvt"
VIDEO_DIR = (DATA_DIR / "videos").resolve()
MANIFEST = DATA_DIR / "manifest.csv"
MODEL = ROOT / "models" / "holistic_landmarker.task"

VIDEO_COUNT = 12
SAMPLES_PER_VIDEO = 6

# Global timestamp: must increase across all videos.
GLOBAL_TIMESTAMP = 0
TIMESTAMP_STEP_MS = 40


def select_videos():
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise RuntimeError("Manifest contains no video records.")

    if "video_relative_path" not in rows[0]:
        raise RuntimeError("Missing video_relative_path column.")

    count = min(VIDEO_COUNT, len(rows))

    if count == 1:
        indices = [0]
    else:
        indices = [round(i * (len(rows) - 1) / (count - 1)) for i in range(count)]

    return [rows[i] for i in indices]


def get_video_path(row):
    relative_path = row["video_relative_path"].strip()

    if not relative_path:
        raise ValueError("Empty video_relative_path in manifest.")

    path = (DATA_DIR / relative_path).resolve()

    if not path.is_relative_to(VIDEO_DIR):
        raise ValueError(f"Unsafe video path: {path}")

    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")

    return path


def sample_frames(video_path):
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError("Could not open video.")

    try:
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            raise RuntimeError("Video has no readable frames.")

        if total_frames == 1:
            indices = [0]
        else:
            indices = sorted(
                set(
                    round(i * (total_frames - 1) / (SAMPLES_PER_VIDEO - 1))
                    for i in range(SAMPLES_PER_VIDEO)
                )
            )

        frames = []

        for frame_index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

            success, frame = capture.read()

            if not success or frame is None:
                continue

            frames.append((frame_index, frame))

        return frames, total_frames

    finally:
        capture.release()


def main():
    global GLOBAL_TIMESTAMP

    print("\nSIGNa Bridge - Holistic Detection Audit")
    print("=" * 65)

    if not MODEL.is_file():
        raise FileNotFoundError(f"Holistic model not found: {MODEL}")

    rows = select_videos()

    print(f"Videos selected: {len(rows)}")
    print(f"Target frames per video: {SAMPLES_PER_VIDEO}")
    print("Read-only mode: enabled\n")

    totals = defaultdict(int)
    completed_videos = 0

    options = mp.tasks.vision.HolisticLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL.resolve())),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    )

    with mp.tasks.vision.HolisticLandmarker.create_from_options(options) as detector:
        for number, row in enumerate(rows, start=1):
            sample_id = row.get("sample_id", "unknown")

            sentence = row.get("sentence_number", "unknown")

            print(f"\n[{number}/{len(rows)}] {sample_id} | Sentence {sentence}")

            counts = defaultdict(int)
            attempted = 0

            try:
                video_path = get_video_path(row)

                frames, total_frames = sample_frames(video_path)

                if not frames:
                    raise RuntimeError("No frames could be decoded.")

                for frame_index, frame in frames:
                    GLOBAL_TIMESTAMP += TIMESTAMP_STEP_MS

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                    result = detector.detect_for_video(mp_image, GLOBAL_TIMESTAMP)

                    attempted += 1

                    groups = {
                        "left_hand": result.left_hand_landmarks,
                        "right_hand": result.right_hand_landmarks,
                        "face": result.face_landmarks,
                        "pose": result.pose_landmarks,
                    }

                    for name, landmarks in groups.items():
                        if landmarks:
                            counts[name] += 1

                print(
                    f"  Frames decoded: {attempted}/"
                    f"{len(frames)} "
                    f"(video total: {total_frames})"
                )

                for name in ("left_hand", "right_hand", "face", "pose"):
                    detected = counts[name]

                    rate = detected / attempted * 100 if attempted else 0

                    print(f"  {name:12}: {detected}/{attempted} ({rate:.1f}%)")

                    totals[name] += detected

                totals["frames"] += attempted
                completed_videos += 1

            except Exception as error:
                print(f"  ERROR: {error}")

                totals["failed_videos"] += 1

    print("\n" + "=" * 65)
    print("OVERALL SUMMARY")
    print("=" * 65)

    total_frames = totals["frames"]

    print(f"Videos completed: {completed_videos}")
    print(f"Videos failed: {totals['failed_videos']}")
    print(f"Frames processed: {total_frames}")

    for name in ("left_hand", "right_hand", "face", "pose"):
        detected = totals[name]

        rate = detected / total_frames * 100 if total_frames else 0

        print(f"{name:12}: {detected}/{total_frames} ({rate:.1f}%)")

    print("\nAudit finished.")
    print("No features were saved.")
    print("No dataset files were modified.")


if __name__ == "__main__":
    main()
