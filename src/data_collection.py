import cv2
import mediapipe as mp
import json
import re
import time

from pathlib import Path
from datetime import datetime


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
DATA_PATH = PROJECT_ROOT / "data" / "raw"

RECORDING_SECONDS = 3


def clean_label(label):
    label = label.strip().lower()
    label = re.sub(r"[^a-z0-9_-]+", "_", label)
    return label.strip("_")


def main():
    print("===== SIGNa Bridge Data Collection =====")

    if not MODEL_PATH.exists():
        print("ERROR: Hand detection model not found.")
        return

    label = clean_label(input("Enter an ISL sign/word label: "))

    if not label:
        print("ERROR: Please enter a valid label.")
        return

    DATA_PATH.mkdir(parents=True, exist_ok=True)

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not access webcam.")
        return

    print("\nLabel:", label)
    print("Press S to record a 3-second sample.")
    print("Press Q to quit.")

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            timestamp_ms = 0
            recording = False
            recording_start = 0
            frames = []

            while True:
                success, frame = camera.read()

                if not success:
                    print("ERROR: Could not read camera frame.")
                    break

                frame = cv2.flip(frame, 1)

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms += 33

                result = detector.detect_for_video(mp_image, timestamp_ms)

                hands = []

                if result.hand_landmarks:
                    for index, landmarks in enumerate(result.hand_landmarks):
                        handedness = "Unknown"

                        if result.handedness:
                            categories = result.handedness[index]
                            if categories:
                                handedness = categories[0].category_name

                        hand_data = {
                            "handedness": handedness,
                            "landmarks": [
                                {"x": point.x, "y": point.y, "z": point.z}
                                for point in landmarks
                            ],
                        }

                        hands.append(hand_data)

                if recording:
                    frames.append({"timestamp_ms": timestamp_ms, "hands": hands})

                    elapsed = time.monotonic() - recording_start

                    if elapsed >= RECORDING_SECONDS:
                        recording = False

                        filename = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json"

                        label_folder = DATA_PATH / label
                        label_folder.mkdir(parents=True, exist_ok=True)

                        output_file = label_folder / filename

                        recording_data = {
                            "label": label,
                            "duration_seconds": RECORDING_SECONDS,
                            "frames": frames,
                        }

                        with open(output_file, "w", encoding="utf-8") as file:
                            json.dump(recording_data, file, indent=2)

                        print(f"Saved sample: {output_file}")
                        frames = []

                status = "RECORDING..." if recording else "Ready - Press S to record"

                cv2.putText(
                    frame,
                    status,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255) if recording else (0, 255, 0),
                    2,
                )

                cv2.putText(
                    frame,
                    f"Hands detected: {len(hands)}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                cv2.imshow("SIGNa Bridge - Data Collection", frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                if key == ord("s") and not recording:
                    frames = []
                    recording = True
                    recording_start = time.monotonic()
                    print("Recording started...")

    except Exception as error:
        print("Data collection error:", error)

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Data collection stopped.")


if __name__ == "__main__":
    main()
