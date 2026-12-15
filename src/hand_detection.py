import cv2
import mediapipe as mp
from pathlib import Path


# Locate the MediaPipe hand detection model
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"


# Hand landmark connections
HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
]


def draw_hand_landmarks(frame, hand_landmarks):

    height, width, _ = frame.shape

    points = []

    for landmark in hand_landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        points.append((x, y))

    # Draw connecting lines
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)

    # Draw landmark dots
    for x, y in points:
        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)


def main():

    print("Starting SIGNa Bridge hand detection...")

    # Check whether the model exists
    if not MODEL_PATH.exists():
        print("ERROR: Hand detection model not found!")
        print("Expected location:", MODEL_PATH)
        return

    # Configure MediaPipe
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not access webcam.")
        return

    print("Webcam connected successfully!")
    print("Show your hand to the camera.")
    print("Press Q to close.")

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            timestamp = 0

            while True:
                success, frame = camera.read()

                if not success:
                    print("ERROR: Could not read camera frame.")
                    break

                # Mirror the webcam image
                frame = cv2.flip(frame, 1)

                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Create MediaPipe image
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp += 33

                # Detect hands
                result = detector.detect_for_video(mp_image, timestamp)

                # Draw detected hands
                if result.hand_landmarks:
                    for hand_landmarks in result.hand_landmarks:
                        draw_hand_landmarks(frame, hand_landmarks)

                    hand_count = len(result.hand_landmarks)

                else:
                    hand_count = 0

                # Display hand count
                cv2.putText(
                    frame,
                    f"Hands detected: {hand_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                cv2.imshow("SIGNa Bridge - Hand Detection", frame)

                # Press Q to exit
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except Exception as error:
        print("Hand detection error:", error)

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("SIGNa Bridge camera stopped.")


if __name__ == "__main__":
    main()
