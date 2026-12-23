
import cv2
import time

from src.detector import detect_objects, draw_detections


# Initialize webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Unable to access webcam!")


# Set webcam resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


print("Starting real-time YOLO detection...")
print("Press Q or ESC to exit")


previous_time = 0


try:

    while True:

        # Capture webcam frame
        ret, frame = cap.read()

        if not ret:
            print("Unable to capture frame")
            break

        # Perform object detection
        detections = detect_objects(frame)

        # Draw bounding boxes and labels
        result = draw_detections(
            frame.copy(),
            detections
        )

        # Calculate FPS
        current_time = time.time()

        fps = 1 / (current_time - previous_time) if previous_time else 0

        previous_time = current_time

        # Display object count
        cv2.putText(
            result,
            f"Objects: {len(detections)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Display FPS
        cv2.putText(
            result,
            f"FPS: {fps:.2f}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Display webcam output
        cv2.imshow(
            "YOLO Real-Time Object Detection",
            result
        )

        # Exit using Q or ESC
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break


finally:

    cap.release()

    cv2.destroyAllWindows()

    print("Webcam released successfully!")
