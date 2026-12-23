
import cv2

from src.detector import detect_objects, draw_detections


# Open input video
cap = cv2.VideoCapture("videos/10464570-uhd_4096_2160_25fps.mp4")

if not cap.isOpened():
    raise FileNotFoundError("Unable to open video!")


# Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("Original video width:", width)
print("Original video height:", height)
print("Original aspect ratio:", width / height)

print("Video FPS:", fps)
print("Video resolution:", width, height)


# Create output video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    "output/detected_video.mp4",
    fourcc,
    fps if fps > 0 else 25,
    (width, height)
)

if not out.isOpened():
    raise RuntimeError("Unable to create output video!")


while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Detect objects in current frame
    detections = detect_objects(frame)

    # Draw bounding boxes and labels
    result = draw_detections(
        frame.copy(),
        detections
    )

    # Display object count
    cv2.putText(
        result,
        f"Objects: {len(detections)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Display video
    cv2.imshow("YOLO Video Detection", result)

    # Save processed frame
    out.write(result)

    # Press q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
out.release()

cv2.destroyAllWindows()

print("Video processing completed!")
