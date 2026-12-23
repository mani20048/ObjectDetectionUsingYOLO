
import cv2

from src.detector import detect_objects, draw_detections


image = cv2.imread("images/20-Image Object Detection Test Collage-2.png")

if image is None:
    raise FileNotFoundError("Image not found!")


# Perform object detection
detections = detect_objects(image)

print("Total objects detected:", len(detections))

for detection in detections:

    print(
        detection["class_name"],
        detection["confidence"]
    )


# Draw bounding boxes
result = draw_detections(
    image.copy(),
    detections
)


cv2.imshow("YOLO Object Detection", result)

cv2.imwrite("output/detected_image.jpg", result)

cv2.waitKey(0)

cv2.destroyAllWindows()
