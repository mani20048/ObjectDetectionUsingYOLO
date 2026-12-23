
import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "yolo26n_saved_model"

INPUT_SIZE = 640

CONFIDENCE_THRESHOLD = 0.40
IOU_THRESHOLD = 0.45


# COCO class names
CLASS_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]


# Load TensorFlow model
model = tf.saved_model.load(str(MODEL_PATH))

infer = model.signatures["serving_default"]

print("YOLO TensorFlow detector loaded!")


def preprocess_image(image):

    height, width = image.shape[:2]

    scale = min(
        INPUT_SIZE / width,
        INPUT_SIZE / height
    )

    new_width = int(round(width * scale))
    new_height = int(round(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height)
    )

    canvas = np.full(
        (INPUT_SIZE, INPUT_SIZE, 3),
        114,
        dtype=np.uint8
    )

    pad_x = (INPUT_SIZE - new_width) // 2
    pad_y = (INPUT_SIZE - new_height) // 2

    canvas[
        pad_y:pad_y + new_height,
        pad_x:pad_x + new_width
    ] = resized

    # BGR to RGB
    rgb_image = cv2.cvtColor(
        canvas,
        cv2.COLOR_BGR2RGB
    )

    # Normalize pixel values
    input_tensor = rgb_image.astype(np.float32) / 255.0

    # Add batch dimension
    input_tensor = np.expand_dims(
        input_tensor,
        axis=0
    )

    return input_tensor, scale, pad_x, pad_y


def detect_objects(image):

    original_height, original_width = image.shape[:2]

    input_tensor, scale, pad_x, pad_y = preprocess_image(image)

    # TensorFlow inference
    predictions = infer(
        images=tf.constant(input_tensor)
    )["output_0"]

    # Shape: (1, 84, 8400)
    predictions = predictions[0].numpy().T

    # Extract bounding boxes
    boxes = predictions[:, :4]

    # Extract class probabilities
    class_scores = predictions[:, 4:]

    class_ids = np.argmax(
        class_scores,
        axis=1
    )

    confidence_scores = np.max(
        class_scores,
        axis=1
    )

    # Confidence filtering
    valid = confidence_scores >= CONFIDENCE_THRESHOLD

    boxes = boxes[valid]
    class_ids = class_ids[valid]
    confidence_scores = confidence_scores[valid]

    if len(boxes) == 0:
        return []

    # Convert xywh to xyxy
    x_center = boxes[:, 0]
    y_center = boxes[:, 1]
    box_width = boxes[:, 2]
    box_height = boxes[:, 3]

    x1 = x_center - box_width / 2
    y1 = y_center - box_height / 2
    x2 = x_center + box_width / 2
    y2 = y_center + box_height / 2

    # Remove letterbox padding and scale to original image
    x1 = (x1 - pad_x) / scale
    y1 = (y1 - pad_y) / scale
    x2 = (x2 - pad_x) / scale
    y2 = (y2 - pad_y) / scale

    x1 = np.clip(x1, 0, original_width)
    y1 = np.clip(y1, 0, original_height)
    x2 = np.clip(x2, 0, original_width)
    y2 = np.clip(y2, 0, original_height)

    boxes_xyxy = np.column_stack(
        (x1, y1, x2, y2)
    )

    # Class-wise Non-Maximum Suppression
    detections = []

    for class_id in np.unique(class_ids):

        indices = np.where(class_ids == class_id)[0]

        class_boxes = boxes_xyxy[indices]
        class_scores = confidence_scores[indices]

        # TensorFlow NMS expects y1, x1, y2, x2
        nms_boxes = class_boxes[:, [1, 0, 3, 2]]

        selected = tf.image.non_max_suppression(
            boxes=nms_boxes,
            scores=class_scores,
            max_output_size=100,
            iou_threshold=IOU_THRESHOLD,
            score_threshold=CONFIDENCE_THRESHOLD
        ).numpy()

        for index in selected:

            detections.append({
                "box": class_boxes[index].astype(int),
                "class_id": int(class_id),
                "class_name": CLASS_NAMES[class_id],
                "confidence": float(class_scores[index])
            })

    return detections


def draw_detections(image, detections):

    for detection in detections:

        x1, y1, x2, y2 = detection["box"]

        name = detection["class_name"]
        confidence = detection["confidence"]

        label = f"{name}: {confidence:.2f}"

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    return image
