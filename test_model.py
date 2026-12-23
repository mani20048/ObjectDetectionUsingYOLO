
import tensorflow as tf
from pathlib import Path


MODEL_PATH = Path("models/yolo26n_saved_model")

# Check whether model exists
if not (MODEL_PATH / "saved_model.pb").exists():
    raise FileNotFoundError(
        f"SavedModel not found: {MODEL_PATH}"
    )

# Load TensorFlow SavedModel
model = tf.saved_model.load(str(MODEL_PATH))

print("YOLO model loaded successfully!")

# Access inference signature
infer = model.signatures["serving_default"]

print("\nAvailable input details:")
print(infer.structured_input_signature)

print("\nAvailable output details:")
print(infer.structured_outputs)

print("\nTensorFlow model loading successful!")
