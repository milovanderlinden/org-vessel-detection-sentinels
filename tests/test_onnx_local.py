import os
import numpy as np
import onnxruntime as ort

ROOT_DIR = os.getcwd()
MODEL_PATH = os.path.join(ROOT_DIR, "model.onnx")

print(f"Loading ONNX runtime session for: {MODEL_PATH}")
# Initialize the ONNX inference engine
session = ort.InferenceSession(MODEL_PATH)

# Create a blank 4D numpy array matching our design specs (Batch: 1, Channels: 6, H: 800, W: 800)
blank_image = np.zeros((1, 6, 800, 800), dtype=np.float32)

print("Running local ONNX inference...")
# The keys in the dictionary must match the 'input_names' specified during export
outputs = session.run(["boxes", "scores"], {"input_image": blank_image})

boxes, scores = outputs[0], outputs[1]

print("\n--- ONNX Inference Success! ---")
print(f"Boxes Array Shape:  {boxes.shape}")
print(f"Scores Array Shape: {scores.shape}")
