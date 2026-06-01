import torch
import torchvision
from pathlib import Path

# 1. Load the compiled TorchScript model
root_dir = Path.cwd()
MODEL_PATH = root_dir / "detect-vesels.pt"
print(f"Loading {MODEL_PATH}...")
model = torch.jit.load(MODEL_PATH)
model.eval()

# 2. Replicate the exact input format expected by the model wrapper
# A list containing one 3D tensor of shape: [Channels (6), Height (800), Width (800)]
test_input = [torch.zeros((6, 800, 800), dtype=torch.float32)]

# 3. Run a quick forward pass
print("Running inference...")
with torch.no_grad():
    boxes, scores = model(test_input)

# 4. Verify outputs
print("\n--- Inference Success! ---")
print(f"Boxes Tensor Shape:  {boxes.shape}")
print(f"Scores Tensor Shape: {scores.shape}")
print(f"Top 5 Box Coordinates:\n{boxes[:5]}")
print(f"Top 5 Scores:\n{scores[:5]}")
