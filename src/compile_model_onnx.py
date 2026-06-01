import sys
from types import ModuleType
from unittest.mock import MagicMock
import os
import json
import torch
import torchvision  # Crucial! Tells ONNX how to translate the torchvision::nms operation
from pathlib import Path

# ==============================================================================
# GEOSPATIAL MOCKING HEADER
# ==============================================================================
mock_spatial_lib = MagicMock()
mock_spatial_lib.Transformer.return_value.TransformPoint.return_value = (
    1,
    (0.0, 0.0, 0.0),
)
sys.modules["osgeo"] = mock_spatial_lib
sys.modules["osgeo.gdal"] = mock_spatial_lib
sys.modules["osgeo.gdalport"] = mock_spatial_lib
sys.modules["gdal"] = mock_spatial_lib

from src.data.image import Channels
from src.models import models

# ==========================================
# CONFIGURATION PATHS
# ==========================================
model_path = "src/model_artifacts/frcnn_cmp2/3dff445"
PATH_TO_BEST_PTH = f"{model_path}/best.pth"
PATH_TO_CFG = f"{model_path}/cfg.json"
OUTPUT_MODEL_NAME = "model.onnx"  # Triton prefers exactly 'model.onnx'
OUTPUT_MODEL_PATH = Path.cwd() / "1/" / OUTPUT_MODEL_NAME

print(f"Saving to {OUTPUT_MODEL_PATH}")

device = torch.device("cpu")


# ==============================================================================
# ONNX COMPATIBLE WRAPPER
# Accepts a standard 4D tensor instead of a Python list to satisfy ONNX standards.
# ==============================================================================
class ModelONNXWrapper(torch.nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward(self, x):
        # x arrives as a 4D Tensor: [Batch size, 6, 800, 800]
        # We unbind/split the batch into a standard Python list of 3D tensors for the base model
        images_list = [img for img in x]

        outputs = self.base_model(images_list)

        detections_list = outputs[0]
        first_image_results = detections_list[0]

        boxes = first_image_results["boxes"]
        scores = first_image_results["scores"]

        return boxes, scores


def main():
    if not os.path.exists(PATH_TO_BEST_PTH):
        raise FileNotFoundError(f"Weights file not found at root: {PATH_TO_BEST_PTH}")
    if not os.path.exists(PATH_TO_CFG):
        raise FileNotFoundError(f"Configuration file not found at root: {PATH_TO_CFG}")

    print(f"Reading configuration from {PATH_TO_CFG}...")
    with open(PATH_TO_CFG, "r") as f:
        model_cfg = json.load(f)

    data_cfg = model_cfg["Data"]
    options = model_cfg["Options"]
    channels = Channels(model_cfg["Channels"])
    model_name = model_cfg["Architecture"]

    # Replicate setup block for structural initialization
    example_tensor = torch.zeros((6, 800, 800), dtype=torch.float32)
    example = [example_tensor, None]

    print(f"Initializing architecture: {model_name}...")
    model_cls = models[model_name]
    base_model = model_cls(
        {
            "Channels": channels,
            "Device": device,
            "Model": model_cfg,
            "Options": options,
            "Data": data_cfg,
            "Example": example,
        }
    )

    print(f"Loading weights from {PATH_TO_BEST_PTH}...")
    base_model.load_state_dict(torch.load(PATH_TO_BEST_PTH, map_location=device))
    base_model.eval()

    print("Wrapping model for 4D ONNX tensor inputs...")
    wrapper_model = ModelONNXWrapper(base_model)
    wrapper_model.eval()

    # Create a standard 4D Dummy Input: [Batch: 1, Channels: 6, Height: 800, Width: 800]
    dummy_input = torch.zeros((1, 6, 800, 800), dtype=torch.float32)

    print("Exporting model to ONNX graph format...")
    torch.onnx.export(
        wrapper_model,  # Wrapped Model
        dummy_input,  # 4D Dummy input tensor
        OUTPUT_MODEL_PATH,  # Output filename
        export_params=True,  # Store trained weights inside the file
        opset_version=16,  # Opset 16+ safely translates torchvision::nms into ONNX operators
        input_names=["input_image"],  # Name of the input layer for serving
        output_names=["boxes", "scores"],  # Names of output layers
        dynamic_axes={  # Allow variable batch sizes during production serving
            "input_image": {0: "batch_size"},
            "boxes": {0: "num_detections"},
            "scores": {0: "num_detections"},
        },
    )
    print(f"🎉 Success! Saved RHOAI-ready ONNX model to: {OUTPUT_MODEL_PATH}")


if __name__ == "__main__":
    main()
