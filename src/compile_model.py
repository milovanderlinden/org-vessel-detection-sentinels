import sys
from types import ModuleType
from unittest.mock import MagicMock
import os
import json
import torch
import torch.nn as nn


# ==============================================================================
# GEOSPATIAL MOCKING HEADER
# Tricks Python into ignoring missing GDAL binary dependencies during compilation
# ==============================================================================
mock_spatial_lib = MagicMock()

# Safely handle the TransformPoint call if it ever triggers during init
mock_spatial_lib.Transformer.return_value.TransformPoint.return_value = (
    1,
    (0.0, 0.0, 0.0),
)

# Inject into sys.modules so any style of import passes without errors
sys.modules["osgeo"] = mock_spatial_lib
sys.modules["osgeo.gdal"] = mock_spatial_lib
sys.modules["osgeo.gdalport"] = mock_spatial_lib
sys.modules["gdal"] = mock_spatial_lib

# Absolute imports from the project root perspective


# ==========================================
# CONFIGURATION PATHS (Relative to Project Root)
# ==========================================
from src.data.image import Channels
from src.models import models

model_path = "src/model_artifacts/frcnn_cmp2/3dff445"
PATH_TO_BEST_PTH = f"{model_path}/best.pth"
PATH_TO_CFG = f"{model_path}/cfg.json"
OUTPUT_MODEL_NAME = "detect-vesels.pt"

device = torch.device("cpu")  # CPU is perfectly fine for model compilation


class ModelTraceWrapper(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward(self, images_list):
        # Forward pass through your custom frcnn_cmp2 architecture
        outputs = self.base_model(images_list)

        # Unpack the nesting based on your pipeline execution logic:
        # pipeline.py line 348: `output = model([crop])[0][0]`
        detections_list = outputs[0]
        first_image_results = detections_list[0]

        boxes = first_image_results["boxes"]
        scores = first_image_results["scores"]

        # Return clean raw tensors so torch.jit.trace succeeds flawlessly
        return boxes, scores


def main():
    # 1. Sanity Checks
    if not os.path.exists(PATH_TO_BEST_PTH):
        raise FileNotFoundError(f"Weights file not found at root: {PATH_TO_BEST_PTH}")
    if not os.path.exists(PATH_TO_CFG):
        raise FileNotFoundError(f"Configuration file not found at root: {PATH_TO_CFG}")

    # 2. Extract configuration logic exactly like pipeline.py
    print(f"Reading configuration from {PATH_TO_CFG}...")
    with open(PATH_TO_CFG, "r") as f:
        model_cfg = json.load(f)

    data_cfg = model_cfg["Data"]
    options = model_cfg["Options"]
    channels = Channels(model_cfg["Channels"])
    model_name = model_cfg["Architecture"]

    # 3. Replicate the example block format from pipeline.py
    # The pipeline passes a 3D slice: [Channels (6), Height (800), Width (800)]
    print("Creating setup example tensor...")
    example_tensor = torch.zeros((6, 800, 800), dtype=torch.float32)
    example = [example_tensor, None]

    # 4. Initialize the custom model class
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

    # 5. Load your specific best.pth weights file
    print(f"Loading weights from {PATH_TO_BEST_PTH}...")
    base_model.load_state_dict(torch.load(PATH_TO_BEST_PTH, map_location=device))
    base_model.eval()

    print("Wrapping model for clean JIT tensor outputs...")
    wrapper_model = ModelTraceWrapper(base_model)
    wrapper_model.eval()
    # 6. Trace the model execution graph
    # pipeline.py line 348 shows: output = model([crop])[0][0]
    # The forward pass expects a Python LIST containing the 3D tensor.
    print("Tracing model execution graph...")
    trace_input_list = [torch.zeros((6, 800, 800), dtype=torch.float32)]

    with torch.no_grad():
        # Pass the list inside a tuple wrapper to torch.jit.trace
        # If your specific framework complains about list tracing,
        # swap this line to: traced_model = torch.jit.script(model)
        traced_model = torch.jit.trace(
            wrapper_model, (trace_input_list,), check_trace=False
        )

    # 7. Export for OpenShift AI
    traced_model.save(OUTPUT_MODEL_NAME)
    print(f"🎉 Success! Saved RHOAI-ready model to: {OUTPUT_MODEL_NAME}")


if __name__ == "__main__":
    main()
