# src/napari_ids_camera/segmentation.py
from cellpose import models
import numpy as np

# Load a Cellpose model (cytoplasm model as default)
cellpose_model = models.Cellpose(model_type='cyto', gpu=False)

def segment_image(image: np.ndarray, diameter: float = 0.0, flow_threshold: float = 0.4):
    """
    Perform Cellpose segmentation on a single image.
    Returns (masks, flows, styles, diams) as per cellpose API.
    """
    # Channels=0,0 for grayscale (change if using color channels)
    masks, flows, styles, diams = cellpose_model.eval(image, diameter=diameter, channels=[0, 0])
    return masks
