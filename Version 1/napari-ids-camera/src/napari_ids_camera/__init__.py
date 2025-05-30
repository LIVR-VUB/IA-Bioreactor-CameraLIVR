# src/napari_ids_camera/__init__.py

__version__ = "0.1.0"

from napari.viewer import Viewer
from ._widget import CameraWidget

def camera_widget(viewer: Viewer):
    """
    Napari entry point.  `viewer` is injected automatically by npe2
    because of autogenerate: true in your manifest.
    """
    return CameraWidget(viewer)
