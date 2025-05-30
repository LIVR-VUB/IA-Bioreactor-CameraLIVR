__version__ = "0.1.0"

from napari.viewer import Viewer
from ._widget import CameraWidget

def camera_widget(viewer: Viewer):
    return CameraWidget(viewer).gui
