from qtpy.QtWidgets import QWidget, QVBoxLayout
from magicgui import magicgui
from napari.types import ImageData

from .camera_control import IDSCamera
from .timelapse import start_timelapse
from .segmentation import segment_image


class CameraWidget:
    """A Napari dock widget for controlling the IDS camera."""

    def __init__(self, napari_viewer):
        self.viewer = napari_viewer
        self.camera = IDSCamera()  # Camera not opened yet
        self.gui = self._create_gui()

    def _ensure_open(self):
        """Open the camera if not already opened."""
        if not self.camera._is_open:
            self.camera.open()

    def _create_gui(self) -> QWidget:
        """Builds and returns the full control GUI."""

        @magicgui(
            exposure={"widget_type": "FloatSlider", "min": 0.1, "max": 100.0, "step": 0.1},
            gain={"widget_type": "FloatSlider", "min": 0.0, "max": 50.0, "step": 0.1},
            roi_x={"widget_type": "SpinBox", "min": 0, "max": 10000},
            roi_y={"widget_type": "SpinBox", "min": 0, "max": 10000},
            roi_w={"widget_type": "SpinBox", "min": 1, "max": 10000},
            roi_h={"widget_type": "SpinBox", "min": 1, "max": 10000},
            call_button="Apply Settings",
        )
        def apply_settings(exposure: float, gain: float,
                           roi_x: int, roi_y: int,
                           roi_w: int, roi_h: int):
            self._ensure_open()
            self.camera.set_exposure(exposure)
            self.camera.set_gain(gain)
            self.camera.set_roi(roi_x, roi_y, roi_w, roi_h)
            print(f"Applied: Exposure={exposure}ms, Gain={gain}, ROI=({roi_x},{roi_y},{roi_w},{roi_h})")

        @magicgui(call_button="Capture Image")
        def capture():
            self._ensure_open()
            img = self.camera.capture_single_frame()
            self.viewer.add_image(img, name=f"IDS Capture {len(self.viewer.layers)}")

        @magicgui(
            interval={"min": 0.1, "max": 10.0, "step": 0.1},
            frames={"min": 1, "max": 100, "step": 1},
            call_button="Start Timelapse",
        )
        def timelapse(interval: float = 1.0, frames: int = 10):
            self._ensure_open()
            start_timelapse(self.camera, self.viewer, interval, frames)

        @magicgui(call_button="Segment Last Image")
        def segment_current():
            layers = [ly for ly in self.viewer.layers if "IDS Capture" in ly.name]
            if not layers:
                print("No capture to segment.")
                return
            img = layers[-1].data
            masks = segment_image(img)
            self.viewer.add_labels(masks, name="Segmentation")

        container = QWidget()
        layout = QVBoxLayout()
        container.setLayout(layout)

        for widget in (apply_settings, capture, timelapse, segment_current):
            layout.addWidget(widget.native)

        return container
