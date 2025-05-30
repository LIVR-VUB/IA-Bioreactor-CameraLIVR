# src/napari_ids_camera/camera_control.py
from ids_peak import ids_peak, ids_peak_ipl_extension
import numpy as np

class IDSCamera:
    """Wraps IDS uEye+ camera control using the IDS Peak API, opened on demand."""

    def __init__(self):
        # Initialize the Peak library; do not open hardware yet
        ids_peak.Library.Initialize()
        self._is_open = False

    def open(self):
        """Find & open the first camera, configure continuous streaming."""
        if self._is_open:
            return

        dm = ids_peak.DeviceManager.Instance()
        dm.Update()
        if dm.Devices().empty():
            raise RuntimeError("No IDS camera found")

        self.device       = dm.Devices()[0].OpenDevice(ids_peak.DeviceAccessType_Control)
        self.remote_nodes = self.device.RemoteDevice().NodeMaps()[0]
        self.data_stream  = self.device.DataStreams()[0]

        # set AcquisitionMode → Continuous
        mode_node   = self.remote_nodes.FindNode("AcquisitionMode")
        entries_map = mode_node.GetEntries()             # get the enumeration entries
        cont_entry  = entries_map.FindNode("Continuous") # find the entry named "Continuous"
        if cont_entry is None:
            available = [e.GetName() for e in entries_map]
            raise RuntimeError(f"'Continuous' not in AcquisitionMode entries: {available}")
        mode_node.SetIntValue(cont_entry.GetValue())

        # start streaming channel
        self.data_stream.Open(ids_peak.DataStreamAccess_0)
        self._is_open = True

    def close(self):
        """Close stream and device."""
        if getattr(self, "data_stream", None):
            self.data_stream.Close()
        if getattr(self, "device", None):
            self.device.Close()
        self._is_open = False

    def _ensure_open(self):
        if not self._is_open:
            self.open()

    def set_exposure(self, exposure_ms: float):
        self._ensure_open()
        node = self.remote_nodes.FindNode("ExposureTime")
        node.SetValue(exposure_ms)

    def set_gain(self, gain: float):
        self._ensure_open()
        node = self.remote_nodes.FindNode("Gain")
        node.SetValue(gain)

    def set_roi(self, x: int, y: int, width: int, height: int):
        self._ensure_open()
        self.remote_nodes.FindNode("Width").SetValue(width)
        self.remote_nodes.FindNode("Height").SetValue(height)
        self.remote_nodes.FindNode("OffsetX").SetValue(x)
        self.remote_nodes.FindNode("OffsetY").SetValue(y)

    def capture_single_frame(self) -> np.ndarray:
        """Acquire a single frame and return it as a numpy array."""
        self._ensure_open()

        self.data_stream.StartAcquisition()
        self.remote_nodes.FindNode("AcquisitionStart").Execute()
        self.remote_nodes.FindNode("AcquisitionStart").WaitUntilDone()

        buf = self.data_stream.WaitForFinishedBuffer(2000)
        img = ids_peak_ipl_extension.BufferToImage(buf)
        data = img.GetImageData()

        self.data_stream.QueueBuffer(buf)
        self.remote_nodes.FindNode("AcquisitionStop").Execute()
        self.remote_nodes.FindNode("AcquisitionStop").WaitUntilDone()

        return np.copy(data)
