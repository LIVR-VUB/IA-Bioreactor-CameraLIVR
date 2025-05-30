#!/usr/bin/env python3
import sys
import os
import logging
from datetime import datetime

import ids_peak.ids_peak as ids_peak
import ids_peak_ipl.ids_peak_ipl as ids_ipl
import ids_peak.ids_peak_ipl_extension as ids_ipl_ext
from PIL import Image

# ─── Configuration ──────────────────────────────────────────────────────────
CAPTURE_DIR    = "./captures"
EXPOSURE_US    = 20000               # in microseconds
TRIGGER_SOURCE = "Software"          # e.g., "Software", "FrameStart"
PIX_FMT        = ids_ipl.PixelFormatName_Mono8
# ────────────────────────────────────────────────────────────────────────────

# Setup logging
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
os.makedirs(CAPTURE_DIR, exist_ok=True)

# 1) Initialize library & open camera
ids_peak.Library.Initialize()
mgr = ids_peak.DeviceManager.Instance()
mgr.Update()
devices = mgr.Devices()
if not devices:
    logging.error("No IDS devices found.")
    sys.exit(1)

dev = devices[0].OpenDevice(ids_peak.DeviceAccessType_Control)
logging.info(f"Opened device: {dev.DisplayName()}")
nodemap = dev.RemoteDevice().NodeMaps()[0]

# 2) Configure trigger & exposure
nodemap.FindNode("TriggerSelector").SetCurrentEntry("ExposureStart")
nodemap.FindNode("TriggerSource").SetCurrentEntry(TRIGGER_SOURCE)
nodemap.FindNode("TriggerMode").SetCurrentEntry("On")
nodemap.FindNode("ExposureTime").SetValue(EXPOSURE_US)
logging.info(f"Exposure time set to {EXPOSURE_US} μs")

# 3) Open DataStream & announce buffers
ds = dev.DataStreams()[0].OpenDataStream()
payload = int(nodemap.FindNode("PayloadSize").Value())
buffers = []
for _ in range(ds.NumBuffersAnnouncedMinRequired()):
    buf = ds.AllocAndAnnounceBuffer(payload)
    ds.QueueBuffer(buf)
    buffers.append(buf)

# 4) Start acquisition
ds.StartAcquisition()
nodemap.FindNode("AcquisitionStart").Execute()
nodemap.FindNode("AcquisitionStart").WaitUntilDone()

# 5) Trigger & retrieve a single frame
nodemap.FindNode("TriggerSoftware").Execute()
buf = ds.WaitForFinishedBuffer(timeout_ms=2000)

# 6) Convert to Mono8 numpy array & save TIFF
raw_img = ids_ipl_ext.BufferToImage(buf)
mono_img = raw_img.ConvertTo(PIX_FMT)
arr      = mono_img.get_numpy_2D()

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
outfile   = os.path.join(CAPTURE_DIR, f"single_{timestamp}.tiff")
Image.fromarray(arr).save(outfile, format="TIFF")
logging.info(f"Saved image to {outfile}")

# ─── Cleanup ────────────────────────────────────────────────────────────────
# a) Stop camera acquisition
nodemap.FindNode("AcquisitionStop").Execute()
nodemap.FindNode("AcquisitionStop").WaitUntilDone()

# b) Attempt to stop the DataStream
try:
    ds.StopAcquisition()
except Exception:
    pass

# c) Revoke each buffer (ignore errors)
for b in buffers:
    try:
        ds.RevokeBuffer(b)
    except Exception:
        pass

# d) Close the DataStream properly
try:
    ds.CloseDataStream()
except AttributeError:
    # Fallback if named differently
    try:
        ds.Close()
    except Exception:
        pass

# e) Close the device
try:
    dev.CloseDevice()
except AttributeError:
    # Fallback if your wrapper uses a different name
    try:
        dev.Close()
    except Exception:
        pass

# f) Close the library
ids_peak.Library.Close()
logging.info("Camera closed, resources freed. Done.")
