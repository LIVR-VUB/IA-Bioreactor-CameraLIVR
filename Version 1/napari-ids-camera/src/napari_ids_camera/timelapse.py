# src/napari_ids_camera/timelapse.py
from napari.qt.threading import thread_worker
import time

def start_timelapse(camera: 'IDSCamera', viewer, interval: float, n_frames: int):
    """Start capturing frames every `interval` seconds, adding them to Napari."""
    @thread_worker(connect={"yielded": viewer.add_image})
    def worker():
        for i in range(n_frames):
            img = camera.capture_single_frame()
            yield img  # this image will be added to the viewer (via the signal)
            time.sleep(interval)
    worker().start()
