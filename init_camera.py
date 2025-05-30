import sys
import logging
from datetime import datetime

# Third-party imports
from pyueye import ueye
import numpy as np
from PIL import Image

# Configure logging (to console)
logging.basicConfig(level=logging.INFO, 
                    format="%(asctime)s [%(levelname)s] %(message)s")

# >>> Configurable parameters >>>
CAMERA_ID = 0               # 0 = first camera; or use 1,2,... for specific camera IDs
IMAGE_WIDTH = 1280          # Desired image width (in pixels)
IMAGE_HEIGHT = 1024         # Desired image height (in pixels)
COLOR_CAMERA = True         # True if camera is color, False if monochrome
EXPOSURE_TIME_MS = 20.0     # Exposure time in milliseconds (adjust as needed)
OUTPUT_DIR = "."            # Directory to save the image ("." = current directory)
# <<< End of configurable parameters <<<

# Initialize camera handle
hCam = ueye.HIDS(CAMERA_ID)
ret = ueye.is_InitCamera(hCam, None)
if ret != ueye.IS_SUCCESS:
    logging.error(f"Camera initialization failed (error {ret}).")
    sys.exit(1)
logging.info("Camera initialized successfully.")

# Set color mode (depends on camera type)
if COLOR_CAMERA:
    # For color cameras, use 24-bit BGR color mode
    ret = ueye.is_SetColorMode(hCam, ueye.IS_CM_BGR8_PACKED)
    bits_per_pixel = 24  # 8 bits * 3 channels (BGR8)
else:
    # For monochrome cameras, use 8-bit grayscale mode
    ret = ueye.is_SetColorMode(hCam, ueye.IS_CM_MONO8)
    bits_per_pixel = 8   # 8 bits * 1 channel (mono)
if ret != ueye.IS_SUCCESS:
    logging.error(f"Failed to set color mode (error {ret}).")
    ueye.is_ExitCamera(hCam)
    sys.exit(1)

# Set region of interest (AOI) to desired width and height (starting at 0,0)
rect_aoi = ueye.IS_RECT()
rect_aoi.s32X = ueye.int(0)
rect_aoi.s32Y = ueye.int(0)
rect_aoi.s32Width = ueye.int(IMAGE_WIDTH)
rect_aoi.s32Height = ueye.int(IMAGE_HEIGHT)
ret = ueye.is_AOI(hCam, ueye.IS_AOI_IMAGE_SET_AOI, rect_aoi, ueye.sizeof(rect_aoi))
if ret != ueye.IS_SUCCESS:
    logging.error(f"Failed to set AOI to {IMAGE_WIDTH}x{IMAGE_HEIGHT} (error {ret}).")
    ueye.is_ExitCamera(hCam)
    sys.exit(1)

# Allocate image memory for the camera (for one frame)
pcImageMemory = ueye.c_mem_p()
memID = ueye.int()
ret = ueye.is_AllocImageMem(hCam, IMAGE_WIDTH, IMAGE_HEIGHT, bits_per_pixel, pcImageMemory, memID)
if ret != ueye.IS_SUCCESS:
    logging.error(f"Failed to allocate image memory (error {ret}).")
    ueye.is_ExitCamera(hCam)
    sys.exit(1)
# Activate the allocated image memory
ret = ueye.is_SetImageMem(hCam, pcImageMemory, memID)
if ret != ueye.IS_SUCCESS:
    logging.error(f"Failed to set active memory (error {ret}).")
    ueye.is_FreeImageMem(hCam, pcImageMemory, memID)
    ueye.is_ExitCamera(hCam)
    sys.exit(1)

# (Optional) Set exposure time (in milliseconds)
# Note: The camera might adjust to the nearest possible exposure; we retrieve the actual value.
exposure_param = ueye.double(EXPOSURE_TIME_MS)
actual_exposure = ueye.double()
ret = ueye.is_SetExposureTime(hCam, exposure_param, actual_exposure)
if ret == ueye.IS_SUCCESS:
    logging.info(f"Exposure time set to ~{actual_exposure.value:.2f} ms")
else:
    logging.warning(f"Failed to set exposure time (error {ret}). Using default exposure.")

# --- Capture a single frame ---
# Use is_FreezeVideo for one-shot image capture (wait until image is captured)&#8203;:contentReference[oaicite:3]{index=3}
ret = ueye.is_FreezeVideo(hCam, ueye.IS_WAIT)
if ret != ueye.IS_SUCCESS:
    logging.error(f"Image capture failed (error {ret}).")
else:
    # Copy image data from camera memory to a NumPy array
    # Compute line increment (stride) in bytes for one image row
    lineinc = IMAGE_WIDTH * int((bits_per_pixel + 7) / 8)
    array = ueye.get_data(pcImageMemory, IMAGE_WIDTH, IMAGE_HEIGHT, bits_per_pixel, lineinc, copy=True)
    # Reshape the raw data to a 3D array (height, width, channels) or 2D for mono&#8203;:contentReference[oaicite:4]{index=4}
    if bits_per_pixel == 24:
        img_array = np.reshape(array, (IMAGE_HEIGHT, IMAGE_WIDTH, 3))
        # Convert BGR to RGB color for saving
        img_array = img_array[..., ::-1]  # swap B and R channels
    else:
        img_array = np.reshape(array, (IMAGE_HEIGHT, IMAGE_WIDTH))  # grayscale image
    # Save image as TIFF with timestamp in filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"capture_{timestamp}.tiff"
    filepath = (OUTPUT_DIR + "/" + filename) if OUTPUT_DIR != "." else filename
    try:
        Image.fromarray(img_array).save(filepath, format="TIFF")
        logging.info(f"Image captured and saved to '{filepath}'")
    except Exception as e:
        logging.error(f"Failed to save image: {e}")

# Clean up resources
ueye.is_FreeImageMem(hCam, pcImageMemory, memID)
ueye.is_ExitCamera(hCam)
logging.info("Camera closed. Script completed.")
