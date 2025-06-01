import os
import cv2
import numpy as np
from skimage import exposure, io

# ======== Configuration ========

input_dir = "/path/to/input_images"   # Folder containing input PNG/TIF images
output_dir = "/path/to/output_images" # Folder to save corrected images
os.makedirs(output_dir, exist_ok=True)

use_median_flatfield = False   # True to compute a flatfield by median of all frames (may use more memory)
median_downsample = 1          # If memory is an issue, you can downsample images for median calc (e.g., 2 or 4)
morph_kernel_size = 101        # Size of structuring element for morphological background (if not using median)
                              # Choose ~10% of image size or larger than the largest object to keep only smooth background

normalize_method = "percentile"  
# Options for normalize_method:
# "percentile" = contrast stretch each frame between lower and upper percentiles (e.g. 1% to 99%)
# "histogram"  = match histogram of each frame to a reference frame
# "none"       = no additional normalization (useful if you want to preserve raw intensities)

ref_index = 0  # Index of reference image for histogram matching (0 = first image in sorted order)

# ======== Flat-Field Estimation (Background) ========

flatfield = None
if use_median_flatfield:
    print("Computing flat-field by median of all frames... (this may take memory and time)")
    # Load all images (with optional downsampling to save memory)
    images_stack = []
    for fname in sorted(os.listdir(input_dir)):
        if not (fname.lower().endswith(".png") or fname.lower().endswith(".tif") or fname.lower().endswith(".tiff")):
            continue  # skip non-image files
        img = io.imread(os.path.join(input_dir, fname))
        # Downsample if specified (e.g., take every nth pixel in each dimension)
        if median_downsample > 1:
            img = img[::median_downsample, ::median_downsample]
        images_stack.append(img)
    images_stack = np.array(images_stack, dtype=np.float32)  # shape: (N, H, W) or (N, H, W, C)

    # Compute median along the stack axis (axis=0). This gives the background image.
    flatfield = np.median(images_stack, axis=0)
    # If downsampled for median, resize back to original resolution:
    if median_downsample > 1:
        original_shape = io.imread(os.path.join(input_dir, sorted(os.listdir(input_dir))[0])).shape
        flatfield = cv2.resize(flatfield.astype(np.float32), (original_shape[1], original_shape[0]))
    # Convert flatfield to float32
    flatfield = flatfield.astype(np.float32)
    # Normalize flatfield to have mean 1 (to preserve overall brightness when dividing)
    flat_mean = flatfield.mean()
    if flat_mean != 0:
        flatfield /= flat_mean
    print("Flat-field (background) estimated from median of stack.")
else:
    # No precomputed flatfield, we'll compute background per frame using morphological filtering
    print("No global flat-field will be used; using per-frame background estimation (morphological opening).")
    # Prepare structuring element for morphological open (elliptical kernel)
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size))

# If using histogram matching, prepare reference histogram
if normalize_method == "histogram":
    # Use skimage.io to read reference image (to ensure we get correct dtype)
    ref_path = sorted([f for f in os.listdir(input_dir) if f.lower().endswith((".png", ".tif", ".tiff"))])[ref_index]
    reference_image = io.imread(os.path.join(input_dir, ref_path))
    # If flatfield is computed, also apply to reference for true target distribution after correction
    if flatfield is not None:
        ref_float = reference_image.astype(np.float32)
        reference_image = (ref_float / (flatfield + 1e-8)).astype(reference_image.dtype)

# ======== Processing Each Image ========

print("Processing images and saving results...")
for fname in sorted(os.listdir(input_dir)):
    if not (fname.lower().endswith(".png") or fname.lower().endswith(".tif") or fname.lower().endswith(".tiff")):
        continue
    in_path = os.path.join(input_dir, fname)
    out_path = os.path.join(output_dir, fname)
    
    # Read image (use cv2.IMREAD_UNCHANGED to preserve dtype and channels)
    img = cv2.imread(in_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Skipping file (unable to read): {fname}")
        continue

    # Convert image to float32 for processing (preserve intensity scale)
    img_float = img.astype(np.float32)

    # Estimate background for this frame:
    if flatfield is not None:
        # Use precomputed flatfield for correction
        background = flatfield
    else:
        # Compute background by morphological opening (removes smaller bright/dark features, keeps smooth illumination)
        # If images are brightfield (background bright, objects dark), opening will get the bright background.
        background = cv2.morphologyEx(img_float, cv2.MORPH_OPEN, morph_kernel)
        background = background.astype(np.float32)
        # Normalize background similarly to flatfield (mean 1) to avoid changing overall exposure
        bg_mean = background.mean()
        if bg_mean != 0:
            background /= bg_mean

    # Apply illumination correction by dividing by background (flat-field correction).
    corrected_float = img_float / (background + 1e-8)  # add a tiny value to avoid division by zero
    # After division, the image should have more uniform illumination. It's still float.

    # Intensity normalization across frames:
    if normalize_method == "histogram":
        # Match histogram to the reference image's histogram (frame that we chose as reference).
        # skimage's match_histograms can handle multi-channel as well.
        # First, we need to convert corrected image to the same dtype as reference for matching.
        corrected_dtype = reference_image.dtype  # dtype like uint8 or uint16
        # Clip values to valid range before converting to avoid overflow
        if corrected_dtype == np.uint8:
            corrected_clipped = np.clip(corrected_float, 0, 255)
        elif corrected_dtype == np.uint16:
            corrected_clipped = np.clip(corrected_float, 0, 65535)
        else:
            corrected_clipped = corrected_float  # assume float in [0,1]
        corrected_uint = corrected_clipped.astype(corrected_dtype)
        # Perform histogram matching
        matched = exposure.match_histograms(corrected_uint, reference_image, multichannel=(len(corrected_uint.shape) == 3 and corrected_uint.shape[2] > 1))
        # Convert back to float32 for potential further processing
        result = matched.astype(corrected_uint.dtype)
    elif normalize_method == "percentile":
        # Stretch contrast between 1st and 99th percentiles (to remove extreme outliers)
        lo = np.percentile(corrected_float, 1)
        hi = np.percentile(corrected_float, 99)
        if hi > lo:
            norm = (corrected_float - lo) / (hi - lo)
        else:
            norm = corrected_float  # avoid division by zero if hi == lo
        # Clip to [0,1] then scale to full 0-255 (8-bit) or 0-65535 (16-bit) based on original depth
        norm = np.clip(norm, 0, 1)
        if img.dtype == np.uint16 or img.max() > 255:
            # assume 16-bit input
            result = (norm * 65535).astype(np.uint16)
        else:
            # 8-bit input
            result = (norm * 255).astype(np.uint8)
    else:
        # No normalization: just clip to valid range of original dtype
        if img.dtype == np.uint16 or img.max() > 255:
            result = np.clip(corrected_float, 0, 65535).astype(np.uint16)
        else:
            result = np.clip(corrected_float, 0, 255).astype(np.uint8)

    # Save the result image
    cv2.imwrite(out_path, result)
