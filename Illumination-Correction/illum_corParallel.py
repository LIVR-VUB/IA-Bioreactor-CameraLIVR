import os
import cv2
import numpy as np
from skimage import exposure, io
from concurrent.futures import ProcessPoolExecutor, as_completed


# ======== Configuration ========

input_dir = "/home/arka/Desktop/Heps_timelapse"    # folder with your raw PNG/TIF images
output_dir = "/home/arka/Desktop/IDS-Bioreactor-LIVR/Illumination-Correction/illum_corrected_GPU"  # folder where corrected images will be saved
os.makedirs(output_dir, exist_ok=True)

# If True, compute one “flatfield” by taking a median over all frames (expensive in memory/time).
# If False, each frame’s background is estimated on‐the‐fly (morphological open or GPU Gaussian blur).
use_median_flatfield = False
median_downsample = 1       # e.g. downsample by factor=2 or 4 if you want to save memory during median
                            # (set to 1 to use full resolution)

# If not using a global flatfield, pick how to estimate each frame’s background:
#   - CPU “morphological open” uses a large elliptical kernel
#   - GPU “Gaussian blur” approximates the same slow illumination gradient
use_cuda = False             # True → try to use cv2.cuda; if unavailable, automatically falls back to CPU
morph_kernel_size = 101     # (only used if use_cuda=False). Should be ≳10%–20% of image width/height.

# Normalization after illumination correction:
normalize_method = "percentile"  
#   "percentile" = contrast‐stretch each frame between P1 and P99 percentiles
#   "histogram"  = match each frame’s histogram to a reference frame
#   "none"       = skip any further normalization

ref_index = 0  # if using "histogram", index of the reference frame in sorted order


# ======== Step 1: Gather all valid image filenames in sorted order ========

def list_image_files(folder):
    exts = (".png", ".tif", ".tiff")
    fnames = [f for f in os.listdir(folder) if f.lower().endswith(exts)]
    return sorted(fnames)

all_files = list_image_files(input_dir)
if len(all_files) == 0:
    raise RuntimeError(f"No PNG/TIF images found in {input_dir!r}.")

print(f"Found {len(all_files)} images in '{input_dir}'.\n")


# ======== Step 2: Precompute global flatfield (optional) ========

flatfield = None
if use_median_flatfield:
    print("Computing global flatfield by median of all frames... (this may take a while)\n")
    sample_shape = io.imread(os.path.join(input_dir, all_files[0])).shape
    # If we’re downsampling, we will compute on smaller arrays to save RAM:
    if median_downsample > 1:
        print(f"  • Downsampling by factor {median_downsample} for median calculation.")
    stack = []
    for fname in all_files:
        img = io.imread(os.path.join(input_dir, fname)).astype(np.float32)
        if median_downsample > 1:
            img = img[::median_downsample, ::median_downsample]
        stack.append(img)
    stack = np.stack(stack, axis=0)  # shape = (N, H', W') or (N, H', W', C)

    # Compute median along axis=0
    median_flat = np.median(stack, axis=0).astype(np.float32)

    # If we downsampled, resize median_flat back to original size:
    if median_downsample > 1:
        h0, w0 = sample_shape[:2]
        median_flat = cv2.resize(median_flat, (w0, h0), interpolation=cv2.INTER_LINEAR)

    # Normalize to mean=1 so that dividing preserves overall brightness
    mean_val = float(np.mean(median_flat))
    if mean_val > 0:
        median_flat /= mean_val

    flatfield = median_flat
    print("  ✓ Global flatfield computed and normalized to mean=1.\n")


else:
    # Pre-create a CPU morphology kernel if we need it
    if not use_cuda:
        print("No global flatfield: will estimate each frame’s background using CPU morphological opening.\n")
        morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                 (morph_kernel_size, morph_kernel_size))
    else:
        print("No global flatfield: will estimate each frame’s background using GPU Gaussian blur (if available).\n")


# ======== Step 3: If histogram matching, load reference image (and correct it if flatfield exists) ========

reference_image = None
if normalize_method == "histogram":
    ref_name = all_files[ref_index]
    ref_path = os.path.join(input_dir, ref_name)
    reference_image = io.imread(ref_path)
    reference_image = reference_image.astype(reference_image.dtype)  # keep original dtype

    if flatfield is not None:
        # Apply the same flatfield correction to the reference, so we match “corrected” histograms
        rf = reference_image.astype(np.float32)
        reference_image = (rf / (flatfield + 1e-8)).astype(reference_image.dtype)

    print(f"Using '{ref_name}' as histogram reference.\n")


# ======== Step 4: Define the per-frame worker function ========

def process_single_frame(fname):
    """
    Read `fname` from input_dir, apply illumination correction + normalization,
    and write to output_dir/fname. Returns (fname, success_flag, error_msg).
    """
    in_path = os.path.join(input_dir, fname)
    out_path = os.path.join(output_dir, fname)

    try:
        # 1) Read image (preserve dtype and channels)
        img = cv2.imread(in_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            return (fname, False, "cv2.imread returned None")

        img_dtype = img.dtype
        img_float = img.astype(np.float32)

        # 2) Estimate background (either global or per-frame)
        if flatfield is not None:
            background = flatfield

        else:
            # Per-frame background:
            if use_cuda and hasattr(cv2, "cuda"):
                # --- GPU path (Gaussian blur) ---
                # Convert CV_32F numpy array to GPU mat
                gpu_mat = cv2.cuda_GpuMat()
                gpu_mat.upload(img_float)

                # Choose a large sigma (e.g. morph_kernel_size/2) to capture broad illumination
                # If your images are, say, 2048×2048, a sigma of 50–100 often works well. 
                # Here we set sigma = morph_kernel_size / 3 as an example:
                sigma = morph_kernel_size / 3.0
                # Create a GPU‐Gaussian filter (srcType=cv2.CV_32F, dstType=cv2.CV_32F)
                gauss = cv2.cuda.createGaussianFilter(srcType=cv2.CV_32F,
                                                      dstType=cv2.CV_32F,
                                                      ksize=(0, 0),
                                                      sigma1=sigma,
                                                      sigma2=0)
                # Apply it
                gpu_bg = gauss.apply(gpu_mat)
                background = gpu_bg.download().astype(np.float32)

                # Normalize background to mean=1
                bg_mean = float(np.mean(background))
                if bg_mean > 0:
                    background /= bg_mean

            else:
                # --- CPU path (morphological opening) ---
                bg = cv2.morphologyEx(img_float, cv2.MORPH_OPEN, morph_kernel)
                bg = bg.astype(np.float32)
                bg_mean = float(np.mean(bg))
                if bg_mean > 0:
                    bg /= bg_mean
                background = bg

        # 3) Flat‐field correction: divide by background
        corrected = img_float / (background + 1e-8)  # float32

        # 4) Normalize intensity across frames
        if normalize_method == "histogram":
            # Clip & cast so that match_histograms doesn’t overflow
            if reference_image.dtype == np.uint8:
                clipped = np.clip(corrected, 0, 255)
                cast = clipped.astype(np.uint8)
            elif reference_image.dtype == np.uint16:
                clipped = np.clip(corrected, 0, 65535)
                cast = clipped.astype(np.uint16)
            else:
                # assume float in [0,1] already, but if your image is float32 in [0, 1]:
                cast = corrected.copy()

            matched = exposure.match_histograms(
                cast,
                reference_image,
                multichannel=(cast.ndim == 3 and cast.shape[2] > 1)
            )
            result = matched.astype(cast.dtype)

        elif normalize_method == "percentile":
            lo = np.percentile(corrected, 1)
            hi = np.percentile(corrected, 99)
            if hi > lo:
                norm = (corrected - lo) / (hi - lo)
            else:
                norm = corrected
            norm = np.clip(norm, 0, 1)

            # Convert back to original bit depth
            if img_dtype == np.uint16 or img.max() > 255:
                result = (norm * 65535).astype(np.uint16)
            else:
                result = (norm * 255).astype(np.uint8)

        else:  # normalize_method == "none"
            if img_dtype == np.uint16 or img.max() > 255:
                result = np.clip(corrected, 0, 65535).astype(np.uint16)
            else:
                result = np.clip(corrected, 0, 255).astype(np.uint8)

        # 5) Save result
        cv2.imwrite(out_path, result)
        return (fname, True, "")
    except Exception as e:
        return (fname, False, str(e))


# ======== Step 5: Run the processing in parallel ========

max_workers = os.cpu_count() or 4
print(f"Launching parallel processing with up to {max_workers} workers...\n")

errors = []
success_count = 0

with ProcessPoolExecutor(max_workers=max_workers) as executor:
    # Submit all frames to the pool
    future_to_fname = {
        executor.submit(process_single_frame, fname): fname
        for fname in all_files
    }

    # As each worker finishes, we can report progress:
    for future in as_completed(future_to_fname):
        fname = future_to_fname[future]
        ok, err = False, ""
        try:
            fname, ok, err = future.result()
        except Exception as exc:
            ok = False
            err = repr(exc)

        if ok:
            success_count += 1
            if success_count % 100 == 0:
                print(f"  ✓ Processed {success_count}/{len(all_files)} frames...")
        else:
            errors.append((fname, err))

print(f"\nFinished processing {success_count}/{len(all_files)} frames.")
if errors:
    print(f" {len(errors)} frames failed. Sample errors:")
    for e in errors[:5]:
        print(f"   • {e[0]} → {e[1]}")


