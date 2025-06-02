import cv2
import os
import glob
from datetime import datetime
from tqdm import tqdm
import argparse

def create_timelapse(
    input_dir="timelapse_images",
    output_file="timelapse_video.mp4",
    fps=10,
    resize_width=None,
    resize_height=None,
    sort_by_time=True,
    codec='mp4v',  # 'avc1' for H.264, or 'mp4v' more broadly compatible
    speedup_factor=1
):
    # Collect and sort all .png files
    image_files = sorted(
        glob.glob(os.path.join(input_dir, "*.png")),
        key=os.path.getmtime if sort_by_time else None
    )

    if not image_files:
        print("No image files found in", input_dir)
        return

    # Read first image to get size
    first_frame = cv2.imread(image_files[0])
    if first_frame is None:
        raise ValueError("Failed to read the first image.")

    # Resize dimensions
    if resize_width and resize_height:
        frame_size = (resize_width, resize_height)
    else:
        frame_size = (first_frame.shape[1], first_frame.shape[0])  # (width, height)

    # Adjust fps based on speedup factor
    adjusted_fps = fps * speedup_factor

    # Define codec and output
    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(output_file, fourcc, adjusted_fps, frame_size)

    print(f"Writing video to {output_file} at {adjusted_fps} FPS...")

    for file in tqdm(image_files):
        frame = cv2.imread(file)

        if frame is None:
            print(f"Warning: Could not read {file}")
            continue

        if (frame.shape[1], frame.shape[0]) != frame_size:
            frame = cv2.resize(frame, frame_size)

        out.write(frame)

    out.release()
    print("Video creation complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a timelapse video from captured PNG images.")
    parser.add_argument("--input_dir", default="timelapse_images", help="Directory containing PNG images")
    parser.add_argument("--output_file", default="timelapse_video.mp4", help="Output video filename")
    parser.add_argument("--fps", type=int, default=10, help="Frames per second in output video")
    parser.add_argument("--resize_width", type=int, help="Resize width (optional)")
    parser.add_argument("--resize_height", type=int, help="Resize height (optional)")
    parser.add_argument("--codec", default="mp4v", help="FourCC video codec (e.g., mp4v, avc1)")
    parser.add_argument("--speedup", type=int, default=1, help="Speed-up factor for faster playback")

    args = parser.parse_args()

    create_timelapse(
        input_dir=args.input_dir,
        output_file=args.output_file,
        fps=args.fps,
        resize_width=args.resize_width,
        resize_height=args.resize_height,
        codec=args.codec,
        speedup_factor=args.speedup
    )
