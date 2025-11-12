import cv2
from pathlib import Path
import shutil
import subprocess

from detection import circle_in_target_zone, detect_green_circles
import shoot


VIDEO_PATH = Path("spin.mp4")
if not VIDEO_PATH.is_file():
    raise FileNotFoundError(f"Cannot find video file at {VIDEO_PATH.resolve()}")


def can_decode_video(source: Path) -> bool:
    """Return True if OpenCV can open and read at least one frame from source."""
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        cap.release()
        return False
    ret, _ = cap.read()
    cap.release()
    return ret


def transcode_video_for_opencv(source: Path) -> Path:
    """Use ffmpeg to transcode the input file to an OpenCV-friendly MP4."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg is required to transcode AV1 video but was not found.")

    target = source.with_name(f"{source.stem}_converted.mp4")
    if target.exists() and can_decode_video(target):
        return target

    print(f"Transcoding {source} to an OpenCV-compatible MP4...")
    base_cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(source),
        "-movflags",
        "+faststart",
        "-an",  # drop audio to avoid aac dependency
    ]
    encoder_variants = [
        ("libx264", base_cmd + ["-c:v", "libx264", "-pix_fmt", "yuv420p"]),
        ("mpeg4", base_cmd + ["-c:v", "mpeg4", "-qscale:v", "3", "-pix_fmt", "yuv420p"]),
        ("libxvid", base_cmd + ["-c:v", "libxvid", "-qscale:v", "4"]),
    ]

    last_error = None
    for encoder_name, cmd in encoder_variants:
        print(f"Attempting to transcode with encoder '{encoder_name}'...")
        try:
            subprocess.run(
                cmd + [str(target)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except subprocess.CalledProcessError as exc:
            last_error = exc
            target.unlink(missing_ok=True)
            continue

        if can_decode_video(target):
            return target

        target.unlink(missing_ok=True)

    error_details = ""
    if last_error and last_error.stderr:
        error_details = f"\nLast ffmpeg error:\n{last_error.stderr.decode(errors='ignore')}"
    raise RuntimeError(
        f"Failed to transcode {source} with the available encoders.{error_details}"
    )


usable_video = VIDEO_PATH if can_decode_video(VIDEO_PATH) else transcode_video_for_opencv(VIDEO_PATH)

cam = cv2.VideoCapture(str(usable_video))
if not cam.isOpened():
    raise RuntimeError(f"Unable to open video file {usable_video!r}")

# Get the default frame width and height
frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define the codec and create VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output.mp4', fourcc, 20.0, (frame_width, frame_height))


TARGET_RADIUS = min(frame_width, frame_height) // 7
TARGET_COLOR = (255, 0, 0)
TARGET_THICKNESS = 4
target_engaged = False
frame_center = (frame_width // 2, frame_height // 2)

while True:
    ret, frame = cam.read()
    if not ret:
        print(f"Finished processing {usable_video.name}")
        break

    annotated_frame, mask, detections = detect_green_circles(frame)
    cv2.circle(annotated_frame, frame_center, TARGET_RADIUS, TARGET_COLOR, TARGET_THICKNESS)

    target_hit = any(circle_in_target_zone(det, frame_center, TARGET_RADIUS) for det in detections)
    if target_hit and not target_engaged:
        shoot.shoot()
        target_engaged = True
    elif not target_hit:
        target_engaged = False

    out.write(annotated_frame)

    cv2.imshow('Green Circle Detection', annotated_frame)
    cv2.imshow('Green Mask', mask)

    # Press 'q' to exit the loop
    if cv2.waitKey(1) == ord('q'):
        break

# Release the capture and writer objects
cam.release()
out.release()
cv2.destroyAllWindows()
