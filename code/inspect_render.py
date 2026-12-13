"""Extract exact source-frame timestamps or inspect every frame in a served interval."""

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from creative_evidence import resolve_ffmpeg, sha256_file


def inspect_video(asset, start_ms, end_ms, output, width=128):
    """Write a contact sheet and return JSON metadata for the source frames."""
    executable = resolve_ffmpeg()
    if not executable:
        raise SystemExit("Set ORCHESTRATE_FFMPEG or install FFmpeg on PATH.")
    if end_ms <= start_ms:
        raise ValueError("The review interval must be positive.")
    with TemporaryDirectory() as scratch:
        pattern = str(Path(scratch) / "frame-%05d.png")
        result = subprocess.run([
            executable, "-hide_banner", "-loglevel", "info", "-copyts", "-i", str(asset),
            "-vf", f"trim=start={max(0, start_ms - 1000) / 1000}:end={end_ms / 1000},"
            f"showinfo,scale={width}:-2",
            "-an", "-fps_mode", "passthrough", pattern,
        ], check=True, capture_output=True, text=True, timeout=90)
        files = sorted(Path(scratch).glob("frame-*.png"))
        times = [round(1000 * float(s), 3) for s in re.findall(r"pts_time:([\d.]+)", result.stderr)]
        if len(files) != len(times) or not files:
            raise RuntimeError("Contact sheet frames do not match the decoder timestamps.")
        # If the placement starts between source frames, include the frame
        # already on screen at the left edge of the placement.
        first = max((i for i, stamp in enumerate(times) if stamp <= start_ms), default=0)
        files, times = files[first:], times[first:]
        with Image.open(files[0]) as image:
            w, h = image.size
        cols = min(12, len(files))
        rows = (len(files) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * w, rows * (h + 13)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (file, stamp) in enumerate(zip(files, times)):
            x, y = i % cols * w, i // cols * (h + 13)
            with Image.open(file) as frame:
                sheet.paste(frame, (x, y))
            draw.text((x, y + h), f"{stamp:g}", fill="black")
        sheet.save(output)
    return {"asset_sha256": sha256_file(asset), "reviewed_window_ms": [start_ms, end_ms],
            "decoded_frame_count": len(times), "first_frame_ms": times[0], "last_frame_ms": times[-1],
            "frame_timestamps_ms": times}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("start_ms", type=int)
    parser.add_argument("end_ms", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=128)
    args = parser.parse_args()
    print(json.dumps(inspect_video(args.asset, args.start_ms, args.end_ms, args.output, args.width)))
