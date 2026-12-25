"""Two small videos whose frames show their own number, to check which frame a reader really got.

``tests/data/numbered.ts`` has B-frames. When OpenCV is told to go to a frame before its second
keyframe, it lands on that keyframe instead and, for frames 0 and 1, reports the position it was
asked for. ``tests/data/numbered.mp4`` holds the same frames and has no such problem.

Run this file to make them again (needs ffmpeg with libx264).
"""

import subprocess
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
FRAMES = 80
SECOND_KEYFRAME = 16  # as OpenCV sees it in numbered.ts


def draw(number: int) -> np.ndarray:
    """Return a 64x64 gray image showing the bits of ``number`` as white blocks."""
    image = np.zeros((64, 64), np.uint8)
    for bit in range(8):
        if number >> bit & 1:
            y, x = 32 * (bit // 4), 16 * (bit % 4)
            image[y : y + 32, x : x + 16] = 255
    return image


def number_in(image: np.ndarray) -> int:
    """Return the number a frame shows."""
    return sum(1 << bit for bit in range(8) if image[32 * (bit // 4) + 16, 16 * (bit % 4) + 8].mean() > 127)


if __name__ == "__main__":
    for suffix in ("ts", "mp4"):
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "64x64", "-r", "10",
             "-i", "-", "-c:v", "libx264", "-g", "20", "-pix_fmt", "yuv420p", str(DATA / f"numbered.{suffix}")],
            input=b"".join(draw(i).tobytes() for i in range(FRAMES)), check=True,
        )
