"""Assemble a directory of annotated frames into an animated GIF.

Input frames are the JPEG files written by ``main.py --save-frames``.
Requires ``pillow`` (see requirements.txt).

Usage (from the ``lab_2`` directory)::

    py src/make_gif.py results/frames_mona-lisa results/mona-lisa_sift.gif
"""

import argparse
import glob
import os

from PIL import Image


def frames_to_gif(frames_dir, out_path, fps=10, scale=0.5):
    """Save all frames from ``frames_dir`` as an animated GIF.

    :param frames_dir: directory with numbered JPEG frames
    :param out_path: output ``.gif`` path
    :param fps: GIF playback rate
    :param scale: linear size scale applied to the frames
    """
    paths = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not paths:
        raise FileNotFoundError(f"No .jpg frames found in {frames_dir}")
    frames = []
    for path in paths:
        image = Image.open(path)
        if scale != 1.0:
            size = (round(image.width * scale), round(image.height * scale))
            image = image.resize(size, Image.LANCZOS)
        frames.append(image.convert("P", palette=Image.ADAPTIVE))
    duration = round(1000 / fps)
    frames[0].save(out_path, save_all=True, append_images=frames[1:],
                   duration=duration, loop=0)
    size_kb = os.path.getsize(out_path) / 1024
    print(f"Saved: {out_path} ({len(frames)} frames, {size_kb:.0f} KiB)")


def main():
    parser = argparse.ArgumentParser(
        description="Lab 2: build an animated GIF from annotated frames")
    parser.add_argument("frames_dir", help="directory with saved frames")
    parser.add_argument("out_path", help="output .gif path")
    parser.add_argument("--fps", type=int, default=10,
                        help="GIF playback rate (default: 10)")
    parser.add_argument("--scale", type=float, default=0.5,
                        help="frame size scale (default: 0.5)")
    args = parser.parse_args()
    frames_to_gif(args.frames_dir, args.out_path, fps=args.fps,
                  scale=args.scale)


if __name__ == "__main__":
    main()
