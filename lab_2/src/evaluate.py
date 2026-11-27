"""Batch evaluation: all test videos x both detectors.

Runs the tracker headlessly over every (video, detector) combination,
prints an aligned comparison table and saves:

- ``results/comparison.csv`` — one row per combination
- ``results/comparison.png`` — grouped bars: track percentage and
  mean processing time per frame

Usage (from the ``lab_2`` directory)::

    py src/evaluate.py
    py src/evaluate.py --usac --upscale 2.0 --tag _enhanced
"""

import argparse
import csv
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tracker import ObjectTracker, track_video

VIDEOS = [
    "test-videos/mona-lisa.avi",
    "test-videos/mona-lisa-blur.avi",
    "test-videos/mona-lisa-blur-extra-credit.avi",
]
DETECTORS = ["sift", "orb"]


def evaluate_video(video_path, detector, **params):
    """Run the tracker on one video, return aggregate stats (frames 1..N).

    Frame 0 is the reference model by construction and is excluded from
    the aggregates.
    """
    tracker = ObjectTracker(detector=detector, **params)
    tracked = total = 0
    inliers_sum = 0
    ms_sum = 0.0
    for index, _frame, result in track_video(video_path, tracker):
        if index == 0:
            continue
        total += 1
        tracked += int(result.tracked)
        if result.tracked:
            inliers_sum += result.inliers
        ms_sum += result.ms
    return {
        "video": os.path.splitext(os.path.basename(video_path))[0],
        "detector": detector,
        "frames": total,
        "tracked": tracked,
        "track_pct": 100.0 * tracked / total if total else 0.0,
        "mean_inliers": inliers_sum / tracked if tracked else 0.0,
        "mean_ms": ms_sum / total if total else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Lab 2: batch comparison of videos x detectors")
    parser.add_argument("--usac", action="store_true",
                        help="estimate homography with USAC/MAGSAC")
    parser.add_argument("--upscale", type=float, default=1.0,
                        help="retry failed frames at Nx zoom, e.g. 2.0")
    parser.add_argument("--tag", default="",
                        help="suffix for output file names, e.g. _enhanced")
    args = parser.parse_args()

    params = {"usac": args.usac, "upscale": args.upscale}
    os.makedirs("results", exist_ok=True)
    rows = []
    for video in VIDEOS:
        for detector in DETECTORS:
            row = evaluate_video(video, detector, **params)
            rows.append(row)
            print(f"{row['video']:<32} {row['detector']:<5} "
                  f"tracked {row['tracked']}/{row['frames']} "
                  f"({row['track_pct']:5.1f}%)  "
                  f"inliers {row['mean_inliers']:5.1f}  "
                  f"{row['mean_ms']:6.1f} ms/frame")

    csv_path = os.path.join("results", f"comparison{args.tag}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {csv_path}")

    chart_path = os.path.join("results", f"comparison{args.tag}.png")
    short_names = {
        "simple_track": "simple_track\n(sample)",
        "mona-lisa": "mona-lisa",
        "mona-lisa-blur": "mona-lisa\n-blur",
        "mona-lisa-blur-extra-credit": "mona-lisa-blur\n-extra-credit",
    }
    labels = [short_names.get(r["video"], r["video"]) for r in rows[::2]]
    x = range(len(labels))
    width = 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"sift": "tab:blue", "orb": "tab:orange"}
    for i, detector in enumerate(DETECTORS):
        subset = rows[i::2]
        ax1.bar([xi + (i - 0.5) * width for xi in x],
                [r["track_pct"] for r in subset],
                width, label=detector.upper(), color=colors[detector])
        ax2.bar([xi + (i - 0.5) * width for xi in x],
                [r["mean_ms"] for r in subset],
                width, label=detector.upper(), color=colors[detector])
    ax1.set_xticks(list(x), labels)
    ax1.set_ylabel("Tracked frames, %")
    ax1.set_title("Share of frames with the object tracked")
    ax1.legend()
    ax2.set_xticks(list(x), labels)
    ax2.set_ylabel("ms / frame")
    ax2.set_title("Mean processing time per frame")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(chart_path, dpi=150)
    print(f"Saved: {chart_path}")


if __name__ == "__main__":
    main()
