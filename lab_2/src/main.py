"""CLI entry point for lab 2 (planar object tracking on video).

Reads a video whose first frame is a close-up of the object, tracks the
object across the video (see ``tracker.py``), draws the projected object
quadrilateral with a label on every frame and reports per-run statistics.

Usage (from the ``lab_2`` directory)::

    py src/main.py test-videos/mona-lisa.avi --detector sift
    py src/main.py test-videos/mona-lisa.avi --no-show \\
        --record results/mona-lisa_sift.mp4 \\
        --save-frames results/frames_mona-lisa --save-every 25
"""

import argparse
import csv
import os

import cv2
import numpy as np

from tracker import ObjectTracker, track_video

GREEN = (0, 255, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_result(frame, label, result, frame_index):
    """Draw the tracked quadrilateral, its label and a status line, in place."""
    if result.tracked:
        pts = np.int32(result.corners)
        cv2.polylines(frame, [pts], isClosed=True, color=GREEN,
                      thickness=2, lineType=cv2.LINE_AA)
        # Label sits just above the top edge of the quadrilateral, clamped
        # into the frame.
        x = int(np.min(pts[:, 0]))
        y = int(np.min(pts[:, 1]))
        text = f"{label} [{result.inliers}]"
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.6, 2)
        y = max(th + 6, y - 8)
        x = min(max(0, x), frame.shape[1] - tw - 1)
        cv2.putText(frame, text, (x, y), FONT, 0.6, GREEN, 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "LOST", (10, 30), FONT, 0.8, RED, 2, cv2.LINE_AA)
    # Status line with per-frame numbers, handy for report screenshots.
    status = (f"frame {frame_index}: {result.good_matches} good, "
              f"{result.inliers} inliers, {result.ms:.1f} ms")
    cv2.putText(frame, status, (10, frame.shape[0] - 12), FONT, 0.5, WHITE,
                1, cv2.LINE_AA)


def open_writer(record_path, fps, size):
    """Open a VideoWriter, falling back from mp4v/.mp4 to MJPG/.avi."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    path = record_path
    writer = cv2.VideoWriter(path, fourcc, fps, size)
    if not writer.isOpened() and path.lower().endswith(".mp4"):
        path = os.path.splitext(path)[0] + ".avi"
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"),
                                 fps, size)
        if writer.isOpened():
            print(f"mp4v writer unavailable, falling back to MJPG: {path}")
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter for {record_path}")
    return writer, path


def run(video_path, detector="sift", nfeatures=4000, ratio=0.8,
        min_inliers=8, reproj=4.0, usac=False, upscale=1.0,
        out_dir="results", label="object",
        show=True, record=None, save_frames_dir=None, save_every=25):
    """Track the object on one video, render results and print statistics.

    :param video_path: path to the input video
    :param detector: "sift" or "orb"
    :param nfeatures: max keypoints per frame
    :param ratio: Lowe ratio-test threshold
    :param min_inliers: minimum RANSAC inliers to accept a detection
    :param reproj: RANSAC reprojection threshold, pixels
    :param usac: estimate the homography with USAC/MAGSAC instead of RANSAC
    :param upscale: retry failed frames at Nx zoom, e.g. 2.0 (1.0 = off)
    :param out_dir: directory for the per-frame stats CSV
    :param label: text label drawn next to the tracked quadrilateral
    :param show: show a live preview window
    :param record: optional path of the annotated output video
    :param save_frames_dir: optional directory to save annotated frames into
    :param save_every: save every N-th frame (and the last one)
    """
    os.makedirs(out_dir, exist_ok=True)

    # Probe fps/size with a short-lived capture (the generator re-opens the
    # file, so metadata read here cannot corrupt its decoding state).
    probe = cv2.VideoCapture(video_path)
    if not probe.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = probe.get(cv2.CAP_PROP_FPS) or 30.0
    size = (int(probe.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    probe.release()

    writer = None
    if record:
        writer, record_path = open_writer(record, fps, size)

    if save_frames_dir:
        os.makedirs(save_frames_dir, exist_ok=True)

    stem = os.path.splitext(os.path.basename(video_path))[0]
    # Include the enhanced-mode switches in the CSV name so that re-running
    # in a different mode never silently overwrites another mode's stats.
    mode_tag = ""
    if usac or upscale != 1.0:
        mode_tag = f"-usac{int(usac)}-x{upscale:g}"
    stats_path = os.path.join(out_dir, f"stats_{stem}_{detector}{mode_tag}.csv")

    tracked_frames = 0
    total_frames = 0  # frames 1..N; frame 0 is the reference, not counted
    inliers_sum = 0
    ms_sum = 0.0
    last_frame = None
    last_index = -1

    tracker = ObjectTracker(detector=detector, nfeatures=nfeatures,
                            ratio=ratio, min_inliers=min_inliers,
                            reproj_thresh=reproj, usac=usac, upscale=upscale)

    try:
        with open(stats_path, "w", newline="", encoding="utf-8") as stats_file:
            stats = csv.writer(stats_file)
            stats.writerow(["frame", "tracked", "good_matches", "inliers", "ms"])
            try:
                for index, frame, result in track_video(video_path, tracker):
                    draw_result(frame, label, result, index)
                    last_frame, last_index = frame.copy(), index
                    stats.writerow([index, int(result.tracked),
                                    result.good_matches, result.inliers,
                                    f"{result.ms:.2f}"])
                    if writer is not None:
                        writer.write(frame)
                    if save_frames_dir and index % save_every == 0:
                        frame_path = os.path.join(
                            save_frames_dir, f"{index:04d}.jpg")
                        cv2.imwrite(frame_path, frame)
                    if index > 0:
                        total_frames += 1
                        tracked_frames += int(result.tracked)
                        if result.tracked:
                            inliers_sum += result.inliers
                        ms_sum += result.ms
                    if show:
                        cv2.imshow("tracking (q to quit)", frame)
                        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                            print("Interrupted by user")
                            break
            finally:
                if show:
                    cv2.destroyAllWindows()
    finally:
        if writer is not None:
            writer.release()

    if save_frames_dir and last_frame is not None:
        frame_path = os.path.join(save_frames_dir, f"{last_index:04d}.jpg")
        cv2.imwrite(frame_path, last_frame)

    ref_keypoints = len(tracker.ref_kp) if tracker.ref_kp is not None else 0
    print(f"Video:          {video_path} ({size[0]}x{size[1]} @ {fps:.1f} fps)")
    print(f"Detector:       {detector} (nfeatures={nfeatures}, ratio={ratio}, "
          f"min_inliers={min_inliers}, reproj={reproj}, "
          f"usac={usac}, upscale={upscale})")
    print(f"Reference kps:  {ref_keypoints}")
    pct = 100.0 * tracked_frames / total_frames if total_frames else 0.0
    print(f"Tracked:        {tracked_frames}/{total_frames} ({pct:.1f}%)")
    if tracked_frames:
        print(f"Mean inliers:   {inliers_sum / tracked_frames:.1f}")
    if total_frames:
        print(f"Mean ms/frame:  {ms_sum / total_frames:.1f}")
    print(f"Stats CSV:      {stats_path}")
    if writer is not None:
        print(f"Recorded video: {record_path}")
    if save_frames_dir:
        print(f"Frames saved:   {save_frames_dir}")
    return tracked_frames, total_frames


def main():
    parser = argparse.ArgumentParser(
        description="Lab 2: keypoint-based planar object tracking")
    parser.add_argument("video", help="path to the input video")
    parser.add_argument("-d", "--detector", choices=["sift", "orb"],
                        default="sift", help="keypoint detector (default: sift)")
    parser.add_argument("--nfeatures", type=int, default=4000,
                        help="max keypoints per frame")
    parser.add_argument("--ratio", type=float, default=0.8,
                        help="Lowe ratio-test threshold")
    parser.add_argument("--min-inliers", type=int, default=8,
                        help="minimum RANSAC inliers to accept a detection")
    parser.add_argument("--reproj", type=float, default=4.0,
                        help="RANSAC reprojection threshold, px")
    parser.add_argument("--usac", action="store_true",
                        help="estimate homography with USAC/MAGSAC "
                             "instead of classic RANSAC")
    parser.add_argument("--upscale", type=float, default=1.0,
                        help="retry failed frames at Nx zoom, e.g. 2.0 "
                             "(default: 1.0 = off)")
    parser.add_argument("-o", "--out-dir", default="results",
                        help="directory for the stats CSV")
    parser.add_argument("--label", default="object",
                        help="label drawn next to the tracked quadrilateral")
    parser.add_argument("--no-show", action="store_true",
                        help="disable the live preview window")
    parser.add_argument("--record", metavar="PATH",
                        help="save the annotated video to PATH")
    parser.add_argument("--save-frames", metavar="DIR",
                        help="save annotated frames to DIR")
    parser.add_argument("--save-every", type=int, default=25,
                        help="save every N-th frame (default: 25)")
    args = parser.parse_args()
    run(args.video, detector=args.detector, nfeatures=args.nfeatures,
        ratio=args.ratio, min_inliers=args.min_inliers, reproj=args.reproj,
        usac=args.usac, upscale=args.upscale,
        out_dir=args.out_dir, label=args.label, show=not args.no_show,
        record=args.record, save_frames_dir=args.save_frames,
        save_every=args.save_every)


if __name__ == "__main__":
    main()
