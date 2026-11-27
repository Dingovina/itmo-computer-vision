"""CLI-точка входа ЛР2 (трекинг планарного объекта на видео).

Читает видео, первый кадр которого — крупный план объекта, трекает объект
по всему ролику (см. ``tracker.py``), рисует на каждом кадре спроецированный
четырёхугольник объекта с подписью и выводит статистику прогона.

Запуск (из каталога ``lab_2``)::

    py src/main.py test-videos/mona-lisa.avi
    py src/main.py test-videos/mona-lisa.avi --no-show \\
        --record results/mona-lisa.mp4 \\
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
    """Рисует на кадре (in place) четырёхугольник, подпись и строку статуса."""
    if result.tracked:
        pts = np.int32(result.corners)
        cv2.polylines(frame, [pts], isClosed=True, color=GREEN,
                      thickness=2, lineType=cv2.LINE_AA)
        # Подпись ставится чуть выше верхней стороны четырёхугольника
        # с прижимом внутрь кадра.
        x = int(np.min(pts[:, 0]))
        y = int(np.min(pts[:, 1]))
        text = f"{label} [{result.inliers}]"
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.6, 2)
        y = max(th + 6, y - 8)
        x = min(max(0, x), frame.shape[1] - tw - 1)
        cv2.putText(frame, text, (x, y), FONT, 0.6, GREEN, 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "LOST", (10, 30), FONT, 0.8, RED, 2, cv2.LINE_AA)
    # Строка статуса с по-кадровыми числами — удобна для скриншотов отчёта.
    status = (f"frame {frame_index}: {result.good_matches} good, "
              f"{result.inliers} inliers, {result.ms:.1f} ms")
    if result.via_lk:
        status += ", lk"
    cv2.putText(frame, status, (10, frame.shape[0] - 12), FONT, 0.5, WHITE,
                1, cv2.LINE_AA)


def open_writer(record_path, fps, size):
    """Открывает VideoWriter с фолбэком mp4v/.mp4 -> MJPG/.avi."""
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


def run(video_path, nfeatures=4000, ratio=0.8,
        min_inliers=8, reproj=4.0, usac=False, upscale=1.0, lk=False,
        out_dir="results", label="object",
        show=True, record=None, save_frames_dir=None, save_every=25):
    """Трекает объект на одном видео, рендерит результат и печатает статистику.

    :param video_path: путь к входному видео
    :param nfeatures: максимум ключевых точек на кадр
    :param ratio: порог критерия Лоу
    :param min_inliers: минимум инлайеров RANSAC для принятия детекции
    :param reproj: порог репроекции RANSAC, пиксели
    :param usac: оценивать гомографию через USAC/MAGSAC вместо RANSAC
    :param upscale: повторять неудачные кадры на увеличении Nx, напр. 2.0
        (1.0 = выключено)
    :param lk: переносить детекцию через неудачные кадры оптическим потоком
    :param out_dir: каталог для по-кадрового CSV
    :param label: текст подписи рядом с четырёхугольником
    :param show: показывать окно предпросмотра
    :param record: опциональный путь аннотированного выходного видео
    :param save_frames_dir: опциональный каталог для сохранения кадров
    :param save_every: сохранять каждый N-й кадр (и последний)
    """
    os.makedirs(out_dir, exist_ok=True)

    # fps/размер берём короткоживущим захватом (генератор переоткрывает файл,
    # поэтому чтение метаданных здесь не может испортить его декодирование).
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
    # Переключатели enhanced-режима включаются в имя CSV, чтобы повторный
    # запуск в другом режиме не перезаписывал чужую статистику молча.
    mode_tag = ""
    if usac or upscale != 1.0 or lk:
        mode_tag = f"-usac{int(usac)}-x{upscale:g}-lk{int(lk)}"
    stats_path = os.path.join(out_dir, f"stats_{stem}{mode_tag}.csv")

    tracked_frames = 0
    total_frames = 0  # кадры 1..N; кадр 0 — референс и не считается
    inliers_sum = 0
    ms_sum = 0.0
    last_frame = None
    last_index = -1

    tracker = ObjectTracker(nfeatures=nfeatures,
                            ratio=ratio, min_inliers=min_inliers,
                            reproj_thresh=reproj, usac=usac, upscale=upscale,
                            lk_fallback=lk)

    try:
        with open(stats_path, "w", newline="", encoding="utf-8") as stats_file:
            stats = csv.writer(stats_file)
            stats.writerow(["frame", "tracked", "good_matches", "inliers", "ms",
                            "lk"])
            try:
                for index, frame, result in track_video(video_path, tracker):
                    draw_result(frame, label, result, index)
                    last_frame, last_index = frame.copy(), index
                    stats.writerow([index, int(result.tracked),
                                    result.good_matches, result.inliers,
                                    f"{result.ms:.2f}", int(result.via_lk)])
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
    print(f"Tracker:        SIFT (nfeatures={nfeatures}, ratio={ratio}, "
          f"min_inliers={min_inliers}, reproj={reproj}, "
          f"usac={usac}, upscale={upscale}, lk={lk})")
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
    parser.add_argument("--lk", action="store_true",
                        help="carry detections through failed frames with "
                             "Lucas-Kanade optical flow")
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
    run(args.video, nfeatures=args.nfeatures,
        ratio=args.ratio, min_inliers=args.min_inliers, reproj=args.reproj,
        usac=args.usac, upscale=args.upscale, lk=args.lk,
        out_dir=args.out_dir, label=args.label, show=not args.no_show,
        record=args.record, save_frames_dir=args.save_frames,
        save_every=args.save_every)


if __name__ == "__main__":
    main()
