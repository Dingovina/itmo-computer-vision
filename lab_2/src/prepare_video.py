"""Добавляет кадр-образец первым кадром видео (утилита ЛР2).

Трекер ожидает, что первый кадр видео является крупным планом
отслеживаемого объекта. Скрипт берёт снятое видео и отдельное фото-образец,
вписывает фото в размер кадра с сохранением пропорций (по центру чёрного
холста), пишет его нулевым кадром и копирует вслед за ним все кадры
исходного видео.

Запуск (из каталога ``lab_2``)::

    py src/prepare_video.py test-videos/reference.jpg test-videos/my_video.mp4 [-o OUTPUT]
"""

import argparse
import os

import cv2
import numpy as np


def fit_centered(image, width, height):
    """Вписывает ``image`` в чёрный холст ``width`` x ``height`` по центру.

    Масштаб ``min(width / W, height / H)`` — изображение целиком помещается
    без искажения пропорций, затем центрируется; остаток остаётся чёрным.
    """
    img_h, img_w = image.shape[:2]
    scale = min(width / img_w, height / img_h)
    new_size = (round(img_w * scale), round(img_h * scale))
    resized = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x = (width - new_size[0]) // 2
    y = (height - new_size[1]) // 2
    canvas[y:y + new_size[1], x:x + new_size[0]] = resized
    return canvas


def run(reference_path, video_path, output=None):
    """Копирует ``video_path``, добавляя ``reference_path`` нулевым кадром.

    :param reference_path: путь к кадру-образцу (крупный план объекта)
    :param video_path: путь к исходному видео
    :param output: путь выходного видео; по умолчанию — путь исходника с
        суффиксом ``_prepared`` перед расширением
    """
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)

    reference = cv2.imread(reference_path)
    if reference is None:
        capture.release()
        raise FileNotFoundError(f"Failed to read image: {reference_path}")

    canvas = fit_centered(reference, width, height)

    if output is None:
        root, ext = os.path.splitext(video_path)
        output = root + "_prepared" + ext

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output, fourcc, fps, (width, height))
    if not writer.isOpened():
        print(f"mp4v writer failed for {output}, falling back to MJPG/.avi")
        output = os.path.splitext(output)[0] + ".avi"
        writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"MJPG"),
                                 fps, (width, height))
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(f"Failed to create VideoWriter for: {output}")

    writer.write(canvas)
    copied = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        writer.write(frame)
        copied += 1

    capture.release()
    writer.release()
    print(f"Reference: {reference_path} "
          f"({reference.shape[1]}x{reference.shape[0]})")
    print(f"Source video: {video_path} ({width}x{height}, {fps:.2f} fps)")
    print(f"Source frames copied: {copied}")
    print(f"Output: {output} ({width}x{height}, {fps:.2f} fps, "
          f"{copied + 1} frames)")


def main():
    parser = argparse.ArgumentParser(
        description="Prepend a reference image as the first frame of a video")
    parser.add_argument("reference", help="path to the reference image")
    parser.add_argument("video", help="path to the source video")
    parser.add_argument("-o", "--output", default=None,
                        help="output video path (default: <video>_prepared.<ext>)")
    args = parser.parse_args()
    run(args.reference, args.video, args.output)


if __name__ == "__main__":
    main()
