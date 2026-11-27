"""Батч-оценка: тестовые видео × конфигурации трекинга.

Один и тот же SIFT-пайплайн оценивается в трёх конфигурациях:

- ``base``        — простая ре-детекция по кадрам, классический RANSAC;
- ``enhanced``    — гомография через USAC/MAGSAC + апскейл-повтор ×2;
- ``enhanced+lk`` — enhanced плюс перенос детекции через неудачные кадры
  оптическим потоком Лукаса–Канаде.

Печатает выровненную таблицу и сохраняет ``results/comparison.csv``
и групповой график ``results/comparison.png`` (доля трекающихся кадров
и время на кадр по конфигурациям).

Запуск (из каталога ``lab_2``)::

    py src/evaluate.py
"""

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
CONFIGS = [
    ("base", {}),
    ("enhanced", {"usac": True, "upscale": 2.0}),
    ("enhanced+lk", {"usac": True, "upscale": 2.0, "lk_fallback": True}),
]
COLORS = ["tab:blue", "tab:orange", "tab:green"]


def evaluate_video(video_path, **params):
    """Прогоняет трекер по одному видео, возвращает агрегаты (кадры 1..N).

    Кадр 0 по построению является референсной моделью и в агрегаты не
    входит.
    """
    tracker = ObjectTracker(**params)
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
        "frames": total,
        "tracked": tracked,
        "track_pct": 100.0 * tracked / total if total else 0.0,
        "mean_inliers": inliers_sum / tracked if tracked else 0.0,
        "mean_ms": ms_sum / total if total else 0.0,
    }


def main():
    os.makedirs("results", exist_ok=True)
    rows = []
    for video in VIDEOS:
        for config_name, params in CONFIGS:
            row = evaluate_video(video, **params)
            row["config"] = config_name
            rows.append(row)
            print(f"{row['video']:<32} {row['config']:<12} "
                  f"tracked {row['tracked']}/{row['frames']} "
                  f"({row['track_pct']:5.1f}%)  "
                  f"inliers {row['mean_inliers']:5.1f}  "
                  f"{row['mean_ms']:6.1f} ms/frame")

    csv_path = os.path.join("results", "comparison.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["video", "config", "frames", "tracked",
                           "track_pct", "mean_inliers", "mean_ms"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {csv_path}")

    chart_path = os.path.join("results", "comparison.png")
    short_names = {
        "mona-lisa": "mona-lisa",
        "mona-lisa-blur": "mona-lisa\n-blur",
        "mona-lisa-blur-extra-credit": "mona-lisa-blur\n-extra-credit",
    }
    labels = [short_names.get(r["video"], r["video"]) for r in rows[::3]]
    x = range(len(labels))
    width = 0.25
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for i, (config_name, _) in enumerate(CONFIGS):
        subset = rows[i::3]
        ax1.bar([xi + (i - 1) * width for xi in x],
                [r["track_pct"] for r in subset],
                width, label=config_name, color=COLORS[i])
        ax2.bar([xi + (i - 1) * width for xi in x],
                [r["mean_ms"] for r in subset],
                width, label=config_name, color=COLORS[i])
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
