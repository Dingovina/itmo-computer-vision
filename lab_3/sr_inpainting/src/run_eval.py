"""Оценка SR-inpainting: деградации x варианты маски x изображения.

Матрица эксперимента:
 - деградации LR: bicubic X4 (официальный DIV2K), unknown X4 (официальный
   DIV2K), realesrgan (синтетическая, см. degradations.py);
 - маски: full (всё изображение), none (ничего, санити), combo (фрагмент);
 - для сравнения добавляется базовый метод «bicubic» (апскейл без модели).

Метрики (pyiqa), выход SR/склейка 512x512 против HR-кропа 512x512:
 PSNR, LPIPS (full-reference) и CLIP-IQA (no-reference, выше — лучше).
 Для combo дополнительно метрики внутри маски (bbox области восстановления).

Артефакты: results/<deg>/<image>_<mask>.png, сетки сравнения grid_<deg>.png,
metrics.csv (по запускам), summary.csv (средние по деградациям и вариантам).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from degradations import HR_SIZE, LR_SIZE, center_pair, realesrgan_style
from make_masks import MASK_VARIANTS, build_mask
from masked_upscale import load_pipe, masked_upscale

DEGRADATIONS = ("bicubic", "unknown", "realesrgan")
BASELINE = "bicubic"  # псевдо-метод: чистый бикубический апскейл без модели


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SR-inpainting: деградации, маски, метрики")
    parser.add_argument("--hr-dir", required=True, help="DIV2K_valid_HR")
    parser.add_argument("--lr-bicubic-dir", required=True, help="DIV2K_valid_LR_bicubic_X4")
    parser.add_argument("--lr-unknown-dir", required=True, help="DIV2K_valid_LR_unknown_X4")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--n-images", type=int, default=8)
    parser.add_argument("--steps", type=int, default=30, help="шаги диффузии")
    parser.add_argument("--noise-level", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true", help="1 изображение, 4 шага")
    return parser.parse_args()


def load_lr(lr_dir: Path, stem: str) -> Image.Image | None:
    """Файл LR по стему HR (DIV2K: 0801.png -> 0801x4.png / 0801x4U.png)."""
    for candidate in sorted(lr_dir.iterdir()):
        if candidate.stem.startswith(stem) and candidate.suffix.lower() in {".png", ".jpg"}:
            return Image.open(candidate).convert("RGB")
    return None


def crop_center_lr(lr: Image.Image) -> Image.Image:
    """Центральный кроп официального LR до LR_SIZE (выровнен с HR-кропом 4x)."""
    left, top = (lr.width - LR_SIZE) // 2, (lr.height - LR_SIZE) // 2
    return lr.crop((left, top, left + LR_SIZE, top + LR_SIZE))


def to_tensor(pil: Image.Image, device: str) -> torch.Tensor:
    array = np.asarray(pil).astype(np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)[None].to(device)


def mask_bbox_512(mask_lr: np.ndarray) -> tuple[int, int, int, int]:
    """bbox маски в координатах 512 (маска LR nearest x4)."""
    ys, xs = np.where(mask_lr > 0)
    if ys.size == 0:
        return (0, 0, HR_SIZE, HR_SIZE)
    return (
        int(xs.min()) * 4, int(ys.min()) * 4,
        (int(xs.max()) + 1) * 4, (int(ys.max()) + 1) * 4,
    )


def make_grid(rows: list[dict], path: Path) -> None:
    """Сетка сравнения: столбцы LR|bicubic|full|none|combo|HR, строка = изображение."""
    columns = ["lr", "bicubic", "full", "none", "combo", "hr"]
    tile = HR_SIZE // 2
    height = tile // 4 + 14
    sheet = Image.new("RGB", (len(columns) * tile, len(rows) * height), "white")
    from PIL import ImageDraw

    draw = ImageDraw.Draw(sheet)
    for r, row in enumerate(rows):
        for c, col in enumerate(columns):
            image = row[col]
            if col == "lr":
                image = image.resize((tile, tile), Image.NEAREST)
            else:
                image = image.resize((tile, tile), Image.BILINEAR)
            sheet.paste(image, (c * tile, r * height))
        draw.text((2, r * height + tile // 4 + 1), row["name"], fill="black")
    sheet.save(path)


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.n_images, args.steps = 1, 4
        print("SMOKE-режим: 1 изображение, 4 шага")

    hr_dir = Path(args.hr_dir)
    images = sorted(p for p in hr_dir.iterdir()
                    if p.suffix.lower() in {".png", ".jpg"})[: args.n_images]
    if not images:
        raise FileNotFoundError(f"нет изображений в {hr_dir}")

    print(f"Загружаю модель (device={args.device})...")
    pipe = load_pipe(args.device)
    import pyiqa

    metric_psnr = pyiqa.create_metric("psnr", device=args.device)
    metric_lpips = pyiqa.create_metric("lpips", device=args.device, test_mode=True)
    metric_clipiqa = pyiqa.create_metric("clipiqa", device=args.device)

    def scores(dist: Image.Image, ref: Image.Image) -> tuple[float, float, float]:
        d, r = to_tensor(dist, args.device), to_tensor(ref, args.device)
        return (float(metric_psnr(d, r)), float(metric_lpips(d, r)),
                float(metric_clipiqa(d)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for deg in DEGRADATIONS:
        deg_dir = out_dir / deg
        deg_dir.mkdir(parents=True, exist_ok=True)
        grid_rows: list[dict] = []

        for image_path in images:
            stem = image_path.stem
            hr_crop, _ = center_pair(Image.open(image_path).convert("RGB"))

            lr = None
            if deg == "realesrgan":
                lr = realesrgan_style(hr_crop, seed=int(stem))
            else:
                lr_dir = Path(args.lr_bicubic_dir if deg == "bicubic" else args.lr_unknown_dir)
                lr_found = load_lr(lr_dir, stem)
                lr = crop_center_lr(lr_found) if lr_found else None
            if lr is None:
                print(f"  пропускаю {stem}: нет LR для {deg}")
                continue

            bicubic_up = lr.resize((HR_SIZE, HR_SIZE), Image.BICUBIC)
            base = scores(bicubic_up, hr_crop)
            rows.append({"degradation": deg, "image": stem, "variant": BASELINE,
                         "psnr": base[0], "lpips": base[1], "clipiqa": base[2],
                         "psnr_in_mask": "", "lpips_in_mask": "", "clipiqa_in_mask": ""})
            bicubic_up.save(deg_dir / f"{stem}_bicubic.png")
            grid_row = {"name": f"{stem} ({deg})", "lr": lr, "hr": hr_crop,
                        "bicubic": bicubic_up}

            for mask_name in MASK_VARIANTS:
                mask = build_mask(mask_name, LR_SIZE, seed=int(stem))
                mask_tensor = torch.from_numpy(mask)[None, None].float()
                output = masked_upscale(
                    pipe, lr, mask_tensor,
                    num_inference_steps=args.steps,
                    noise_level=args.noise_level,
                    seed=int(stem),
                )
                output.save(deg_dir / f"{stem}_{mask_name}.png")
                grid_row[mask_name] = output
                full = scores(output, hr_crop)
                in_mask: tuple[float, float, float] | list[str] = ["", "", ""]
                if mask.any() and mask_name == "combo":
                    box = mask_bbox_512(mask)
                    in_mask = scores(output.crop(box), hr_crop.crop(box))
                rows.append({"degradation": deg, "image": stem, "variant": mask_name,
                             "psnr": full[0], "lpips": full[1], "clipiqa": full[2],
                             "psnr_in_mask": in_mask[0], "lpips_in_mask": in_mask[1],
                             "clipiqa_in_mask": in_mask[2]})
                print(f"[{deg}/{stem}/{mask_name}] PSNR {full[0]:.2f} "
                      f"LPIPS {full[1]:.3f} CLIP-IQA {full[2]:.3f}")

            grid_rows.append(grid_row)

        make_grid(grid_rows, out_dir / f"grid_{deg}.png")

    fieldnames = ["degradation", "image", "variant", "psnr", "lpips", "clipiqa",
                  "psnr_in_mask", "lpips_in_mask", "clipiqa_in_mask"]
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["degradation"], row["variant"]), []).append(row)
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["degradation", "variant", "n", "psnr", "lpips", "clipiqa",
                         "psnr_in_mask", "lpips_in_mask", "clipiqa_in_mask"])
        for (deg, variant), group in sorted(grouped.items()):
            def mean(key: str) -> str:
                values = [g[key] for g in group if g[key] != ""]
                return f"{np.mean(values):.4f}" if values else ""
            writer.writerow([deg, variant, len(group), mean("psnr"), mean("lpips"),
                             mean("clipiqa"), mean("psnr_in_mask"),
                             mean("lpips_in_mask"), mean("clipiqa_in_mask")])

    print(f"\nГотово: {len(rows)} запусков; результаты в {out_dir}")


if __name__ == "__main__":
    main()
