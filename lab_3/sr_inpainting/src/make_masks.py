"""Бинарные маски SR-inpainting в разрешении входного изображения.

Три варианта по заданию:
 - full — все единицы (восстанавливается всё изображение);
 - none — все нули (ничего не восстанавливается; санити-чек сэмплинга);
 - combo — комбинированная: половина кадра + круг; проверяет, что модель
   меняет только область под маской.

Маски строятся на сетке LR (128x128) и применяются и к латентам сэмплинга,
и (с апскейлом nearest 4x) к пиксельной склейке.
"""

from __future__ import annotations

import numpy as np

MASK_VARIANTS = ("full", "none", "combo")


def build_mask(variant: str, size: int, seed: int = 0) -> np.ndarray:
    """Бинарная маска [size, size] {0,1}; 1 — область восстановления."""
    if variant == "full":
        return np.ones((size, size), dtype=np.uint8)
    if variant == "none":
        return np.zeros((size, size), dtype=np.uint8)
    if variant == "combo":
        rng = np.random.default_rng(seed)
        mask = np.zeros((size, size), dtype=np.uint8)
        # левая вертикальная половина
        mask[:, : size // 2] = 1
        # плюс случайный круг в правой половине
        cy, cx = rng.integers(size // 4, 3 * size // 4, size=2)
        radius = int(size * rng.uniform(0.12, 0.2))
        yy, xx = np.ogrid[:size, :size]
        mask[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius**2] = 1
        return mask
    raise ValueError(f"неизвестный вариант маски: {variant}")
