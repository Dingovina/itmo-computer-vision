"""Генерация низкокачественных входов (деградаций) для тестирования SR.

Источники LR-изображений:
 - DIV2K valid LR bicubic X4 и LR unknown X4 — официальные выгрузки
   (считаются готовыми, модуль их не синтезирует);
 - «realesrgan» — упрощённая синтетическая деградация в духе пайплайна
   Real-ESRGAN (случаи: расфокус, анизотропный blur, даунсемпл, шум, JPEG),
   детерминированная по seed для воспроизводимости.

Все LR-изображения приводятся к фикс. размеру (по умолчанию 128x128):
выход диффузионной модели — 4x SR из 128 в 512, и HR-референс
(центральный кроп 512x512) выровнен с LR-кропом по коэффициенту 4.
"""

from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageFilter

LR_SIZE = 128
HR_SIZE = 512


def center_pair(hr: Image.Image, hr_size: int = HR_SIZE, lr_size: int = LR_SIZE) -> tuple[Image.Image, Image.Image]:
    """Выровненная пара: центральный кроп HR (hr_size) и его LR-версия (lr_size)."""
    left = (hr.width - hr_size) // 2
    top = (hr.height - hr_size) // 2
    hr_crop = hr.crop((left, top, left + hr_size, top + hr_size))
    lr_crop = hr_crop.resize((lr_size, lr_size), Image.BICUBIC)
    return hr_crop, lr_crop


def lr_from_hr(hr_crop: Image.Image, lr_size: int = LR_SIZE) -> Image.Image:
    """Бикубический X4-даунсемпл HR-кропа (базовая деградация bicubic)."""
    return hr_crop.resize((lr_size, lr_size), Image.BICUBIC)


def _gaussian_blur(image: Image.Image, sigma: float) -> Image.Image:
    if sigma < 0.05:
        return image
    return image.filter(ImageFilter.GaussianBlur(sigma))


def realesrgan_style(hr_crop: Image.Image, seed: int, lr_size: int = LR_SIZE) -> Image.Image:
    """Синтетическая Real-ESRGAN-подобная деградация первого порядка.

    Упрощение относительно оригинального пайплайна Real-ESRGAN: одна итерация
    blur -> даунсемпл -> шум -> JPEG (без второй ступени и синус-сжатия),
    но состав искажений тот же: расфокус + низкое разрешение + шум + артефакты
    сжатия. Детерминирована по seed (одинаковый результат на разных машинах).
    """
    rng = random.Random(seed)
    image = hr_crop

    # 1) расфокус: изотропный или анизотропный
    if rng.random() < 0.8:
        sigma = rng.uniform(0.2, 3.0)
        if rng.random() < 0.3:  # анизотропный имитируем двумя разными blur по осям
            image = image.filter(ImageFilter.GaussianBlur(sigma))
            image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 3.0)))
        else:
            image = _gaussian_blur(image, sigma)

    # 2) случайный даунсемпл (сильнее, чем просто X4, с произвольным интерполятором)
    scale = rng.uniform(1.5, 4.0)
    size = max(24, int(hr_crop.width / scale))
    resample = rng.choice([Image.BICUBIC, Image.BILINEAR, Image.BOX])
    image = image.resize((size, size), resample)

    # 3) сенсорный шум
    if rng.random() < 0.7:
        arr = np.asarray(image).astype(np.float32)
        sigma_noise = rng.uniform(1.0, 20.0)
        noise = np.random.default_rng(seed).normal(0.0, sigma_noise, arr.shape)
        image = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))

    # 4) JPEG-артефакты
    if rng.random() < 0.9:
        quality = rng.randint(30, 80)
        import io

        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=quality)
        buffer.seek(0)
        image = Image.open(buffer).convert("RGB")

    return image.resize((lr_size, lr_size), Image.BICUBIC)
