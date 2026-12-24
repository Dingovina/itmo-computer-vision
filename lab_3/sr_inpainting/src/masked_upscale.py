"""SR-inpainting: модифицированный сэмплинг диффузионного апскейлера с маской.

Базовая модель — stabilityai/stable-diffusion-x4-upscaler (img2img
диффузионный SR на SD 2.1, стандартный пайплайн StableDiffusionUpscalePipeline
из diffusers). Выбор модели: SUPIR, рекомендованный в задании, требует
~24 ГБ VRAM (SDXL + два чекпоинта SUPIR) и не запускается на доступных
GPU (T4/P100 16 ГБ в Kaggle); x4-upscaler — предобученная диффузионная SR
того же класса img2img, работающая на 16 ГБ в fp16.

Модификация сэмплинга (SR-inpainting). В оригинальном пайплайне латенты на
каждом шаге обновляются UNet'ом во всей области кадра. Здесь после каждого
шага планировщика область вне маски «переякоряется» за шумным траекторией
входа, а не генерируется моделью:

  latents = m ⊙ scheduler.step(...).prev_sample
          + (1 - m) ⊙ add_noise(anchor_latents, ε, t_prev)

где m — бинарная маска (1 = восстановить моделью, 0 = оставить вход),
anchor_latents — VAE-код бикубического апскейла LR (детерминированная
«деградированная» база), add_noise — форвард-процесс DDPM на предыдущем
таймстепе t_prev. К концу сэмплинга (t_prev -> 0) область вне маски
стягивается к VAE-деку бикубики, область под маской — к восстановлению
моделью. Итоговая склейка в пиксельном пространстве заменяет VAE-декод
вне маски на точный бикубик (VAE привносит собственные искажения).

Особенность архитектуры x4-upscaler: латентная сетка имеет РАЗРЕШЕНИЕ
входного изображения (VAE сжимает 4x, UNet работает на 128x128 для входа
128x128), поэтому маска входного разрешения перемножается с латентами
напрямую. Условие (зашумлённый LR в пикселях, 3 канала) подаётся на всей
области кадра как в оригинальном пайплайне — модель видит контекст, но
обновляет латенты только под маской.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def load_pipe(device: str = "cuda"):
    """Загрузить пайплайн (fp16, VAE в fp32 — SD VAE не стабильна в fp16)."""
    from diffusers import StableDiffusionUpscalePipeline

    pipe = StableDiffusionUpscalePipeline.from_pretrained(
        "stabilityai/stable-diffusion-x4-upscaler",
        variant="fp16",
        torch_dtype=torch.float16,
    )
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_attention_slicing()  # экономия VRAM на 16 ГБ (T4/P100)
    pipe.vae.to(torch.float32)  # decode в fp32: fp16 VAE даёт артефакты/черноту
    return pipe


@torch.no_grad()
def masked_upscale(
    pipe,
    low_res: Image.Image,
    mask: torch.Tensor,
    num_inference_steps: int = 30,
    noise_level: int = 20,
    seed: int = 0,
) -> Image.Image:
    """SR-inpainting: восстановить только область маски (1) LR-изображения.

    low_res — LR PIL [lr_size x lr_size]; mask — бинарный тензор [1, 1, lr_size,
    lr_size] (1 = SR моделью, 0 = бикубический вход). Возвращает PIL 512x512.
    """
    device = pipe._execution_device
    generator = torch.Generator(device=device).manual_seed(seed)
    dtype = next(pipe.unet.parameters()).dtype
    vae_dtype = next(pipe.vae.parameters()).dtype

    # --- условие: зашумлённый LR в пикселях, как в оригинальном пайплайне ---
    lr_size = low_res.width
    image = pipe.image_processor.preprocess(low_res).to(device=device, dtype=dtype)
    noise_level_tensor = torch.tensor([noise_level], dtype=torch.long, device=device)
    cond_noise = torch.randn(image.shape, generator=generator, device=device, dtype=dtype)
    image = pipe.low_res_scheduler.add_noise(image, cond_noise, noise_level_tensor)

    # --- якорь вне маски: VAE-код бикубического апскейла LR до 4x ---
    bicubic_up = low_res.resize((lr_size * 4, lr_size * 4), Image.BICUBIC)
    bicubic_t = pipe.image_processor.preprocess(bicubic_up).to(device=device, dtype=vae_dtype)
    anchor = pipe.vae.encode(bicubic_t).latent_dist.mode() * pipe.vae.config.scaling_factor
    anchor = anchor.to(dtype)

    # --- стартовые шумы и маска ---
    latents = torch.randn(
        (1, pipe.unet.config.in_channels - 3, lr_size, lr_size),
        generator=generator, device=device, dtype=dtype,
    ) * pipe.scheduler.init_noise_sigma

    assert mask.shape[-2:] == (lr_size, lr_size), "маска должна совпадать с LR-разрешением"
    mask_lat = mask.to(device=device, dtype=dtype)

    # --- «пустой» текст (модель обучена с текстовым кондиционированием);
    # одинаковое вложение для безусловной/условной ветки -> CFG не применяется ---
    empty = pipe.text_encoder(
        pipe.tokenizer([""], padding="max_length", max_length=pipe.tokenizer.model_max_length,
                       truncation=True, return_tensors="pt").input_ids.to(device)
    )[0].to(dtype)

    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = pipe.scheduler.timesteps

    for i, t in enumerate(timesteps):
        t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else torch.zeros_like(t)
        latent_input = pipe.scheduler.scale_model_input(latents, t)
        latent_input = torch.cat([latent_input, image], dim=1)  # 4 + 3 = in_channels
        noise_pred = pipe.unet(
            latent_input, t, encoder_hidden_states=empty,
            class_labels=noise_level_tensor.expand(latents.shape[0]), return_dict=False,
        )[0]
        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        # модификация: область вне маски тянется к якорю на t_prev
        step_noise = torch.randn(anchor.shape, generator=generator, device=device, dtype=dtype)
        anchor_noisy = pipe.scheduler.add_noise(anchor, step_noise, t_prev.reshape(1).to(device))
        latents = mask_lat * latents + (1.0 - mask_lat) * anchor_noisy

    # --- декод (fp32 VAE) ---
    decoded = pipe.vae.decode(
        latents.to(vae_dtype) / pipe.vae.config.scaling_factor, return_dict=False
    )[0]
    sr = ((decoded / 2 + 0.5).clamp(0, 1)[0].float().cpu().permute(1, 2, 0).numpy() * 255).round().astype("uint8")
    sr_image = Image.fromarray(sr)

    # --- точная склейка в пикселях: вне маски — точный бикубик ---
    mask_up = torch.nn.functional.interpolate(mask_lat, scale_factor=4, mode="nearest")[0, 0]
    mask_up = mask_up.unsqueeze(-1).cpu().numpy()
    bic_arr = np.asarray(bicubic_up)
    out = np.asarray(sr_image).astype(np.float32) * mask_up + bic_arr * (1.0 - mask_up)
    return Image.fromarray(out.round().astype("uint8"))
