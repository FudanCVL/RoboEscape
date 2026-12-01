"""Camera sensor model applied to rendered RGB frames (numpy only, deterministic).

RTX renders an ideal pinhole image; real robot cameras add lens shading, distortion, chromatic aberration,
bloom, blur, ISP tone, correlated noise and lossy compression. Noise is seeded by (camera, frame key), so
identical trajectories give identical pixels.
Blur/noise were fitted to AgileX robot camera frames, tone and ISP noise tuned against frontier-VLM
real-vs-render judges (P(real) 6 -> 44); far clue legibility drops from 0.46 to 0.33 word recall.
"""

import hashlib
import io

import numpy as np


# real_v5 = real_v3 fit (AgileX, 640x480) + v4 tone/lens + v5 ISP noise; blur kept at the 640x480 fit
CONFIG = {"vignetting": 0.12, "chromatic_aberration_px": 1.2, "blur_sigma_px": 0.45, "awb_strength": 0.6,
          "exposure_gain": 1.25, "black_lift": 0.04, "saturation": 0.9, "bloom_strength": 0.08, "lens_k1": -0.04,
          "jpeg_quality": 70, "shot_noise": 0.0009, "read_noise": 0.001,
          "noise_grain_px": 0.7, "chroma_noise_px": 2.0, "chroma_noise": 0.6}


def _srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def _gaussian_kernel(sigma):
    radius = max(1, int(round(3 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    return kernel / kernel.sum()


def _blur(image, sigma):
    if sigma <= 0:
        return image
    kernel = _gaussian_kernel(sigma)
    radius = len(kernel) // 2
    padded = np.pad(image, ((radius, radius), (0, 0), (0, 0)), mode="reflect")
    image = sum(k * padded[i:i + image.shape[0]] for i, k in enumerate(kernel))
    padded = np.pad(image, ((0, 0), (radius, radius), (0, 0)), mode="reflect")
    return sum(k * padded[:, i:i + image.shape[1]] for i, k in enumerate(kernel))


def _radial_scale(channel, scale):
    """Resample one channel scaled about the image center (lateral chromatic aberration)."""
    h, w = channel.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2, (w - 1) / 2
    sy, sx = cy + (ys - cy) / scale, cx + (xs - cx) / scale
    y0, x0 = np.clip(np.floor(sy).astype(int), 0, h - 2), np.clip(np.floor(sx).astype(int), 0, w - 2)
    fy, fx = np.clip(sy - y0, 0, 1), np.clip(sx - x0, 0, 1)
    top = channel[y0, x0] * (1 - fx) + channel[y0, x0 + 1] * fx
    bottom = channel[y0 + 1, x0] * (1 - fx) + channel[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


def _soft_blur(channel, sigma):
    """Wide Gaussian blur via a 4x-downsampled image (bloom kernels are tens of pixels wide)."""
    from PIL import Image

    h, w = channel.shape
    small = Image.fromarray(channel.astype(np.float32), mode="F").resize((max(1, w // 4), max(1, h // 4)), Image.BILINEAR)
    blurred = _blur(np.asarray(small, dtype=np.float32)[..., None], max(sigma / 4, 0.5))[..., 0]
    return np.asarray(Image.fromarray(blurred, mode="F").resize((w, h), Image.BILINEAR), dtype=np.float32)


def _bloom(image, config):
    """Veiling glare around bright sources: lens/sensor scatter that every real camera shows."""
    threshold, strength = config.get("bloom_threshold", 0.8), config.get("bloom_strength", 0.0)
    if not strength:
        return image
    luma = image @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    weight = np.clip((luma - threshold) / max(1e-3, 1 - threshold), 0, 1)
    bright = image * weight[..., None]
    glow = np.zeros_like(image)
    for sigma, share in ((6, 0.5), (24, 0.3), (72, 0.2)):
        for c in range(3):
            glow[..., c] += share * _soft_blur(bright[..., c], sigma)
    return image + strength * glow


def _lens_distortion(image, k1):
    """Radial (barrel for k1 < 0) distortion of a wide robot lens, bilinear resampling."""
    if not k1:
        return image
    h, w, _ = image.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy, norm = (w - 1) / 2, (h - 1) / 2, np.hypot(w / 2, h / 2)
    dx, dy = (xs - cx) / norm, (ys - cy) / norm
    factor = 1 + k1 * (dx * dx + dy * dy)
    zoom = 1 + k1 * 0.5  # keep the frame filled
    sx, sy = cx + dx * factor * norm / zoom, cy + dy * factor * norm / zoom
    x0, y0 = np.clip(np.floor(sx).astype(int), 0, w - 2), np.clip(np.floor(sy).astype(int), 0, h - 2)
    fx, fy = np.clip(sx - x0, 0, 1)[..., None], np.clip(sy - y0, 0, 1)[..., None]
    top = image[y0, x0] * (1 - fx) + image[y0, x0 + 1] * fx
    bottom = image[y0 + 1, x0] * (1 - fx) + image[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


def _sharpen(srgb, amount, sigma=1.2):
    """ISP unsharp mask on the display-referred image (produces the familiar edge halos)."""
    if not amount:
        return srgb
    return np.clip(srgb + amount * (srgb - _blur(srgb, sigma)), 0, 1)


def _noise_field(rng, shape, config):
    """Unit-variance noise. Optional ISP-like structure: after demosaicing and denoising, real
    camera noise is spatially correlated (grain of ~1 px) and chroma noise forms larger, weaker
    blotches; i.i.d. per-pixel RGB noise reads as synthetic."""
    field = rng.standard_normal(shape).astype(np.float32)
    grain, chroma_px = config.get("noise_grain_px", 0.0), config.get("chroma_noise_px", 0.0)
    if not grain and not chroma_px:
        return field
    luma = field.mean(axis=2, keepdims=True)
    chroma = field - luma
    if grain:
        luma = _blur(luma, grain)
    if chroma_px:
        chroma = _blur(chroma, chroma_px)
    luma /= luma.std() + 1e-8
    chroma /= chroma.std() + 1e-8
    return luma + config.get("chroma_noise", 0.5) * chroma


def seed_for(camera, key):
    digest = hashlib.sha256(f"{camera}|{key}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def apply(rgb, camera, key, config=CONFIG):
    """Return a degraded copy of an HxWx3 uint8 frame."""
    image = _srgb_to_linear(rgb.astype(np.float32) / 255.0)
    strength = config.get("awb_strength", 0.0)
    if strength:
        means = image.reshape(-1, 3).mean(0) + 1e-6
        gains = np.clip((means.mean() / means) ** strength, 0.7, 1.4)
        image = image * (gains / gains[1])
    # ISP tone: exposure gain and saturation in linear light (phone/robot ISPs expose brighter and
    # desaturate slightly compared with a renderer's tonemapper).
    image = image * config.get("exposure_gain", 1.0)
    saturation = config.get("saturation", 1.0)
    if saturation != 1.0:
        luma = (image @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
        image = np.clip(luma + saturation * (image - luma), 0, None)
    image = _bloom(image, config)
    image = _lens_distortion(image, config.get("lens_k1", 0.0))
    h, w, _ = image.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xs - (w - 1) / 2) ** 2 + (ys - (h - 1) / 2) ** 2) / (((w - 1) / 2) ** 2 + ((h - 1) / 2) ** 2)
    image *= (1.0 - config.get("vignetting", 0.0) * r2)[..., None]
    shift = config.get("chromatic_aberration_px", 0.0)
    if shift:
        half_diag = 0.5 * np.hypot(w, h)
        image[..., 0] = _radial_scale(image[..., 0], 1 + shift / half_diag)
        image[..., 2] = _radial_scale(image[..., 2], 1 - shift / half_diag)
    image = _blur(image, config.get("blur_sigma_px", 0.0))
    rng = np.random.default_rng(seed_for(camera, key))
    variance = config.get("shot_noise", 0.0) * np.clip(image, 0, None) + config.get("read_noise", 0.0) ** 2
    image = image + _noise_field(rng, image.shape, config) * np.sqrt(variance)
    srgb = _sharpen(_linear_to_srgb(image), config.get("sharpen", 0.0))
    lift = config.get("black_lift", 0.0)  # camera tone curves rarely reach true black (flare, toe)
    if lift:
        srgb = lift + (1.0 - lift) * srgb
    out = (np.clip(srgb, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    quality = config.get("jpeg_quality")
    if quality:
        from PIL import Image

        buffer = io.BytesIO()
        Image.fromarray(out).save(buffer, format="JPEG", quality=int(quality), subsampling=2)
        out = np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"))
    return out
