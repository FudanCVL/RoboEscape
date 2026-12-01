"""Printed faces for visual props (PIL): dial scales, gauge faces, a framed painting, hazard stripes, labels.

Each image is written to its own temporary PNG (as roboescape.sim.primitives.printed does): concurrent
Isaac processes share TMPDIR, and rewriting a texture another renderer has loaded crashes it.
"""

import math
import random
import tempfile

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from roboescape.sim.primitives import FONT

REGULAR = "DejaVuSans.ttf"


def save(image):
    with tempfile.NamedTemporaryFile(prefix="roboescape-prop-", suffix=".png", delete=False) as stream:
        image.save(stream, format="PNG")
    return stream.name


def _font(size, bold=True):
    return ImageFont.truetype(FONT if bold else REGULAR, size)


def _polar(c, r, degrees):
    a = math.radians(degrees)
    return c + r * math.sin(a), c - r * math.cos(a)


def dial_face(style, size=512):
    """Face of a rotating dial disc, 0 at the top: 'safe' (black, white numbers), 'brass' (engraved), 'knob' (black)."""
    bg, ink = {"safe": ((18, 18, 20), (235, 235, 230)), "brass": ((182, 142, 66), (48, 32, 12)),
               "knob": ((14, 14, 15), (240, 240, 240))}[style]
    image = Image.new("RGBA", (size, size), bg)
    draw = ImageDraw.Draw(image)
    c = size / 2
    if style == "knob":
        draw.line([_polar(c, 0.15 * size, 0), _polar(c, 0.47 * size, 0)], fill=ink, width=size // 40)
        return image
    count = 100 if style == "safe" else 40
    for k in range(count):
        deg = 360 * k / count
        long = k % (10 if style == "safe" else 5) == 0
        draw.line([_polar(c, 0.47 * size, deg), _polar(c, (0.38 if long else 0.42) * size, deg)], fill=ink,
                  width=max(2, size // (110 if long else 220)))
    font = _font(size // 13)
    labels = range(0, 100, 10) if style == "safe" else "ABCDEFGH"
    for k, text in enumerate(labels):
        draw.text(_polar(c, 0.3 * size, 360 * k / len(labels)), str(text), ink, font, anchor="mm")
    if style == "brass":
        image = image.filter(ImageFilter.GaussianBlur(0.6))
    return image


def scale_ring(size=512):
    """Fixed 0-10 scale printed on a knob's mounting plate (transparent outside the ring, white ink on black)."""
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    c = size / 2
    draw.ellipse([0, 0, size - 1, size - 1], fill=(22, 22, 24, 255))
    font = _font(size // 14)
    for k in range(51):
        deg = -135 + 270 * k / 50
        long = k % 5 == 0
        draw.line([_polar(c, 0.38 * size, deg), _polar(c, (0.3 if long else 0.34) * size, deg)], fill=(240, 240, 240),
                  width=size // (90 if long else 180))
        if long:
            draw.text(_polar(c, 0.44 * size, deg), str(k // 5), (240, 240, 240), font, anchor="mm")
    return image


def gauge_face(unit="bar", size=512, needle=0.32):
    """Analog pressure gauge face: 0-10 over 270 degrees, red band at the top end, needle at `needle` of full scale."""
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    c = size / 2
    draw.ellipse([0, 0, size - 1, size - 1], fill=(244, 242, 236))
    for deg0 in range(int(-135 + 270 * 0.8), 135):
        draw.line([_polar(c, 0.45 * size, deg0), _polar(c, 0.4 * size, deg0)], fill=(200, 30, 25), width=4)
    font = _font(size // 12)
    for k in range(51):
        deg = -135 + 270 * k / 50
        long = k % 5 == 0
        draw.line([_polar(c, 0.46 * size, deg), _polar(c, (0.38 if long else 0.42) * size, deg)], fill=(20, 20, 20),
                  width=size // (80 if long else 200))
        if k % 10 == 0:
            draw.text(_polar(c, 0.3 * size, deg), str(k // 5), (20, 20, 20), font, anchor="mm")
    draw.text((c, c + 0.2 * size), unit, (20, 20, 20), _font(size // 14, bold=False), anchor="mm")
    deg = -135 + 270 * needle
    tip, tail = _polar(c, 0.42 * size, deg), _polar(c, -0.1 * size, deg)
    draw.line([tail, tip], fill=(15, 15, 15), width=size // 60)
    draw.ellipse([c - size / 28, c - size / 28, c + size / 28, c + size / 28], fill=(15, 15, 15))
    return image


def painting(seed, width=600, height=400):
    """A small oil-landscape-like picture: dusk sky, layered hills, a lake, brush noise."""
    rng = random.Random(seed)
    image = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(image)
    top, low = (rng.randint(40, 90), rng.randint(70, 120), rng.randint(140, 190)), (240, rng.randint(170, 200), 120)
    horizon = int(height * 0.55)
    for y in range(horizon):
        t = y / horizon
        draw.line([(0, y), (width, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, low)))
    draw.ellipse([width * 0.62, horizon - 120, width * 0.62 + 70, horizon - 50], fill=(252, 226, 170))
    for layer, shade in enumerate(((95, 110, 120), (70, 92, 80), (45, 70, 50))):
        base = horizon + 10 + 30 * layer
        points = [(0, height)] + [(x, base - 60 * math.sin(x / width * rng.uniform(2, 5) + rng.uniform(0, 6))
                                    - rng.uniform(0, 12)) for x in range(0, width + 20, 20)] + [(width, height)]
        draw.polygon(points, fill=shade)
    draw.rectangle([0, int(height * 0.82), width, height], fill=(60, 85, 100))
    for _ in range(3500):   # brush strokes
        x, y = rng.randrange(width), rng.randrange(height)
        r, g, b = image.getpixel((x, y))
        d = rng.randint(-14, 14)
        draw.line([(x, y), (x + rng.randint(3, 9), y + rng.randint(-2, 2))], fill=(r + d, g + d, b + d), width=2)
    return image.filter(ImageFilter.GaussianBlur(0.8))


def hazard(size=256):
    """Tileable 45-degree yellow/black stripes (two stripe pairs per tile)."""
    image = Image.new("RGB", (size, size), (235, 175, 10))
    draw = ImageDraw.Draw(image)
    period = size // 2
    for k in range(-4, 5):
        x = k * period
        draw.polygon([(x, 0), (x + period / 2, 0), (x + period / 2 + size, size), (x + size, size)], fill=(18, 18, 18))
    return image


def label(lines, size=(400, 200), bg=(245, 245, 240), ink=(20, 20, 20), border=True):
    image = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(image)
    if border:
        draw.rectangle([6, 6, size[0] - 7, size[1] - 7], outline=ink, width=4)
    font = _font(int(size[1] / (len(lines) + 0.6)))
    for i, line in enumerate(lines):
        draw.text((size[0] / 2, size[1] * (i + 1) / (len(lines) + 1)), line, ink, font, anchor="mm")
    return image


def warning(size=256):
    """Yellow electrical-hazard triangle on a white sticker."""
    image = Image.new("RGB", (size, size), (246, 246, 240))
    draw = ImageDraw.Draw(image)
    m = size * 0.1
    draw.polygon([(size / 2, m), (size - m, size - m), (m, size - m)], fill=(20, 20, 20))
    k = size * 0.07
    draw.polygon([(size / 2, m + 2 * k), (size - m - 1.7 * k, size - m - k), (m + 1.7 * k, size - m - k)], fill=(245, 190, 0))
    s = size / 256
    bolt = [(140, 95), (112, 150), (132, 150), (116, 200), (150, 136), (128, 136), (146, 95)]
    draw.polygon([(x * s, y * s) for x, y in bolt], fill=(20, 20, 20))
    return image


def radio_scale(width=600, height=160):
    """Back-lit frequency scale of a valve radio."""
    image = Image.new("RGB", (width, height), (232, 214, 170))
    draw = ImageDraw.Draw(image)
    font = _font(height // 7)
    small = _font(height // 10, bold=False)
    for row, (band, values) in enumerate((("MW", (530, 700, 900, 1100, 1300, 1600)), ("FM", (88, 92, 96, 100, 104, 108)))):
        y = height * (0.32 + 0.4 * row)
        draw.text((24, y), band, (110, 30, 20), font, anchor="lm")
        draw.line([(90, y + 14), (width - 20, y + 14)], fill=(60, 40, 20), width=2)
        for i, v in enumerate(values):
            x = 100 + i * (width - 140) / (len(values) - 1)
            draw.line([(x, y + 6), (x, y + 22)], fill=(60, 40, 20), width=2)
            draw.text((x, y - 10), str(v), (40, 30, 20), small, anchor="mm")
    draw.line([(width * 0.43, 8), (width * 0.43, height - 8)], fill=(170, 20, 15), width=4)
    return image


def grille(size=256):
    """Woven speaker cloth."""
    image = Image.new("RGB", (size, size), (120, 92, 60))
    draw = ImageDraw.Draw(image)
    for k in range(0, size, 4):
        draw.line([(k, 0), (k, size)], fill=(92, 68, 44), width=1)
        draw.line([(0, k), (size, k)], fill=(140, 110, 75), width=1)
    return image


def breakers(count=6, width=600, height=220):
    """Row of miniature circuit breakers behind a window."""
    image = Image.new("RGB", (width, height), (28, 28, 30))
    draw = ImageDraw.Draw(image)
    w = width / count
    font = _font(height // 12, bold=False)
    for k in range(count):
        x0 = k * w + 6
        draw.rectangle([x0, 10, x0 + w - 12, height - 10], fill=(236, 236, 230))
        up = k != 3
        y = height * (0.32 if up else 0.55)
        draw.rectangle([x0 + w * 0.3, y, x0 + w * 0.6, y + height * 0.16], fill=(30, 30, 30) if up else (200, 40, 30))
        draw.text((x0 + w / 2 - 6, height * 0.84), f"C{10 + 6 * k}", (40, 40, 40), font, anchor="mm")
    return image


def _contactless(draw, cx, cy, s, ink):
    """Contactless symbol: three arcs opening to the right, centred at (cx, cy), s = its height."""
    for k in range(3):
        r = s * (0.22 + 0.17 * k)
        draw.arc([cx - r, cy - r, cx + r, cy + r], -50, 50, ink, max(2, round(s * 0.07)))


def access_card(color, width=430, height=270):
    """Access card face: a band in the card's cue colour, a chip, the contactless symbol."""
    image = Image.new("RGB", (width, height), (238, 238, 232))
    draw = ImageDraw.Draw(image)
    band = tuple(round(255 * c) for c in color)
    draw.rectangle([0, 0, width, height * 0.3], band)
    draw.text((width * 0.06, height * 0.15), "ACCESS", (250, 250, 250), _font(round(height * 0.16)), anchor="lm")
    draw.rounded_rectangle([width * 0.08, height * 0.45, width * 0.25, height * 0.72], height * 0.03, (205, 170, 80), (120, 95, 40), 2)
    _contactless(draw, width * 0.78, height * 0.6, height * 0.36, (40, 40, 40))
    draw.text((width * 0.08, height * 0.88), "STAFF ONLY", (60, 60, 60), _font(round(height * 0.08), bold=False), anchor="lm")
    return image


def badge(color, symbol, size=256):
    """Enamel colour-code badge: a dark bezel with four screws, the code's colour, a white chain (a linked chain of
    devices) or diamond (a mark matching a lock)."""
    image = Image.new("RGB", (size, size), (40, 42, 45))
    draw = ImageDraw.Draw(image)
    fill = tuple(round(255 * c) for c in color)
    m = size * 0.1
    draw.rounded_rectangle([m, m, size - m, size - m], size * 0.08, fill, (235, 235, 230), round(size * 0.03))
    for x in (size * 0.05, size * 0.95):
        for y in (size * 0.05, size * 0.95):
            draw.ellipse([x - size * 0.03, y - size * 0.03, x + size * 0.03, y + size * 0.03], (170, 172, 175))
    c, ink, line = size / 2, (250, 250, 250), round(size * 0.05)
    if symbol == "link":
        for dx in (-size * 0.09, size * 0.09):
            draw.rounded_rectangle([c + dx - size * 0.15, c - size * 0.08, c + dx + size * 0.15, c + size * 0.08], size * 0.08, None, ink, line)
    else:
        r = size * 0.16
        draw.polygon([(c, c - r), (c + r, c), (c, c + r), (c - r, c)], ink)
    return image


def reader_face(symbol, width=240, height=360):
    """Reader front, white on glossy black: what to hold to it (an access card, a magnet, an item to scan) above the
    instruction."""
    image = Image.new("RGB", (width, height), (12, 12, 14))
    draw = ImageDraw.Draw(image)
    ink = (225, 228, 230)
    line = max(2, width // 60)
    cy = height * 0.42
    if symbol == "card":
        cw, ch = width * 0.42, width * 0.27
        x0 = width * 0.16
        draw.rounded_rectangle([x0, cy - ch / 2, x0 + cw, cy + ch / 2], width * 0.03, None, ink, line)
        _contactless(draw, width * 0.66, cy, width * 0.42, ink)
        text = "TAP CARD"
    elif symbol == "magnet":
        r = width * 0.2
        draw.arc([width / 2 - r, cy - r, width / 2 + r, cy + r], 180, 360, ink, round(width * 0.09))
        for x in (width / 2 - r, width / 2 + r - width * 0.09):
            draw.rectangle([x, cy, x + width * 0.09, cy + r], ink)
        text = "MAGNET"
    else:
        r = width * 0.22
        for sx in (-1, 1):
            for sy in (-1, 1):
                x, y = width / 2 + sx * r, cy + sy * r
                draw.line([(x, y), (x - sx * r * 0.4, y)], ink, line * 2)
                draw.line([(x, y), (x, y - sy * r * 0.4)], ink, line * 2)
        draw.line([(width / 2 - r * 0.8, cy), (width / 2 + r * 0.8, cy)], (230, 40, 30), line * 2)
        text = "SCAN"
    draw.text((width / 2, height * 0.74), text, ink, _font(round(width * 0.11)), anchor="mm")
    return image
