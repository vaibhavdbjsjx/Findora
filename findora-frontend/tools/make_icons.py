"""Draws the FindOra app icons into public/icons/ (run again after changing the look).

    ..\\findora-backend\\venv\\Scripts\\python tools\\make_icons.py
"""
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "public" / "icons"
PURPLE_TOP, PURPLE_BOTTOM = (109, 40, 217), (168, 85, 247)
AMBER = (245, 158, 11)
S = 1024  # draw large, then scale down for smooth edges


def gradient(size):
    img = Image.new("RGB", (size, size))
    d = ImageDraw.Draw(img)
    for y in range(size):
        t = y / (size - 1)
        d.line([(0, y), (size, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(PURPLE_TOP, PURPLE_BOTTOM)))
    return img


def glyph(draw, scale=1.0):
    """White magnifying glass with an amber dot (the 'found it' spot)."""
    c = S / 2
    r = 0.22 * S * scale  # lens radius
    w = int(0.07 * S * scale)  # stroke width
    cx, cy = c - 0.06 * S * scale, c - 0.06 * S * scale
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline="white", width=w)
    # handle
    hx, hy = cx + r * 0.72, cy + r * 0.72
    draw.line([(hx, hy), (hx + 0.2 * S * scale, hy + 0.2 * S * scale)], fill="white", width=int(w * 1.25))
    draw.ellipse([hx + 0.2 * S * scale - w * 0.62, hy + 0.2 * S * scale - w * 0.62, hx + 0.2 * S * scale + w * 0.62, hy + 0.2 * S * scale + w * 0.62], fill="white")
    # amber dot inside the lens
    dr = 0.075 * S * scale
    draw.ellipse([cx - dr, cy - dr, cx + dr, cy + dr], fill=AMBER)


def rounded(size_img, radius_frac):
    mask = Image.new("L", size_img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size_img.size[0] - 1, size_img.size[1] - 1], radius=int(size_img.size[0] * radius_frac), fill=255)
    out = Image.new("RGBA", size_img.size, (0, 0, 0, 0))
    out.paste(size_img, (0, 0), mask)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # "any" icon: rounded tile with transparent corners
    base = gradient(S)
    glyph(ImageDraw.Draw(base))
    tile = rounded(base, 0.22)
    for px in (192, 512):
        tile.resize((px, px), Image.LANCZOS).save(OUT / f"icon-{px}.png")

    # maskable icon: full-bleed background, glyph inside the 80% safe zone (Android crops it to a shape)
    mask_img = gradient(S)
    glyph(ImageDraw.Draw(mask_img), scale=0.78)
    mask_img.resize((512, 512), Image.LANCZOS).save(OUT / "maskable-512.png")

    # iPhone home screen (no transparency allowed)
    full = gradient(S)
    glyph(ImageDraw.Draw(full), scale=0.9)
    full.resize((180, 180), Image.LANCZOS).save(OUT / "apple-touch-icon.png")

    tile.resize((32, 32), Image.LANCZOS).save(OUT / "favicon-32.png")
    print("icons written to", OUT)


if __name__ == "__main__":
    main()
