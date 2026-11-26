"""Build the training archive and optionally collect labelled PDF glyphs."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

DATA = Path("data")
FONTS = {
    "train": ["Arial.ttf", "Georgia.ttf", "Verdana.ttf", "Times New Roman.ttf",
              "Trebuchet MS.ttf", "Comic Sans MS.ttf", "Courier New.ttf", "Impact.ttf"],
    "val": ["Andale Mono.ttf", "Didot.ttc", "Baskerville.ttc", "Futura.ttc"],
}


def normalize(image):
    ink = ImageChops.invert(image.convert("L"))
    box = ink.point(lambda p: 255 if p > 65 else 0).getbbox()
    if box is None:
        raise ValueError("Пустое изображение")
    ink = ink.crop(box)
    ratio = 16 / max(ink.size)
    ink = ink.resize(tuple(max(1, round(s * ratio)) for s in ink.size), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (20, 20))
    canvas.paste(ink, ((20 - ink.width) // 2, (20 - ink.height) // 2))
    return np.asarray(canvas)


def build_training(font_dir):
    rng = np.random.default_rng(37)
    archive = {}
    for split, files in FONTS.items():
        images, labels = [], []
        for filename in files:
            for digit in range(10):
                for _ in range(24):
                    font = ImageFont.truetype(str(font_dir / filename), int(rng.integers(25, 51)))
                    tile = Image.new("L", (88, 88), 255)
                    ImageDraw.Draw(tile).text((44, 44), str(digit), anchor="mm", font=font,
                                              fill=int(rng.integers(0, 60)))
                    tile = tile.rotate(rng.uniform(-10, 10), Image.Resampling.BICUBIC, fillcolor=255)
                    images.append(normalize(tile))
                    labels.append(digit)
        archive[split + "_x"] = np.stack(images)
        archive[split + "_y"] = np.array(labels)
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / "digits.npz", **archive)


def collect_test(documents):
    import pdfplumber
    import pypdfium2 as pdfium

    folder = DATA / "test"
    folder.mkdir(exist_ok=True, parents=True)
    rows, seen = [], set()
    for path in documents:
        with pdfplumber.open(path) as pdf, pdfium.PdfDocument(path) as raster:
            for index, page in enumerate(pdf.pages):
                scale = 4
                image = raster[index].render(scale=scale).to_pil().convert("L")
                for char in page.chars:
                    label = char["text"]
                    if label not in list("0123456789"):
                        continue
                    box = [char[k] for k in ("x0", "top", "x1", "bottom")]
                    tile = image.crop(tuple(round(v * scale) for v in box))
                    pixels = normalize(tile).tobytes()
                    if pixels in seen:
                        continue
                    seen.add(pixels)
                    name = f"{len(rows)+1:03}.png"
                    tile.save(folder / name)
                    rows.append([name, label, path.name, index+1, *(round(v, 2) for v in box)])
    with (folder / "labels.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label", "pdf", "page", "left", "top", "right", "bottom"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fonts", type=Path)
    parser.add_argument("--pdf", nargs="+", type=Path)
    args = parser.parse_args()
    if args.fonts:
        build_training(args.fonts)
    if args.pdf:
        collect_test(args.pdf)
