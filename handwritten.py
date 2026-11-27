"""Train and assess the same CNN on the OpenCV handwritten digits sheet."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from classifier import DATA, RESULTS, forward, normalize, patches, train

FOLDER = DATA / "handwritten"
OUTPUT = RESULTS / "handwritten"
ARCHIVE = FOLDER / "split.npz"


def prepare():
    with (FOLDER / "labels.csv").open() as f:
        reference = list(csv.DictReader(f))
    known = np.array([100 * int(r["source_row"]) + int(r["source_column"]) for r in reference])
    with Image.open(FOLDER / "sheet.png") as sheet:
        tiles = np.asarray(ImageOps.invert(sheet.convert("L"))).reshape(50, 20, 100, 20)
    tiles = tiles.transpose(0, 2, 1, 3).reshape(5000, 20, 20)
    for row, i in zip(reference, known):
        with Image.open(FOLDER / row["file"]) as im:
            assert np.array_equal(tiles[i], np.asarray(im)) and int(row["label"]) == i // 500
    rng = np.random.default_rng(37)
    splits = {"train": [], "val": [], "test": []}
    for digit in range(10):
        pool = np.arange(500 * digit, 500 * (digit + 1))
        reserved = np.intersect1d(pool, known)
        assert len(reserved) == 10
        order = rng.permutation(np.setdiff1d(pool, reserved))
        splits["train"].extend(order[:350])
        splits["val"].extend(order[350:425])
        splits["test"].extend(np.r_[reserved, order[425:]])
    assert len(set(sum(splits.values(), []))) == len(tiles)
    pixels = np.stack([normalize(Image.fromarray(tile)) for tile in tiles])
    archive = {"comparison_ids": known}
    seen = set()
    for name, ids in splits.items():
        x = pixels[ids]
        unique = {im.tobytes() for im in x}
        if seen & unique:
            raise ValueError("Duplicate normalized image across splits")
        seen.update(unique)
        archive.update({name+"_x": x, name+"_y": np.array(ids)//500, name+"_ids": ids})
    np.savez_compressed(ARCHIVE, **archive)


def predict_batch(images, params):
    return np.concatenate([forward(patches(images[i:i+64]), params)[0].argmax(axis=1)
                           for i in range(0, len(images), 64)])


def test():
    with np.load(ARCHIVE) as data, np.load(OUTPUT / "model.npz") as params:
        ids, images, labels = (data["test_"+key] for key in ("ids", "x", "y"))
        predictions = predict_batch(images, params)
        known = np.isin(ids, data["comparison_ids"])
    with (OUTPUT / "predictions.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["sheet_index", "label", "png_example", "prediction"])
        writer.writerows(zip(ids, labels, known.astype(int), predictions))
    for title, mask in [("All", np.ones_like(known)), ("Original 100", known), ("New", ~known)]:
        print(f"{title}: {np.sum((predictions == labels) & mask)}/{mask.sum()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "test", "predict"])
    parser.add_argument("image", nargs="?", type=Path)
    args = parser.parse_args()
    if args.action == "train":
        prepare()
        train(ARCHIVE, OUTPUT)
    elif args.action == "test":
        if not ARCHIVE.exists():
            prepare()
        test()
    else:
        if args.image is None:
            parser.error("predict requires an image")
        with Image.open(args.image) as image, np.load(OUTPUT / "model.npz") as params:
            print(predict_batch(normalize(image)[None], params)[0])
