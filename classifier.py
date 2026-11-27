"""Digit CNN implemented with NumPy. Run from the repository root."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from prepare import DATA, normalize

RESULTS = Path("results")
MODEL = RESULTS / "model.npz"


def patches(images):
    windows = np.lib.stride_tricks.sliding_window_view(images, (5, 5), axis=(1, 2))
    return np.ascontiguousarray(windows.reshape(-1, 16, 16, 25), dtype=np.float32) / 255


def forward(x, p):
    features = np.maximum(x @ p["filters"] + p["bias"], 0)
    pooled = features.reshape(-1, 4, 4, 4, 4, 16).mean(axis=(2, 4)).reshape(-1, 256)
    logits = pooled @ p["weights"] + p["offset"]
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True), features, pooled


def metrics(x, y, p):
    probs = np.concatenate([forward(x[i:i+64], p)[0] for i in range(0, len(y), 64)])
    loss = -np.log(np.maximum(probs[np.arange(len(y)), y], 1e-30)).mean()
    return float(loss), float(np.mean(probs.argmax(axis=1) == y))


def train(dataset=DATA / "digits.npz", results=RESULTS):
    rng = np.random.default_rng(37)
    with np.load(dataset) as data:
        x, y = patches(data["train_x"]), data["train_y"]
        vx, vy = patches(data["val_x"]), data["val_y"]
    p = {"filters": rng.normal(0, (2/25)**0.5, (25, 16)).astype("f"),
         "bias": np.zeros(16, "f"),
         "weights": rng.normal(0, (2/256)**0.5, (256, 10)).astype("f"),
         "offset": np.zeros(10, "f")}
    first = {k: np.zeros_like(v) for k, v in p.items()}
    second = {k: np.zeros_like(v) for k, v in p.items()}
    step, best = 0, float("inf")
    results.mkdir(parents=True, exist_ok=True)
    with (results / "history.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"])
        for epoch in range(1, 31):
            order = rng.permutation(len(y))
            for start in range(0, len(y), 64):
                idx = order[start:start+64]
                batch = x[idx]
                delta, features, pooled = forward(batch, p)
                delta[np.arange(len(idx)), y[idx]] -= 1
                delta /= len(idx)
                dp = (delta @ p["weights"].T).reshape(-1, 4, 4, 16)
                df = dp.repeat(4, axis=1).repeat(4, axis=2) * (features > 0) / 16
                grad = {"weights": pooled.T @ delta, "offset": delta.sum(axis=0),
                        "filters": batch.reshape(-1, 25).T @ df.reshape(-1, 16),
                        "bias": df.sum(axis=(0, 1, 2))}
                step += 1
                for k, g in grad.items():
                    first[k] = .9 * first[k] + .1 * g
                    second[k] = .999 * second[k] + .001 * g**2
                    p[k] -= .003 * (first[k] / (1-.9**step)) / (np.sqrt(second[k] / (1-.999**step)) + 1e-8)
            tm, vm = metrics(x, y, p), metrics(vx, vy, p)
            writer.writerow([epoch, *tm, *vm])
            if vm[0] < best:
                best = vm[0]
                np.savez(results / "model.npz", **p)


def evaluate():
    with (DATA / "test/labels.csv").open() as f:
        rows = list(csv.DictReader(f))
    images = [normalize(Image.open(DATA / "test" / row["file"])) for row in rows]
    y = np.array([int(row["label"]) for row in rows])
    with np.load(MODEL) as p:
        predictions = forward(patches(np.stack(images)), p)[0].argmax(axis=1)
    with (RESULTS / "predictions.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label", "prediction"])
        writer.writerows(zip([r["file"] for r in rows], y, predictions))
    print(f"Test: {sum(predictions == y)}/{len(y)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "test", "predict"])
    parser.add_argument("image", nargs="?", type=Path)
    args = parser.parse_args()
    if args.action == "train":
        train()
    elif args.action == "test":
        evaluate()
    else:
        if args.image is None:
            parser.error("predict requires an image")
        with np.load(MODEL) as params, Image.open(args.image) as image:
            print(forward(patches(normalize(image)[None]), params)[0].argmax())
