"""Digit CNN and training loop. Run from the repository root."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from prepare import DATA, normalize

RESULTS = Path("results")


def network():
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=5),
        nn.ReLU(),
        nn.AvgPool2d(4),
        nn.Flatten(),
        nn.Linear(256, 10),
    )


def inputs(images):
    return torch.from_numpy(np.stack(images)).unsqueeze(1).float() / 255


def load_model(folder):
    model = network()
    checkpoint = folder / "model.pt"
    if checkpoint.exists():
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
    else:
        # Original NPZ stores convolution and dense inputs in channels-last order.
        with np.load(folder / "model.npz") as p:
            model.load_state_dict({
                "0.weight": torch.from_numpy(p["filters"].T.reshape(16, 1, 5, 5)),
                "0.bias": torch.from_numpy(p["bias"]),
                "4.weight": torch.from_numpy(p["weights"].T.reshape(10, 4, 4, 16)
                                             .transpose(0, 3, 1, 2).reshape(10, 256)),
                "4.bias": torch.from_numpy(p["offset"]),
            })
    return model.eval()


@torch.no_grad()
def predict_batch(images, model):
    return model(inputs(images)).argmax(dim=1).numpy()


@torch.no_grad()
def metrics(model, x, y, criterion):
    logits = model(x)
    return criterion(logits, y).item(), (logits.argmax(dim=1) == y).float().mean().item()


def train(dataset=DATA / "digits.npz", results=RESULTS):
    torch.manual_seed(37)
    model = network()
    for layer in (model[0], model[4]):
        nn.init.kaiming_normal_(layer.weight)
        nn.init.zeros_(layer.bias)
    with np.load(dataset) as data:
        x, y = inputs(data["train_x"]), torch.from_numpy(data["train_y"]).long()
        vx, vy = inputs(data["val_x"]), torch.from_numpy(data["val_y"]).long()
    batches = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    criterion = nn.CrossEntropyLoss()
    results.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    with (results / "history.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"])
        for epoch in range(1, 31):
            model.train()
            for images, labels in batches:
                optimizer.zero_grad()
                loss = criterion(model(images), labels)
                loss.backward()
                optimizer.step()
            model.eval()
            train_metrics = metrics(model, x, y, criterion)
            val_loss, val_accuracy = metrics(model, vx, vy, criterion)
            writer.writerow([epoch, *train_metrics, val_loss, val_accuracy])
            if val_loss < best:
                best = val_loss
                torch.save(model.state_dict(), results / "model.pt")


def evaluate():
    with (DATA / "test/labels.csv").open() as f:
        rows = list(csv.DictReader(f))
    images = [normalize(Image.open(DATA / "test" / row["file"])) for row in rows]
    y = np.array([int(row["label"]) for row in rows])
    predictions = predict_batch(images, load_model(RESULTS))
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
        with Image.open(args.image) as image:
            print(predict_batch([normalize(image)], load_model(RESULTS))[0])
