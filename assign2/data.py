"""Loads CIFAR-10 from the raw batch files and does augmentation on tensors."""
import os
import pickle
import numpy as np
import torch

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "cifar-10-batches-py")


def load_batches(files):
    imgs, labels_all = [], []
    for f in files:
        with open(os.path.join(ROOT, f), "rb") as fh:
            batch = pickle.load(fh, encoding="latin1")
        imgs.append(batch["data"].reshape(-1, 3, 32, 32))
        labels_all += batch["labels"]
    return np.concatenate(imgs), np.array(labels_all)


def get_data():
    """returns normalised (train_x, train_y, test_x, test_y)"""
    train_x, train_y = load_batches([f"data_batch_{i}" for i in range(1, 6)])
    test_x, test_y = load_batches(["test_batch"])
    m = torch.tensor(MEAN).view(1, 3, 1, 1)
    s = torch.tensor(STD).view(1, 3, 1, 1)
    preprocess = lambda x: ((torch.from_numpy(x).float() / 255.0) - m) / s
    return preprocess(train_x), torch.from_numpy(train_y), preprocess(test_x), torch.from_numpy(test_y)


def augment(x, pad=4):
    """random crop with zero padding + random horizontal flip"""
    count = x.shape[0]
    padded = torch.nn.functional.pad(x, (pad,) * 4)
    i = torch.randint(0, 2 * pad + 1, (count,))
    j = torch.randint(0, 2 * pad + 1, (count,))
    out = torch.stack([padded[k, :, i[k]:i[k] + 32, j[k]:j[k] + 32] for k in range(count)])
    flip = torch.rand(count) < 0.5
    out[flip] = out[flip].flip(3)
    return out


def batches(x, y, bs, train=True):
    count = x.shape[0]
    idx = torch.randperm(count) if train else torch.arange(count)
    for k in range(0, count, bs):
        b = idx[k:k + bs]
        xb = x[b]
        yield (augment(xb) if train else xb), y[b]

