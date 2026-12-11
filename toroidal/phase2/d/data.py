"""D1 datasets: official MNIST and Fashion-MNIST, frozen stratified splits and a test lock.

The official 60k training set is split once per dataset into 55k train / 5k validation by
a stratified permutation from SeedSequence(24121141). The official 10k test set stays
locked until the cohort resolves. A fixed stratified 5,000-image test subset for KID
is chosen from the same entropy and recorded by index.
"""

import gzip
import hashlib
from pathlib import Path

import numpy as np


DATA_ROOT = Path("/tmp/toroidal-ablation-spongn/data/raw")
SPLIT_ENTROPY = 24121141
DATASETS = ("mnist", "fashion-mnist")
SOURCES = {
    "mnist": "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "fashion-mnist": "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
}
# Published MD5 digests (torchvision's dataset definitions), verified at download.
MD5 = {
    "mnist": {"train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
              "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
              "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
              "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c"},
    "fashion-mnist": {"train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
                      "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
                      "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
                      "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310"},
}
VALIDATION_SIZE = 5000
TEST_SUBSET = 5000


class TestLocked(PermissionError):
    pass


def _read_idx(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic = int.from_bytes(data[:4], "big")
    dims = magic & 0xFF
    shape = [int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(dims)]
    array = np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * dims)
    return array.reshape(shape)


def verify(dataset, root=DATA_ROOT):
    record = {}
    for name, expected in MD5[dataset].items():
        raw = (root / dataset / name).read_bytes()
        md5 = hashlib.md5(raw).hexdigest()
        if md5 != expected:
            raise ValueError(f"{dataset}/{name} has MD5 {md5}, expected {expected}")
        record[name] = {"md5": md5, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    return {"source": SOURCES[dataset], "files": record}


def _stratified_take(labels, count, rng):
    """Indices of a stratified sample of `count` items (proportional allocation, largest remainder)."""
    classes, totals = np.unique(labels, return_counts=True)
    exact = totals * count / len(labels)
    take = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - take), kind="stable")[: count - take.sum()]:
        take[i] += 1
    chosen = [rng.permutation(np.flatnonzero(labels == c))[:k] for c, k in zip(classes, take)]
    return np.sort(np.concatenate(chosen))


def split_indices(dataset):
    """Frozen train/validation indices into the official training set and the KID test subset."""
    split_child, test_child = np.random.SeedSequence(SPLIT_ENTROPY).spawn(len(DATASETS) * 2)[
        2 * DATASETS.index(dataset): 2 * DATASETS.index(dataset) + 2]
    labels = _read_idx(DATA_ROOT / dataset / "train-labels-idx1-ubyte.gz")
    validation = _stratified_take(labels, VALIDATION_SIZE, np.random.default_rng(split_child))
    train = np.setdiff1d(np.arange(len(labels)), validation)
    test_labels = _read_idx(DATA_ROOT / dataset / "t10k-labels-idx1-ubyte.gz")
    test_subset = _stratified_take(test_labels, TEST_SUBSET, np.random.default_rng(test_child))
    return {"train": train, "validation": validation, "test_subset": test_subset}


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


class Dataset:
    """Images as float32 in [0, 1] with shape (N, 1, 28, 28), plus labels (evaluation only)."""

    def __init__(self, name):
        self.name = name
        self.provenance = verify(name)
        images = _read_idx(DATA_ROOT / name / "train-images-idx3-ubyte.gz")
        labels = _read_idx(DATA_ROOT / name / "train-labels-idx1-ubyte.gz")
        self.indices = split_indices(name)
        self._fit = {}
        for split in ("train", "validation"):
            idx = self.indices[split]
            self._fit[split] = (images[idx][:, None].astype(np.float32) / 255.0, labels[idx].astype(np.int64))
        self._test_unlocked = False

    def split(self, name):
        if name in self._fit:
            return self._fit[name]
        if name in ("test", "test_subset"):
            if not self._test_unlocked:
                raise TestLocked("Held-out test data stays locked until the D1 cohort resolves and audits")
            images = _read_idx(DATA_ROOT / self.name / "t10k-images-idx3-ubyte.gz")[:, None].astype(np.float32) / 255.0
            labels = _read_idx(DATA_ROOT / self.name / "t10k-labels-idx1-ubyte.gz").astype(np.int64)
            if name == "test_subset":
                idx = self.indices["test_subset"]
                return images[idx], labels[idx]
            return images, labels
        raise KeyError(name)

    def unlock_test(self, audit_passed):
        if not audit_passed:
            raise TestLocked("Test unlock requires a passed cohort audit")
        self._test_unlocked = True

    def describe(self):
        counts = {}
        for split, (_, y) in self._fit.items():
            counts[split] = np.bincount(y, minlength=10).tolist()
        return {"name": self.name, **self.provenance, "split_entropy": SPLIT_ENTROPY,
                "sizes": {k: int(len(v)) for k, v in self.indices.items()},
                "index_sha256": {k: digest(v.astype("<i8")) for k, v in self.indices.items()},
                "class_counts": counts,
                "train_images_sha256": digest(self._fit["train"][0]),
                "validation_images_sha256": digest(self._fit["validation"][0])}
