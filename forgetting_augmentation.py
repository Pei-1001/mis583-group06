"""Per-example augmentation policies for the CIFAR-10 experiments."""

import hashlib
import pickle
from pathlib import Path

import numpy as np
from torchvision import transforms


def load_ranking(path, size):
    """Load a trusted, locally generated ranking and verify its sample IDs."""
    raw = Path(path).read_bytes()
    ranking = pickle.loads(raw)
    indices = np.asarray(ranking["indices"])
    counts = np.asarray(ranking["forgetting counts"])
    if (indices.shape != (size,) or counts.shape != (size,)
            or not np.issubdtype(indices.dtype, np.integer)
            or not np.issubdtype(counts.dtype, np.integer)
            or not np.array_equal(np.sort(indices), np.arange(size))
            or np.any(counts < 0) or np.any(counts[1:] < counts[:-1])):
        raise ValueError("Ranking must contain every original sample ID once, sorted by nonnegative counts.")
    return indices, counts, hashlib.sha256(raw).hexdigest()


def build_magnitudes(indices, counts, policy, n, magnitude, threshold, seed):
    """Return RandAugment magnitudes indexed by original CIFAR-10 sample ID."""
    if policy not in ("strong", "random-strong", "graded",
                      "high-forgetting-strong", "high-forgetting-graded"):
        raise ValueError("Unknown augmentation policy.")
    if not 1 <= n <= len(indices) or not 1 <= magnitude <= 30:
        raise ValueError("Require 1 <= n <= dataset size and 1 <= magnitude <= 30.")
    result = np.zeros(len(indices), dtype=np.int64)
    if policy == "random-strong":
        # A separate RNG keeps selection from changing the training shuffle.
        selected = np.random.default_rng(seed).choice(len(indices), n, replace=False)
        result[selected] = magnitude
    elif policy == "strong":
        result[indices[:n]] = magnitude
    elif policy == "high-forgetting-strong":
        result[indices[-n:]] = magnitude
    elif policy == "high-forgetting-graded":
        selected_counts = counts[-n:]
        minimum_magnitude = max(1, magnitude // 2)
        score_range = selected_counts[-1] - selected_counts[0]
        if score_range == 0:
            result[indices[-n:]] = magnitude
        else:
            relative_scores = (selected_counts - selected_counts[0]) / score_range
            scaled = minimum_magnitude + (magnitude - minimum_magnitude) * relative_scores
            result[indices[-n:]] = np.rint(scaled).astype(np.int64)
    else:
        if threshold is None or threshold <= 0:
            raise ValueError("Graded augmentation requires a positive forgetting threshold.")
        scaled = magnitude * (1 - np.minimum(counts[:n], threshold) / threshold)
        result[indices[:n]] = np.rint(scaled).astype(np.int64)
    return result


class PerExampleAugmentation:
    """Keep dataset indexing/labels intact; select transforms by original ID."""

    def __init__(self, dataset, original_indices, magnitudes, weak_transform,
                 before_tensor, after_tensor, num_ops):
        self.dataset = dataset
        self.original_indices = np.asarray(original_indices)
        self.magnitudes = magnitudes
        self.weak_transform = weak_transform
        self.strong_transforms = {
            int(m): transforms.Compose([
                *before_tensor, transforms.RandAugment(num_ops=num_ops, magnitude=int(m)),
                *after_tensor
            ])
            for m in np.unique(magnitudes) if m > 0
        }
        self.dataset.transform = None

    @property
    def targets(self):
        return self.dataset.targets

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, target = self.dataset[index]
        magnitude = int(self.magnitudes[self.original_indices[index]])
        transform = self.strong_transforms.get(magnitude, self.weak_transform)
        return transform(image), target
