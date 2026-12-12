"""Cluster normalized VOC box dimensions with IoU distance and median updates."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def _sizes(values, name):
    sizes = np.asarray(values, dtype=np.float64)
    if sizes.ndim != 2 or sizes.shape[1] != 2 or not len(sizes):
        raise ValueError(f"{name} must be a nonempty array of width/height pairs")
    if not np.isfinite(sizes).all() or (sizes <= 0).any():
        raise ValueError(f"{name} must have finite positive widths and heights")
    return sizes


def _overlap(boxes, clusters):
    # Center the rectangles at the same point. Only their sizes matter.
    widths = np.minimum(boxes[:, 0, None], clusters[:, 0])
    heights = np.minimum(boxes[:, 1, None], clusters[:, 1])
    intersection = widths * heights
    union = boxes.prod(axis=1)[:, None] + clusters.prod(axis=1) - intersection
    return intersection / union


def iou(box, clusters):
    """Return shape IoU between one box and every anchor."""
    return _overlap(_sizes([box], "box"), _sizes(clusters, "clusters"))[0]


def avg_iou(boxes, clusters):
    """Mean of the best anchor IoU for each annotated box."""
    overlap = _overlap(_sizes(boxes, "boxes"), _sizes(clusters, "clusters"))
    return overlap.max(axis=1).mean()


def _assign(overlap):
    labels = overlap.argmax(axis=1)
    counts = np.bincount(labels, minlength=overlap.shape[1])
    # If medians coincide, move a poorly represented box from a nonsingleton
    # cluster. This avoids taking the median of an empty slice.
    for empty in np.flatnonzero(counts == 0):
        candidates = np.flatnonzero(counts[labels] > 1)
        moved = candidates[overlap[candidates, labels[candidates]].argmin()]
        counts[labels[moved]] -= 1
        labels[moved] = empty
        counts[empty] = 1
    return labels


def kmeans(boxes, k, dist=np.median, *, seed=0, max_iter=300):
    """Assign with highest IoU, then update each center with dist(values, axis=0)."""
    boxes = _sizes(boxes, "boxes")
    unique = np.unique(boxes, axis=0)
    if not 1 <= k <= len(unique):
        raise ValueError(f"k must be between 1 and {len(unique)} distinct box sizes")
    rng = np.random.default_rng(seed)
    clusters = unique[rng.choice(len(unique), k, replace=False)]
    previous = None
    for _ in range(max_iter):
        labels = _assign(_overlap(boxes, clusters))
        if previous is not None and np.array_equal(previous, labels):
            return clusters
        for cluster in range(k):
            clusters[cluster] = dist(boxes[labels == cluster], axis=0)
        previous = labels
    raise RuntimeError(f"assignments did not stabilize within {max_iter} iterations")


def load_dataset(path):
    """Load LabelImg-style XML using the original xmax - xmin convention."""
    dataset = []
    for xml_file in sorted(Path(path).glob("*.xml")):
        try:
            root = ET.parse(xml_file).getroot()
            width = int(root.findtext("size/width"))
            height = int(root.findtext("size/height"))
            if width <= 0 or height <= 0:
                raise ValueError("image dimensions must be positive")
            for index, obj in enumerate(root.iter("object"), start=1):
                xmin, ymin, xmax, ymax = (
                    float(obj.findtext("bndbox/" + key))
                    for key in ("xmin", "ymin", "xmax", "ymax")
                )
                if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
                    raise ValueError(f"invalid box at object {index}")
                dataset.append([(xmax - xmin) / width, (ymax - ymin) / height])
        except (ET.ParseError, TypeError, ValueError) as error:
            raise ValueError(f"{xml_file}: {error}") from error
    if not dataset:
        raise ValueError(f"{path}: no annotated boxes in *.xml files")
    return np.array(dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path, help="directory of VOC XML files")
    parser.add_argument("-k", "--clusters", type=int, default=9)
    parser.add_argument("--size", type=int, default=416, help="square input side in pixels")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.size <= 0:
        parser.error("--size must be positive")
    try:
        data = load_dataset(args.annotations)
        anchors = kmeans(data, args.clusters, seed=args.seed)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"{len(data)} boxes, {len(anchors)} anchors at {args.size}x{args.size}")
    print("width   height  w/h")
    for w, h in anchors[np.argsort(anchors.prod(axis=1))] * args.size:
        print(f"{w:7.2f} {h:7.2f} {w/h:.2f}")
    print(f"Mean best IoU: {avg_iou(data, anchors):.4f}")


if __name__ == "__main__":
    main()
