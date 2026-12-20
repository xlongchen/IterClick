"""Frozen position perturbations; randomness independent of methods and order."""
import hashlib
import json
import cv2
import numpy as np
from evaluation.iterative_click_policy import Click, select_correction_click


def candidate_pixels(truth, prediction, used, policy):
    center = select_correction_click(truth, prediction, used_points=used)
    if center is None or policy == 'center':
        return center, None, None
    if policy not in ('random_interior', 'jitter'):
        raise ValueError(policy)
    error = np.asarray(truth, bool) & ~np.asarray(prediction, bool) if center.label else np.asarray(prediction, bool) & ~np.asarray(truth, bool)
    _, labels = cv2.connectedComponents(error.astype(np.uint8), connectivity=8)
    component = labels == labels[center.y, center.x]
    distance = cv2.distanceTransform(np.pad(component.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    available = component.copy()
    for y, x in used:
        available[y, x] = False
    if policy == 'random_interior':
        available &= distance >= float(distance.max()) * .5
    else:
        yy, xx = np.ogrid[:error.shape[0], :error.shape[1]]
        available &= (yy-center.y)**2 + (xx-center.x)**2 <= 64
    points = np.argwhere(available)
    if len(points) == 0:
        points = np.asarray([[center.y, center.x]])
    return center, points, distance


def select_click(truth, prediction, *, used_points=(), policy, sample_id, replicate, step):
    center, points, distance = candidate_pixels(truth, prediction, used_points, policy)
    if center is None or policy == 'center':
        return center
    key = json.dumps(['click_reliability_v1', str(sample_id), policy, int(replicate), int(step)], separators=(',', ':'), ensure_ascii=True)
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')
    rng = np.random.Generator(np.random.PCG64(seed))
    y, x = map(int, points[int(rng.integers(len(points)))])
    return Click(y, x, center.label, center.source, center.area, float(distance[y, x]))


def unique_scaled_points(points_yx, labels, shape=(512, 512)):
    from evaluation.additional_click_adapters import scaled_xy
    xy = scaled_xy(points_yx, shape, (128, 128))
    last = {}
    for point, label in zip(xy, labels):
        last[tuple(map(int, point))] = int(label)
    # Sorting by coordinate is harmless once duplicate coordinates are removed.
    keys = sorted(last)
    return np.asarray(keys, dtype=np.int64).reshape(-1, 2), np.asarray([last[k] for k in keys], dtype=np.int64)
