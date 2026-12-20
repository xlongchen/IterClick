"""Common PET/CT click benchmark contracts, independent of any predictor."""
from __future__ import annotations
import numpy as np


def petct_rgb(image):
    """Invert the frozen PNG normalization; R=PET, G=CT, B=mean(PET,CT).

    The third channel is deterministic and introduces no additional information.
    Float32 [0,1] avoids quantization beyond the original PNGs. Official model
    ImageNet normalization is applied by the unmodified model afterwards.
    """
    x = np.asarray(image, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] != 2 or not np.isfinite(x).all():
        raise ValueError('Expected finite PET,CT tensor with shape 2,H,W')
    if x.min() < -1.60001 or x.max() > 1.60001:
        raise ValueError('Unexpected frozen image normalization')
    x = np.clip((x + np.float32(1.6)) / np.float32(3.2), 0, 1)
    return np.stack((x[0], x[1], (x[0]+x[1])/2), axis=-1).astype(np.float32)


def dice_counts(tp, fp, fn):
    d = 2*tp+fp+fn
    return float(2*tp/d) if d else 1.0


def threshold_event(dices, threshold):
    """Time-to-first Dice target, with 0-click success and explicit censoring."""
    values = np.asarray(dices, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError('Expected finite trajectory, including budget zero')
    hit = np.flatnonzero(values >= threshold)
    return {'first_reached_budget': int(hit[0]) if len(hit) else None,
            'reached': bool(len(hit)), 'censor_budget': len(values)-1,
            'restricted_clicks': int(hit[0]) if len(hit) else len(values)-1}


def bootstrap_mean(values, seed=2026, replicates=10000):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite independent patient values')
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0,len(x),(replicates,len(x)))].mean(1)
    return {'mean':float(x.mean()), 'ci95':np.quantile(means,[.025,.975]).tolist(),
            'ci98_75_descriptive':np.quantile(means,[.00625,.99375]).tolist(),
            'n_patients':len(x),'bootstrap_replicates':replicates}
