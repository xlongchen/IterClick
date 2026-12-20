"""Coordinate and probability transforms for the point-only baseline."""
import numpy as np


def scaled_xy(points_yx, source_shape, target_shape):
    """Official ScribblePrompt ratio scaling followed by integer truncation."""
    points=np.asarray(points_yx,dtype=np.int64).reshape(-1,2)
    if len(points) and ((points<0).any() or (points>=np.asarray(source_shape)).any()):
        raise ValueError('Click outside source image')
    result=points[:,::-1].astype(np.float64)
    result*=np.asarray(target_shape[::-1])/np.asarray(source_shape[::-1])
    return result.astype(np.int64)


def auto_logits(initial,epsilon=1e-4):
    x=np.asarray(initial,dtype=np.float32)
    if not np.isin(x,[0,1]).all():raise ValueError('Expected binary Auto mask')
    probability=np.clip(x,epsilon,1-epsilon)
    return np.log(probability/(1-probability)).astype(np.float32)
