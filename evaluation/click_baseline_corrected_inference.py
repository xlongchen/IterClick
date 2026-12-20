"""Explicit, frozen PET/CT inference correction; the predictor never receives GT."""
from types import MethodType


VERSION = 'fullframe_from_first_zero_component_guard_v1'


def guarded_merge(original, after, before, y, x):
    """No differing component exists at an unchanged click; retain the old mask."""
    if bool(after[y, x]) == bool(before[y, x]):
        return before.copy()
    return original(after, before, y, x)


def full_frame_transform(self, image, clicks_lists):
    # Match the train-only factor experiment, including upstream interpolation,
    # inclusive ROI endpoints, inverse transformation and click coordinates.
    from isegm.inference.transforms.zoom_in import get_roi_image_nd
    self.image_changed = False
    self._input_image_shape = image.shape
    self._object_roi = (0, image.shape[2]-1, 0, image.shape[3]-1)
    self._roi_image = get_roi_image_nd(image, self._object_roi, self.target_size)
    self.image_changed = True
    return self._roi_image, [self._transform_clicks(clicks_lists[0])]


def apply_correction(adapter, specification):
    expected = dict(version=VERSION, full_frame_from_first=True,
                    zero_component_guard=adapter.arm == 'focalclick', threshold=0.5)
    if specification != expected:
        raise ValueError('Unknown or incomplete inference correction specification')
    predictor = adapter.predictor
    if predictor.net is not adapter.model:
        raise ValueError('Predictor/model identity mismatch')
    target = {'ritm': 400, 'simpleclick': (448, 448), 'focalclick': 400}[adapter.arm]
    if predictor.zoom_in.target_size != target:
        raise ValueError('Native zoom target changed')
    if bool(predictor.with_flip) != (adapter.arm != 'focalclick'):
        raise ValueError('Native flip behavior changed')
    predictor.zoom_in.transform = MethodType(full_frame_transform, predictor.zoom_in)
    if adapter.arm == 'focalclick':
        original = adapter.merge
        def merge(after, before, y, x):
            if bool(after[y, x]) == bool(before[y, x]):
                adapter.diagnostics['zero_component_guard_events'] += 1
            return guarded_merge(original, after, before, y, x)
        adapter.merge = merge
    adapter.correction_specification = expected
    return adapter
