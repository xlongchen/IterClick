"""Project PET/CT adapters for independently installed upstream libraries.

Use a separate process per baseline. The three isegm implementations share a
module name. Load only the upstream revision and initialization documented for
the selected model. No third-party source or model is bundled.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from evaluation.additional_click_adapters import auto_logits
from evaluation.click_baseline_corrected_inference import VERSION, apply_correction
from evaluation.scribbleprompt_collision_v2 import apply as resolve_collisions
from .petct import expand_scribble_input

PUBLIC_DIGEST = json.loads(Path(__file__).with_name("initial_sha256.json").read_text())
EPOCHS = {2026: 54, 2027: 50, 2028: 57}
MILESTONES = {2026: [44, 50], 2027: [41, 46], 2028: [46, 53]}


def _public_state(arm, initial):
    # The published isegm files contain pickled architecture configurations.
    # Only load byte-for-byte matched, independently trusted public artifacts.
    with Path(initial).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != PUBLIC_DIGEST[arm]:
            raise ValueError("Unexpected public initialization for " + arm)
        stream.seek(0)
        return torch.load(stream, map_location="cpu",
                          weights_only=arm in ("focuscut", "scribbleprompt"))


def _check_state(model, state, unused=()):
    loaded = model.load_state_dict(state, strict=not unused)
    if loaded.missing_keys or set(loaded.unexpected_keys) != set(unused):
        raise ValueError("Unexpected state keys")
    for name, tensor in model.state_dict().items():
        if not torch.equal(tensor.cpu(), state[name]):
            raise ValueError("Tensor mismatch: " + name)


class Isegm:
    def __init__(self, arm, state):
        from isegm.utils.serialization import load_model
        from isegm.inference.predictors import get_predictor

        self.arm = arm
        self.diagnostics = Counter()
        model = (load_model(state["config"], False) if arm == "simpleclick"
                 else load_model(state["config"]))
        # Exactly two released FocalClick tensors belong to a disabled branch.
        unused = {"refiner.feature_gate.0.weight", "refiner.feature_gate.0.bias"}
        _check_state(model, state["state_dict"], unused if arm == "focalclick" else ())
        if not model.with_prev_mask:
            raise ValueError("Missing previous mask support")
        self.model = model.cuda().eval()
        if arm == "focalclick":
            from isegm.inference.evaluation import Progressive_Merge
            self.merge = Progressive_Merge
            self.predictor = get_predictor(
                model, "FocalClick", torch.device("cuda"), prob_thresh=.5,
                infer_size=256, focus_crop_r=1.4, with_flip=False,
                zoom_in_params={"target_size": 400, "expansion_ratio": 1.4})
        else:
            zoom = (dict(target_size=400, skip_clicks=1, expansion_ratio=1.4)
                    if arm == "ritm" else dict(target_size=(448, 448), skip_clicks=-1))
            self.predictor = get_predictor(
                model, "NoBRS", torch.device("cuda"), prob_thresh=.5,
                with_flip=True, zoom_in_params=zoom)

    def start(self, image, initial):
        from isegm.inference.clicker import Clicker

        self.clicker = Clicker()
        self.predictor.set_input_image(image)
        prior = initial.astype(np.float32)
        if self.arm == "focalclick":
            self.predictor.set_prev_mask(prior)
        else:
            self.predictor.prev_prediction = torch.from_numpy(prior)[None, None].cuda()
        if not np.array_equal(self.predictor.prev_prediction[0, 0].cpu().numpy(), initial):
            raise ValueError("Initial Auto state changed")

    def predict(self, click, before):
        from isegm.inference.clicker import Click

        self.clicker.add_click(Click(is_positive=bool(click.label), coords=click.point_yx))
        probability = self.predictor.get_prediction(self.clicker)
        if probability.shape != before.shape or not np.isfinite(probability).all():
            raise FloatingPointError("Invalid native probability output")
        after = probability > .5
        if self.arm == "focalclick":
            after = self.merge(after, before, click.y, click.x)
            # Only ZoomIn receives the merged state. Keep native probability feedback.
            self.predictor.transforms[0]._prev_probs = after[None, None]
        return after


class FocusCut:
    def __init__(self, state):
        import inference
        from model.hrcnet_base.my_net import MyNet

        self.inference = inference
        model = MyNet(output_stride=16, if_sync_bn=False, special_lr=1.0, size=384,
                      aux_parameter={"backbone": "resnet50", "pretrained": False})
        _check_state(model, state)
        self.model = model.cuda().eval()
        self.params = dict(zoom_in=0, eval_resize_mode=0, eval_size=384, hr_size=384,
                           point_map_mode="dist_src", no_norm=False, eval_flip=False,
                           pred_tsh=.5, hr_val_setting=dict(fv=-1, pfs=3, if_fast=False))

    def start(self, image, initial):
        self.points, self.hr_points = [], []
        self.clicker = SimpleNamespace(gt_mask=None)
        self.sample = dict(img=image * 255., pre_pred=initial.astype(np.uint8),
                           meta=dict(id="inference", source_size=np.asarray(initial.shape[::-1])))

    def predict(self, click, before):
        self.points.append((click.x, click.y, click.label))
        seq = np.asarray(self.points, dtype=np.int64)
        if len(seq) == 1:
            # Native first-click warm-up is stateful and precedes the recorded pass.
            self.inference.predict_wo(self.params, self.model, self.sample, seq)
        pred, prob = self.inference.predict_wo(self.params, self.model, self.sample, seq)
        if len(seq) > 1:
            radius, enabled = self.inference.cal_expand_r_new_final(seq[-1], before, pred)
            if enabled:
                self.hr_points.append(dict(point_num=len(seq), pt_hr=seq[-1], expand_r=radius,
                                           pre_pred_hr=None, seq_points_hr=None,
                                           hr_result_src=None, hr_result_count_src=None))
        if self.hr_points:
            pred = self.inference.predict_hr_new_final(
                self.params, self.model, self.sample, seq, self.hr_points, pred=pred, result=prob)
        if pred.shape != before.shape or not np.isfinite(pred).all():
            raise FloatingPointError("Invalid FocusCut mask")
        return pred.astype(bool)


class Scribble:
    def __init__(self, state):
        from scribbleprompt.models.network import UNet

        # Same network as the v1 nf192 wrapper. Avoid implicit checkpoint lookup.
        model = UNet(in_channels=5, out_channels=1, features=[192] * 4)
        _check_state(model, state)
        self.model = model.cuda().eval()

    def start(self, image, initial):
        self.shape = initial.shape
        self.points, self.labels = [], []
        self.clicker = SimpleNamespace(gt_mask=None)
        source = torch.from_numpy(image[..., :2].copy()).permute(2, 0, 1)[None].cuda()
        prior = torch.from_numpy(auto_logits(initial))[None, None].cuda()
        self.image = F.interpolate(source, size=(128, 128), mode="bilinear", align_corners=False)
        self.last_logits = F.interpolate(prior, size=(128, 128), mode="bilinear", align_corners=False)


def initialize(arm, initial):
    state = _public_state(arm, initial)
    if arm == "focuscut":
        return FocusCut(state)
    if arm == "scribbleprompt":
        return Scribble(state)
    return Isegm(arm, state)


def trained_adapter(arm, initial, checkpoint, seed):
    adapter = initialize(arm, initial)
    if arm == "scribbleprompt":
        expand_scribble_input(adapter.model)
    if checkpoint["epoch"] != EPOCHS[seed]:
        raise ValueError("Expected the specified seed's final baseline epoch")
    _check_state(adapter.model, checkpoint["model"])
    adapter.model.eval().requires_grad_(False)
    if arm == "scribbleprompt":
        return resolve_collisions(adapter)
    if arm == "focuscut":
        return adapter
    return apply_correction(adapter, dict(version=VERSION, full_frame_from_first=True,
                                         zero_component_guard=arm == "focalclick", threshold=.5))
