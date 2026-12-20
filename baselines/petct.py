"""PET/CT correction adaptation of five pinned interactive baselines.

Native architectures, prompt representations and losses are retained. Training
episodes start at the shared Auto, so this is an explicitly adapted recipe, not
an assertion that the original natural-image training protocol was reproduced.
"""
from __future__ import annotations

import hashlib
import random
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F


SIZES = dict(focalclick=256, simpleclick=448, ritm=400, focuscut=384, scribbleprompt=128)


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256('/'.join(map(str, parts)).encode()).digest()[:4], 'big')


class TrainingDataset(torch.utils.data.Dataset):
    """Every authorized slice exactly once per epoch; no lesion-size filtering."""
    def __init__(self, base, epoch, seed=2026):
        self.base, self.epoch, self.seed = base, epoch, seed

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        s = self.base[i]
        image, truth = s['image'], s['mask']
        auto = s['prompt_source_masks']['auto_pred']
        if not torch.equal(s['prompt_source_masks']['auto_fn'].bool(), truth.bool() & ~auto.bool()):
            raise ValueError('Training Auto/FN identity mismatch')
        if not torch.equal(s['prompt_source_masks']['auto_fp'].bool(), auto.bool() & ~truth.bool()):
            raise ValueError('Training Auto/FP identity mismatch')
        rng = random.Random(stable_seed('petct-training', self.seed, self.epoch, i))
        for dim in (1, 2):
            if rng.random() < .5:
                image, truth, auto = [x.flip(dim) for x in (image, truth, auto)]
        # Both modalities are preserved. All models receive the same information.
        image = ((image + 1.6) / 3.2).clamp(0, 1)
        return dict(image=image, truth=truth, auto=auto, index=i)


def resize(x, size, mask=False):
    return F.interpolate(x, size=(size, size), mode='nearest' if mask else 'bilinear',
                         **({} if mask else {'align_corners': False}))


def next_points(truth, prediction, histories, rng):
    """Native ITER-M style random interior error clicks, without repeated pixels.

    Coordinate generation receives truth. Model-forward functions never do.
    """
    target = truth.detach().cpu().numpy()[:, 0] > .5
    pred = prediction.detach().float().cpu().numpy()[:, 0] > .49
    for y, z, history in zip(target, pred, histories):
        fields = []
        for error in (y & ~z, ~y & z):
            dt = cv2.distanceTransform(np.pad(error.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            for py, px, _ in history:
                dt[py, px] = 0
            fields.append(dt)
        positive = fields[0].max() > fields[1].max()
        dt = fields[0 if positive else 1]
        candidates = np.argwhere(dt > max(f.max() for f in fields) / 2)
        if len(candidates):
            py, px = candidates[rng.randrange(len(candidates))]
            history.append((int(py), int(px), int(positive)))
    return histories


def isegm_points(histories, device, capacity=24):
    points = torch.full((len(histories), 2 * capacity, 3), -1., device=device)
    for i, history in enumerate(histories):
        counts = [0, 0]
        for order, (y, x, label) in enumerate(history):
            group = 0 if label else 1
            if counts[group] == capacity:
                raise ValueError('Point capacity exceeded')
            points[i, group * capacity + counts[group]] = points.new_tensor([y, x, order])
            counts[group] += 1
    return points


def onehot_points(histories, size, device):
    maps = torch.zeros(len(histories), 2, size, size, device=device)
    for i, history in enumerate(histories):
        for y, x, label in history:
            maps[i, 0 if label else 1, y, x] = 1
    return maps


def distance_points(histories, size, device):
    maps = np.full((len(histories), 2, size, size), 255., np.float32)
    from scipy.ndimage import distance_transform_edt
    for i, history in enumerate(histories):
        for label in (1, 0):
            pts = [(y, x) for y, x, lab in history if lab == label]
            if pts:
                a = np.ones((size, size), np.uint8)
                for y, x in pts:
                    a[y, x] = 0
                maps[i, 1-label] = np.minimum(distance_transform_edt(a), 255)
    return torch.from_numpy(maps).to(device)


def expand_scribble_input(model):
    """W(image) -> W(PET)/2 + W(CT)/2; all prompt weights stay exact."""
    old = model.downs[0].conv[0]
    assert old.in_channels == 5
    new = torch.nn.Conv2d(6, old.out_channels, old.kernel_size, old.stride, old.padding,
                          bias=old.bias is not None).to(old.weight.device)
    with torch.no_grad():
        new.weight[:, 0] = old.weight[:, 0] / 2
        new.weight[:, 1] = old.weight[:, 0] / 2
        new.weight[:, 2:] = old.weight[:, 1:]
        if old.bias is not None:
            new.bias.copy_(old.bias)
    model.downs[0].conv[0] = new
    model.in_channels = 6
    return old, new


def focal_dice(logits, target):
    """Binary specialization of pinned ScribblePrompt/Pylot FocalDiceLoss.

    Gamma=20; eps/smooth=1e-7; squared Dice denominator. Each image is reduced
    separately before batch mean, as in the upstream training configuration.
    """
    p = logits.float().sigmoid().flatten(1)
    y = target.float().flatten(1)
    focal = -(y * (p + 1e-7).log() * (1-p)**20 + (1-y) * (1-p+1e-7).log() * p**20).mean(1)
    dice = (2*(p*y).sum(1) + 1e-7) / (p.square().sum(1) + y.square().sum(1) + 1e-7).clamp_min(1e-7)
    return (focal + 1-dice).mean()


def native_roi_methods():
    """Use upstream ROI and trimap methods on the already selected slices."""
    from isegm.data.base import ISDataset
    names = ("sampling_roi_full_object", "sampling_roi_on_boundary", "get_trimap")
    return {name: getattr(ISDataset, name) for name in names}


class BaselineTrainer:
    def __init__(self, plan, arm):
        self.arm, self.plan = arm, plan
        self.size = SIZES[arm]
        self.counts = Counter()
        from baselines.native import initialize
        self.adapter = initialize(arm, plan['initial'])
        self.model = self.adapter.model
        self.load_info = {}
        for p in self.model.parameters():
            p.requires_grad_(True)
        if arm == 'scribbleprompt':
            old, new = expand_scribble_input(self.model)
            x = torch.linspace(0, 1, 2*6*16*16, device='cuda').reshape(2, 6, 16, 16)
            with torch.no_grad():
                expected = old(torch.cat((x[:, :2].mean(1, keepdim=True), x[:, 2:]), 1))
                actual = new(x)
                error = (expected-actual).abs().max().item()
                if error > 2e-5:
                    raise ValueError('Dual modality expansion mismatch')
            self.load_info['dual_modality_expansion_max_abs_error'] = error
            self.load_info['input_mapping'] = 'PET,CT,zero_box,positive_points,negative_points,previous_logits'
        if arm in ('focalclick', 'simpleclick', 'ritm'):
            from isegm.model.losses import NormalizedFocalLossSigmoid, SigmoidBinaryCrossEntropyLoss
            self.main_loss = NormalizedFocalLossSigmoid(alpha=.5, gamma=2)
            self.aux_loss = SigmoidBinaryCrossEntropyLoss()
        if arm == 'focalclick':
            from isegm.model.losses import WFNL
            self.refine_loss = WFNL(alpha=.5, gamma=2)
            self.roi_methods = native_roi_methods()
        settings = plan['training']['methods'][arm]
        if arm == 'focuscut':
            self.optimizer = torch.optim.SGD(self.model.get_train_params_lr(settings['lr']),
                                             lr=settings['lr'], momentum=.9, weight_decay=5e-4)
        else:
            # Native per-parameter LR multipliers, if supplied by the architecture.
            groups = {}
            for p in self.model.parameters():
                mult = float(getattr(p, 'lr_mult', 1.))
                groups.setdefault(mult, []).append(p)
            self.optimizer = torch.optim.Adam([{'params': ps, 'lr': settings['lr']*m} for m, ps in groups.items()],
                                               lr=settings['lr'], betas=(.9, .999), eps=1e-8)
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer,
            milestones=plan['training'].get('milestones', [44, 50]), gamma=.1)
        # Float32 avoids hidden AMP skipped updates; precision is held fixed.
        self.model.train()

    def _focus_input(self, rgb, prior, histories, suffix=''):
        maps = distance_points(histories, rgb.shape[-1], rgb.device)
        mean = rgb.new_tensor([.485, .456, .406])[None, :, None, None]
        std = rgb.new_tensor([.229, .224, .225])[None, :, None, None]
        return {'img'+suffix: (rgb-mean)/std, 'pre_pred'+suffix: prior,
                'pos_map_dist_src'+suffix: maps[:, :1], 'neg_map_dist_src'+suffix: maps[:, 1:]}

    def _global(self, image, prior, histories):
        # Truth is deliberately absent from this interface.
        if self.arm == 'scribbleprompt':
            maps = onehot_points(histories, self.size, image.device)
            return self.model(torch.cat((image, torch.zeros_like(prior), maps, prior), 1))
        rgb = torch.cat((image, image.mean(1, keepdim=True)), 1)
        if self.arm == 'focuscut':
            return self.model.wo_forward(self._focus_input(rgb, (prior > .5).float(), histories))
        return self.model(torch.cat((rgb, prior), 1), isegm_points(histories, image.device))

    def _focal_refinement(self, image, truth, output, histories):
        targets = truth.detach().cpu().numpy()[:, 0]
        full_points = isegm_points(histories, image.device)
        crop_images, crop_masks, crop_trimaps, crop_points, boxes = [], [], [], [], []
        rgb = torch.cat((image, image.mean(1, keepdim=True)), 1)
        for i, mask in enumerate(targets):
            if not mask.any():
                y1, x1, y2, x2 = 0, 0, self.size, self.size
            else:
                name = ('sampling_roi_on_boundary' if mask.sum() >= 3600 and np.random.rand() < .4
                        else 'sampling_roi_full_object')
                y1, x1, y2, x2 = self.roi_methods[name](None, mask)
                y1, x1 = max(0, int(y1)), max(0, int(x1))
                y2, x2 = min(self.size, int(y2)), min(self.size, int(x2))
                if y2 <= y1 or x2 <= x1:
                    raise ValueError('Invalid native refinement ROI')
            crop_images.append(resize(rgb[i:i+1, :, y1:y2, x1:x2], self.size))
            crop_masks.append(resize(truth[i:i+1, :, y1:y2, x1:x2], self.size, mask=True))
            trimap = torch.from_numpy(self.roi_methods['get_trimap'](None, mask))[None].to(image.device)
            crop_trimaps.append(resize(trimap[:, :, y1:y2, x1:x2], self.size, mask=True))
            pts = full_points[i].clone()
            valid = pts[:, 2] >= 0
            pts[valid, 0] = (pts[valid, 0]-y1)*self.size/(y2-y1)
            pts[valid, 1] = (pts[valid, 1]-x1)*self.size/(x2-x1)
            crop_points.append(pts)
            boxes.append(image.new_tensor([[x1, y1, x2, y2]]))
        refined = self.model.refine(torch.cat(crop_images), torch.stack(crop_points),
                                    output['feature'], output['instances'], boxes)
        masks, trimaps = torch.cat(crop_masks), torch.cat(crop_trimaps)
        self.counts['supervised_refinement_batch_forwards'] += 1
        return (self.refine_loss(refined['instances_refined'].float(), masks, trimaps).mean()
                + F.binary_cross_entropy_with_logits(refined['trimap'].float(), trimaps))

    def _focus_refinement(self, image, truth, prior, histories):
        # Focus crops follow the most recent error click; masks come from detached
        # predictions, never from perturbed GT. This adaptation is in the plan.
        rgb = torch.cat((image, image.mean(1, keepdim=True)), 1)
        images, priors, masks, cropped_histories = [], [], [], []
        for i, history in enumerate(histories):
            cy, cx = history[-1][:2] if history else (self.size//2, self.size//2)
            radius = random.randint(self.size//8, self.size//3)
            y1, x1 = max(0, cy-radius), max(0, cx-radius)
            y2, x2 = min(self.size, cy+radius+1), min(self.size, cx+radius+1)
            images.append(resize(rgb[i:i+1, :, y1:y2, x1:x2], self.size))
            priors.append(resize(prior[i:i+1, :, y1:y2, x1:x2], self.size, mask=True))
            masks.append(resize(truth[i:i+1, :, y1:y2, x1:x2], self.size, mask=True))
            cropped_histories.append([(min(self.size-1, int((y-y1)*self.size/(y2-y1))),
                                       min(self.size-1, int((x-x1)*self.size/(x2-x1))), label)
                                      for y, x, label in history if y1 <= y < y2 and x1 <= x < x2])
        data = self._focus_input(torch.cat(images), torch.cat(priors), cropped_histories, '_hr')
        logits = self.model.hr_forward(data)
        self.counts['supervised_refinement_batch_forwards'] += 1
        return F.binary_cross_entropy_with_logits(logits.float(), torch.cat(masks))

    def step(self, batch, rng, debug=False):
        image = resize(batch['image'].cuda(), self.size)
        truth = resize(batch['truth'].cuda(), self.size, mask=True)
        prior = resize(batch['auto'].cuda(), self.size, mask=True)
        histories = [[] for _ in image]
        next_points(truth, prior, histories, rng)
        self.optimizer.zero_grad(set_to_none=True)
        self.model.train()
        losses = []
        if self.arm == 'scribbleprompt':
            prior = torch.logit(prior.clamp(1e-4, 1-1e-4))
            for round_index in range(5):
                logits = self._global(image, prior, histories)
                loss = focal_dice(logits, truth)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite ScribblePrompt loss')
                (loss/5).backward()
                losses.append(float(loss.detach()))
                self.counts['supervised_global_batch_forwards'] += 1
                prior = logits.detach()
                if round_index < 4:
                    next_points(truth, prior.sigmoid(), histories, rng)
        else:
            warmups = 3 if debug else rng.randint(0, 3)
            with torch.no_grad():
                self.model.eval()
                for _ in range(warmups):
                    output = self._global(image, prior, histories)
                    logits = output['instances'] if isinstance(output, dict) else output
                    prior = logits.sigmoid().detach()
                    self.counts['auxiliary_state_batch_forwards'] += 1
                    next_points(truth, prior, histories, rng)
            self.model.train()
            # Native ITER-M previous-mask dropout; never changes the GT target.
            if self.arm in ('focalclick', 'simpleclick', 'ritm'):
                for i in range(len(image)):
                    if rng.random() < .2:
                        prior[i] = 0
            output = self._global(image, prior, histories)
            if self.arm == 'focuscut':
                loss = F.binary_cross_entropy_with_logits(output.float(), truth)
                loss = loss + self._focus_refinement(image, truth, prior, histories)
            else:
                loss = self.main_loss(output['instances'].float(), truth).mean()
                if self.arm in ('ritm', 'focalclick'):
                    loss = loss + .4*self.aux_loss(output['instances_aux'].float(), truth).mean()
                if self.arm == 'focalclick':
                    loss = loss + self._focal_refinement(image, truth, output, histories)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            losses.append(float(loss.detach()))
            self.counts['supervised_global_batch_forwards'] += 1
        grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float('inf'), error_if_nonfinite=True)
        if not torch.isfinite(grad) or grad <= 0:
            raise FloatingPointError('No finite nonzero gradient')
        if debug:
            self.last_gradients = {name: float(p.grad.detach().abs().sum()) for name, p in self.model.named_parameters()
                                   if p.grad is not None}
        self.optimizer.step()
        self.counts['optimizer_updates'] += 1
        self.counts['slice_presentations'] += len(image)
        self.counts['simulated_training_clicks'] += sum(map(len, histories))
        return dict(loss=sum(losses)/len(losses), gradient_norm=float(grad),
                    **{k: int(v) for k, v in self.counts.items()})
