"""Matched three-forward training batches and detached correction trajectories."""
from __future__ import annotations

import hashlib
import random
import numpy as np
import torch
from torch.utils.data import Dataset

from evaluation.iterative_click_policy import select_correction_click
from models.mapi_pet.correction_unet import predict_logits
from prompts.click_simulator import ClickPromptConfig, ClickPromptSimulator


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256('/'.join(map(str, parts)).encode()).digest()[:8], 'big') % (2**32)


class EpochDataset(Dataset):
    """Same per-sample augmentation across arms, independent of prompt RNG use."""
    def __init__(self, dataset, seed, epoch):
        self.dataset, self.seed, self.epoch = dataset, seed, epoch

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        state = random.getstate()
        random.seed(stable_seed('augment', self.seed, self.epoch, self.dataset.sample_ids[index]))
        try:
            return self.dataset[index]
        finally:
            random.setstate(state)


def validate_auto(batch):
    truth = batch['mask'][:, 0].numpy().astype(bool)
    sources = batch['prompt_source_masks']
    auto = sources['auto_pred'][:, 0].numpy().astype(bool)
    if not np.array_equal(sources['auto_fn'][:, 0].numpy().astype(bool), truth & ~auto):
        raise ValueError('Saved FN disagrees with actual Auto prediction')
    if not np.array_equal(sources['auto_fp'][:, 0].numpy().astype(bool), auto & ~truth):
        raise ValueError('Saved FP disagrees with actual Auto prediction')
    return truth, auto


def next_prompts(truth, states, histories, stopped, renderer):
    """GT is used by the click simulator only, never returned as a mask input."""
    output = np.zeros((len(truth), 4, *truth.shape[-2:]), dtype=np.float32)
    active = []
    for i in range(len(truth)):
        if not stopped[i]:
            click = select_correction_click(truth[i], states[i], used_points=[c.point_yx for c in histories[i]])
            if click is None:
                stopped[i] = True
            else:
                histories[i].append(click)
                active.append(i)
        for label, channel in ((1, 0), (0, 1)):
            points = [c.point_yx for c in histories[i] if c.label == label]
            output[i, channel] = renderer.render_gaussian_map(truth.shape[-2:], points)
    return output, active


def train_batch(model, batch, *, arm, seed, epoch, builder, schedule_rng, config, optimizer, scaler, loss_fn):
    device = next(model.parameters()).device
    image, target = batch['image'].to(device), batch['mask'].to(device)
    truth, auto = validate_auto(batch)
    states, histories = auto.copy(), [[] for _ in auto]
    hold = [stable_seed('hold', seed, epoch, sample) / 2**32 < .1 for sample in batch['id']]
    stopped = list(hold)
    with_mask = arm == 'seq_mask'
    renderer = ClickPromptSimulator(ClickPromptConfig(sigma=float(config['prompt']['sigma'])))
    schedule = config['prompt']['train_schedule']
    optimizer.zero_grad(set_to_none=True)
    losses, labels = [], []
    for round_index in range(3):
        if arm == 'static':
            setting = schedule_rng.choices(schedule, weights=[x['weight'] for x in schedule], k=1)[0]['setting']
            prompt = builder.build(batch['mask'], setting=setting, deterministic=False,
                                   prompt_sources=batch['prompt_source_masks']).to(device)
            active = []
        else:
            prompt_np, active = next_prompts(truth, states, histories, stopped, renderer)
            prompt = torch.from_numpy(prompt_np).to(device)
            if round_index == 0:
                labels = [histories[i][0].label if histories[i] else -1 for i in range(len(truth))]
        current = torch.from_numpy(states[:, None].astype(np.float32)).to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            logits = predict_logits(model, image, prompt, current, with_mask)
            loss = loss_fn(logits.float(), target)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss')
        scaler.scale(loss / 3).backward()
        losses.append(float(loss.detach()))
        predicted = (logits.detach().float().sigmoid() >= .5)[:, 0].cpu().numpy()
        for i in active:
            states[i] = predicted[i]
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return {'loss': sum(losses) / 3, 'first_positive': labels.count(1), 'first_negative': labels.count(0),
            'no_click_episode': sum(hold) if arm != 'static' else 0,
            'initial_no_error': int(np.all(truth == auto, axis=(1, 2)).sum()),
            'amp_skipped': int(scaler.get_scale() < previous_scale)}
