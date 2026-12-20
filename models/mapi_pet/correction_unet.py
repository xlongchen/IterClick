"""P021 current-mask conditioning; original PromptUNet remains unchanged."""
from __future__ import annotations

import torch
from .prompt_unet import PromptUNet, build_prompt_unet


class MaskConditionedUNet(PromptUNet):
    def __init__(self, **kwargs):
        if kwargs.pop('image_channels', 2) != 2:
            raise ValueError('P021 requires exactly PET and CT image channels')
        super().__init__(image_channels=3, **kwargs)

    def forward(self, image, prompt, current_mask):
        if image.ndim != 4 or image.shape[1] != 2:
            raise ValueError('Expected PET/CT [B,2,H,W]')
        if current_mask.shape != image[:, :1].shape:
            raise ValueError('Current mask must match [B,1,H,W] without resizing')
        return super().forward(torch.cat((image, current_mask.detach().to(image)), dim=1), prompt)


def build_correction_model(config, with_mask):
    if not with_mask:
        return build_prompt_unet(config)
    return MaskConditionedUNet(**config['model'])


def load_initial_state(model, original_state, with_mask):
    state = {k.removeprefix('module.'): v for k, v in original_state.items()}
    if with_mask:
        key = 'inc.block.0.weight'
        old = state[key]
        expanded = torch.zeros_like(model.state_dict()[key])
        if expanded.shape[1] != old.shape[1] + 1:
            raise ValueError('Unexpected input-channel expansion')
        # Original: PET, CT, prompt features. New: PET, CT, mask, prompt features.
        expanded[:, :2] = old[:, :2]
        expanded[:, 3:] = old[:, 2:]
        state[key] = expanded
    model.load_state_dict(state, strict=True)


def predict_logits(model, image, prompt, current_mask, with_mask):
    return model(image, prompt, current_mask) if with_mask else model(image, prompt)
