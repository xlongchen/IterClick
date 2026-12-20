"""Versioned collision canonicalization, preserving all other trained settings."""
import types
import torch
import torch.nn.functional as F
from evaluation.click_reliability_policy import unique_scaled_points


def official_dual_input(adapter):
    from scribbleprompt.models.unet import prepare_inputs
    xy, labels = unique_scaled_points(adapter.points, adapter.labels, adapter.shape)
    native = prepare_inputs(dict(img=adapter.image[:, :1],
        point_coords=torch.as_tensor(xy[None], device='cuda'),
        point_labels=torch.as_tensor(labels[None], device='cuda'), mask_input=adapter.last_logits))
    return torch.cat((adapter.image, native[:, 1:]), 1)


def apply(adapter):
    def predict(self, click, before):
        self.points.append((int(click.y), int(click.x))); self.labels.append(int(click.label))
        tensor = official_dual_input(self)
        logits = self.model(tensor)
        assert logits.shape == (1, 1, 128, 128) and torch.isfinite(logits).all()
        self.last_logits = logits.detach()
        return F.interpolate(logits.sigmoid(), size=self.shape, mode='bilinear', align_corners=False)[0, 0].cpu().numpy() > .5
    adapter.predict = types.MethodType(predict, adapter)
    return adapter
