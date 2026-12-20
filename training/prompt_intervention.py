"""One fixed change after the original static builder consumes its RNG."""
from collections import Counter
import numpy as np
from evaluation.iterative_click_policy import select_correction_click


SETS = ("none", "click_1", "click_3", "click_5", "box")


class StaticPromptOverride:
    def __init__(self, builder, *, on=True, observer=None):
        self.builder=builder
        self.enabled=on
        self.observer=observer
        self.round=0
        self.counts=Counter()

    def build(self, mask, *, setting, deterministic, prompt_sources):
        raw=self.builder.build(mask,setting=setting,deterministic=deterministic,prompt_sources=prompt_sources)
        self.round+=1
        if setting not in SETS or self.round not in (1,2,3):
            raise ValueError('Unexpected static schedule event')
        self.counts[f'r{self.round}_{setting}']+=1
        result=raw
        points=[]
        if self.enabled and self.round==1 and setting.startswith('click_'):
            self.counts['first_point_batches']+=1
            self.counts['first_point_slices']+=len(mask)
            truth=mask[:,0].numpy().astype(bool)
            auto=prompt_sources['auto_pred'][:,0].numpy().astype(bool)
            chosen=[select_correction_click(g,a) for g,a in zip(truth,auto,strict=True)]
            if any(x is not None for x in chosen):
                self.counts['first_batches_changed']+=1
                result=raw.clone()
            for i,click in enumerate(chosen):
                if click is None:
                    self.counts['first_fallback_slices']+=1
                    points.append(None)
                    continue
                self.counts['first_replaced_slices']+=1
                self.counts['first_signed_positive' if click.label else 'first_signed_negative']+=1
                channel=0 if click.label else 1
                result[i].zero_()
                # Original renderer is a deterministic NumPy Gaussian max, no RNG call.
                heat=self.builder.click_simulator.render_gaussian_map(truth[i].shape,[click.point_yx])
                result[i,channel].copy_(result.new_tensor(heat))
                points.append((click.y,click.x,click.label))
        if self.observer is not None:
            self.observer(self.round,setting,raw,result,points)
        return result


def wrap_static_batch(original):
    def wrapped(model,batch,**kwargs):
        assert kwargs['arm']=='static'
        proxy=StaticPromptOverride(kwargs['builder'])
        kwargs['builder']=proxy
        values=original(model,batch,**kwargs)
        assert proxy.round==3
        return {**values,**proxy.counts}
    return wrapped
