import copy
import pytest
import torch
from prompts import PromptMapBuilder
from prompts.click_simulator import ClickPromptSimulator
from training.p018_negative_rng import independent_negative_rng, negative_seed


@pytest.mark.parametrize('seed', [2026, 2027, 2028])
@pytest.mark.parametrize('mixed', [False, True])
def test_positive_stream_is_identical_with_negative_sampling(seed, mixed):
    config = {'positive_source': 'mixed', 'positive_source_mix': {'auto_fn': .7, 'mask': .3} if mixed else {'mask': 1.},
              'negative_clicks': 0, 'negative_source': 'auto_fp', 'negative_fallback_to_ring': True}
    mask = torch.zeros(2, 1, 32, 32); mask[:, :, 8:22, 9:24] = 1
    fn = mask.clone(); fn[:, :, 12:] = 0
    fp = torch.zeros_like(mask); fp[0, :, 2:6, 2:6] = 1
    a = PromptMapBuilder(config, seed=seed)
    config_b = copy.deepcopy(config); config_b['negative_clicks'] = 1
    b = PromptMapBuilder(config_b, seed=seed)
    with independent_negative_rng(seed):
        for i in range(40):
            sources = {'auto_fn': fn if i % 2 else torch.zeros_like(fn), 'auto_fp': fp}
            p = a.build(mask, setting=f'click_{[1,3,5][i%3]}', prompt_sources=sources)
            q = b.build(mask, setting=f'click_{[1,3,5][i%3]}', prompt_sources=sources)
            assert torch.equal(p[:, 0], q[:, 0])
            assert a.click_simulator.rng.getstate() == b.click_simulator.rng.getstate()
            assert p[:, 1].max() == 0
            for k in range(2):
                y, x = divmod(int(q[k, 1].argmax()), 32)
                assert mask[k, 0, y, x] == 0
                if k == 0: assert fp[k, 0, y, x] == 1


def test_patch_is_reversible_even_on_error():
    original = ClickPromptSimulator.sample_negative_points
    with pytest.raises(RuntimeError):
        with independent_negative_rng(2026):
            raise RuntimeError('test')
    assert ClickPromptSimulator.sample_negative_points is original
    assert negative_seed(2026) != negative_seed(2027)
