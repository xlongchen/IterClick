import random
import numpy as np
import pytest
import torch

from models.mapi_pet.correction_unet import build_correction_model, load_initial_state
from prompts.click_simulator import ClickPromptConfig, ClickPromptSimulator
from training.p021_correction import EpochDataset, next_prompts, validate_auto


def config():
    return {'model':{'image_channels':2,'prompt_channels':4,'prompt_embed_channels':2,
                     'out_channels':1,'base_channels':2,'dropout':0.0}}


def test_expansion_preserves_function_and_all_old_weights():
    torch.set_num_threads(1)
    torch.manual_seed(100)
    original = build_correction_model(config(),False).eval()
    conditioned = build_correction_model(config(),True).eval()
    load_initial_state(conditioned,original.state_dict(),True)
    image,prompt = torch.randn(2,2,32,32),torch.rand(2,4,32,32)
    current = (torch.rand(2,1,32,32)>.5).float().requires_grad_()
    actual = conditioned(image,prompt,current)
    torch.testing.assert_close(actual,original(image,prompt),rtol=1e-5,atol=1e-6)
    assert not conditioned.inc.block[0].weight[:,2].detach().count_nonzero()
    for key,value in original.state_dict().items():
        if key!='inc.block.0.weight':
            assert torch.equal(value,conditioned.state_dict()[key])
    actual.sum().backward()
    assert current.grad is None
    assert conditioned.inc.block[0].weight.grad[:,2].abs().sum()>0
    with pytest.raises(ValueError,match='Current mask'):
        conditioned(image,prompt,current[:,:,:16])


def test_negative_only_start_no_gt_mask_return_and_stop():
    truth = np.zeros((2,32,32),bool)
    truth[0,4:8,4:8] = True
    states = truth.copy()
    states[0,16:24,16:24] = True
    original = states.copy()
    histories,stopped = [[],[]],[False,False]
    renderer = ClickPromptSimulator(ClickPromptConfig(sigma=2))
    prompt,active = next_prompts(truth,states,histories,stopped,renderer)
    assert active==[0] and histories[0][0].label==0
    assert prompt[0,0].sum()==0 and prompt[0,1].max()==1
    assert stopped==[False,True] and not histories[1]
    np.testing.assert_array_equal(states,original)
    # Correct prediction ends the sequence without inventing another point.
    states[0] = truth[0]
    prompt2,active2 = next_prompts(truth,states,histories,stopped,renderer)
    assert active2==[] and stopped==[True,True]
    np.testing.assert_array_equal(prompt,prompt2)


def test_auto_validation_rejects_reconstructed_or_mismatched_prediction():
    truth = torch.zeros(1,1,8,8)
    truth[:,:,2:5,2:5]=1
    auto = truth.clone();auto[:,:,2,2]=0
    batch = {'mask':truth,'prompt_source_masks':{'auto_pred':auto,'auto_fn':truth-auto,'auto_fp':torch.zeros_like(auto)}}
    validate_auto(batch)
    batch['prompt_source_masks']['auto_pred']=truth
    with pytest.raises(ValueError,match='Saved FN'):
        validate_auto(batch)


def test_augmentations_do_not_depend_on_other_arm_rng_consumption():
    class Toy:
        sample_ids=['a','b']
        def __len__(self): return 2
        def __getitem__(self,index): return index,random.random(),random.random()
    a,b = EpochDataset(Toy(),2026,3),EpochDataset(Toy(),2026,3)
    first = a[1]
    for _ in range(19): random.random()
    before = random.getstate()
    assert b[1]==first and random.getstate()==before
    assert EpochDataset(Toy(),2026,4)[1]!=first
