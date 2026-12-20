# IterClick continuation training

The main model is the target-source, mask-conditioned arm. For the ablation,
cross both parent sources with all four continuation arms and all three seeds.
Each run starts independently from the corresponding epoch-30 parent. No
development or external scores enter checkpoint selection at this stage.

## Local data interface

Use only authorized data. Keep **all** split lists, inputs, predictions, model
files and intermediate results outside this checkout. The following paths are
relative to a private data root supplied as `--data-root`.

```text
images/<patient>/<slice>_PET.png
images/<patient>/<slice>_CT.png
images/<patient>/<slice>_mask.png
splits/train.txt
splits/val.txt
auto/<seed>/<split>/pred/<patient>/<slice>_pred.png
auto/<seed>/<split>/fn/<patient>/<slice>_fn.png
auto/<seed>/<split>/fp/<patient>/<slice>_fp.png
```

The split files list unique local slice keys, one per line without a file
extension. The prefix preceding the first underscore is the patient key.
Assign each patient to only one split. The keys and their order affect
augmentation, hold episodes and sampling. The paper used positive 2D slices,
13,436 from 387 patients for training and 3,980 from 97 for development.
The original split and patient data are excluded.

Supply spatially aligned grayscale 8-bit PNGs. The data loader resizes to
512 × 512 with bilinear image and nearest-neighbor mask interpolation.
It maps each intensity to `pixel / 255 * 3.2 - 1.6` and stacks PET before CT.
Provide binary masks encoded as 0/1 or 0/255. These instructions start at
the processed slice interface. Raw scanner conversion and registration are
outside this loader.

Prepare the Auto predictions, error maps and parent weights as described in
[Parent models](parents.md). The Auto cache uses numeric seed directories and
split names `train` and `val`. Training verifies the supplied false-negative
and false-positive masks against the reference and the same seed's Auto mask.
Error maps support training prompt sampling. The network never receives the
reference mask as a segmentation input.

## Four paired conditions

| Argument to `--arm` | Training prompts | Current mask input |
|---|---|---|
| `static` | Three independent batch-level draws | No |
| `replacement` | Static schedule with first-round point replacement | No |
| `seq_nomask` | Accumulated clicks from successive residuals | No |
| `seq_mask` | Accumulated clicks from successive residuals | Yes |

For static draws the probabilities for no prompt, one, three, five positive
points and a box are 5%, 40%, 40%, 10% and 5%. A point draw also requests
one negative point from Auto false positives, with a ring fallback. Positive
locations use the reference target for `gt_n1`. For `mix_n1` the per-point
weights are 0.7 for Auto false negatives and 0.3 for the target, renormalized
over available sources. These are sampling settings, not counts of unique
rendered points.

Replacement always builds the original prompt first to preserve random-number
consumption. For a point draw in the first round, replace the prompt with one
signed click from the current Auto error. Retain the original prompt if no
such error exists. Box and empty draws are unchanged. The second and third
draws use the original static procedure. The contrast changes the number,
polarity composition and spatial source of first-round points together.

Iterative training starts at the same seed's Auto mask. Per sample and epoch
there is a 10% chance of holding the click history empty for all three rounds.
If no new point is available, keep the previous state and history. All three
forwards contribute supervised loss even when no point is added. Positive
and negative click maps use Gaussian maxima with an 8-pixel standard deviation.
The two box channels stay zero. The prompt encoder produces eight channels.
The mask-conditioned model concatenates PET, CT, a detached binary mask and
these features for 11 input channels. The new mask channel starts with zero
weights. With no mask the first convolution receives 10 channels.

## Reproduce a continuation

Run from the checkout root. Use the same private `DATA` and `WORK` roots
as in [Parent models](parents.md).
The output directory of each new run must be unused.

```sh
seed=2026
source_name=gt_n1
arm=seq_mask
run="$WORK/continuations/$seed/$source_name/$arm"
python -m scripts.train_correction \
    --data-root "$DATA" --seed "$seed" --source "$source_name" --arm "$arm" \
    --parent "$WORK/parents/$seed/$source_name/last_checkpoint.pth" --output "$run"
```

Repeat for seeds 2026, 2027 and 2028. Use the same seed, parent and ordered
slice list for arms in a paired comparison. Independent random streams govern
the epoch order, per-slice flips, schedule, positive points, negative points
and boxes. The three rounds share weights. Each round contributes one third
of BCE with logits plus soft Dice loss before a single AdamW update attempt.
Ten epochs use batch size four, learning rate 0.00005, weight decay 0.0001
and CUDA mixed precision. The original split gives 33,590 **attempts**
and 100,770 supervised batch forwards. The run history reports updates
and skipped steps. The `--device cpu` option is for functional checks and
uses full precision.

Each run saves `last_checkpoint.pth` with model, optimizer and protocol
metadata plus a separate `training_history.json` with aggregate epoch counts.
Keep these artifacts private. Only load trusted local checkpoints.
The paired experimental setup cannot be reconstructed from public code
alone without the authorized inputs, their original ordering and matching
initialization chain.

## Added-update sensitivity in Figure 7

The matched extension uses the main `gt_n1`, `seq_mask` checkpoint for each
seed. The command below follows the preceding example.

```sh
python -m scripts.train_budget \
    --data-root "$DATA" --seed "$seed" \
    --checkpoint "$run/last_checkpoint.pth" --output "$WORK/continuations/$seed/extra_iterclick"
```

The extension restores the model **and** AdamW state, keeps the learning rate
and runs in FP32. It uses the same training order and per-index flips as the
FocusCut extension. The loader requires 13,436 training slices in batches of
four. Ten additional epochs give 33,590 **effective updates** without skips,
134,360 slice presentations and 100,770 supervised IterClick batch forwards.
The final checkpoint has `added_epochs=10`. This comparison matches added
updates and slice visits only. Initialization history, optimization, native
forwards and computational cost can differ between methods.

## Source correspondence and tests

The model files, prompt samplers, loss, independent negative RNG and
`training/p021_correction.py` retain the frozen P021 implementation.
The data loader resolves local paths, rejects malformed or duplicate slice
keys and uses an explicit validation split. The shared configuration in
`configs/iterclick.json` factors out paths, seeds and source-specific weights
from the 18 original P021 configurations. The replacement wrapper retains
the later frozen intervention and declares the five schedule names locally.
The two command-line drivers adapt the frozen training and added-update
loops for local use without the server scheduler, private inventories or
recovery logic. The latter uses the common `baselines.petct.TrainingDataset`.

Run the synthetic checks with `python -m pytest -q tests/test_train*.py`.
They cover prompt pairing, the no-error fallback, hold behavior, the
10-to-11-channel transition, three supervised forwards per update, both
normalization endpoints and restoration of the optimizer for the FP32
extension. Each integration test generates small temporary arrays.
