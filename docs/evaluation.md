# Paired evaluation and baseline adaptation

## Fixed-weight runs

Use the private, preprocessed layout in [training.md](training.md). The data root
contains a local validation split of reference-positive slices. The checkpoint
must match the arm, source and seed. Use a new path outside the checkout for
every run. The default output is aggregate JSON on stdout. Dice and attainment
are fractions, and the Dice array starts at budget zero.

```sh
python -m scripts.evaluate --data-root "$DATA" --seed 2026 \
  --arm iterclick --source gt_n1 --checkpoint "$CHECKPOINT" \
  --private-counts "$WORK/iterclick_2026.csv"
```

Omit `--private-counts` if no paired analysis is needed. These optional files
contain local identifiers, click information, transition cells and a digest of
the reference and Auto masks. Keep them in the authorized environment. See
[analysis.md](analysis.md) for checks and paired resampling. The evaluator
creates a counts file only on completion. A failed input, prediction or write
stops the run. Record the failure and investigate it before making comparisons.
Do not silently drop slices or select a better-performing subset.

- Use `--arm static`, `replacement`, `seq_nomask` or `seq_mask` for the same-network
  comparisons. The evaluator records `seq_mask` as `iterclick`. The main IterClick
  model uses `gt_n1`. Keep `mix_n1` results separate.
- Repeat for seeds 2026, 2027 and 2028. Hold the data, references, Auto and first
  signed click fixed across methods within each seed. Preserve the same patients
  across seeds. To assess position sensitivity, run each of
  `--policy random_interior` and `--policy jitter` with `--replicate 11`, 22 and 33.
  The default center policy takes replicate 0.
- To evaluate an already defined external set, use a separate root per dataset.
  Place the processed images and positive validation list there. Generate the
  same seed's Auto predictions with the development-selected Auto model, then
  reuse those predictions across all methods. Do not use these data to train
  models, choose weights or tune thresholds.

```sh
python -m scripts.prepare_parents --stage cache-val --data-root "$EXTERNAL" \
  --output "$WORK/parents" --seed 2026
python -m scripts.evaluate --data-root "$EXTERNAL" --seed 2026 \
  --arm iterclick --checkpoint "$CHECKPOINT"
```

The paper used GTV_Mass for STS (41 patients, 1,497 slices) and a technically
eligible NSCLC-Radiogenomics subset (10 patients, 140 slices). Both sets had
previous study use. Exact identities, mappings and medical images are excluded.
Use fixed, independently authorized inclusion and mapping procedures.

## What one click means

At budget zero the state is Auto. On each positive 2D slice the simulator picks
the largest eight-connected error component with an unused pixel, preferring a
missed region on an area tie. The default point maximizes the padded distance
transform. Ties use ascending row then column. Random interior and jitter keep
the selected component and sign, changing the location only. After the first
click each model follows its own errors. No available point means no forward
pass and the previous state is carried to the remaining budgets.

The predictor receives images, clicks and its permitted prior state. The
reference drives click simulation and scoring. IterClick uses FP32 batches of
four with active-row selection and a zero logit threshold. Baselines use single
slices and their native threshold comparisons at probability 0.50. To compute
patient Dice, first sum TP, FP and FN across the patient's slices. For restricted
NoC90 record each slice's first Dice of at least 0.90, including budget zero.
Assign ten to unreached slices. Report separate ever-attained indicators so
a first hit at ten remains distinguishable from no hit. Average these two
quantities over slices within each patient, then equally over patients.

## Independently installed baselines

All baseline runs use CUDA. Provide the selected upstream checkout on
`PYTHONPATH` and install its dependencies separately. Start a fresh process for
each arm, exposing only one implementation of the shared `isegm` package.
Review the applicable code, weights and data terms in
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). The following revisions
identify the project inputs. No upstream implementations or weights are included.

| Arm | Project and revision | Initialization | PET/CT adapter |
|---|---|---|---|
| focuscut | frazerlin/focuscut · 42fb82ae7eab0ce8c6b9c54139e7c738c666cd5d | ResNet-50 | Native 384 input, first-click warm-up and adaptive focus refinement |
| ritm | Kei-Ito/ritm_interactive_segmentation · b9b44603672e15aa0be878b54fd26e7e1c5d2311 | HRNet-18 ITER-M COCO+LVIS | NoBRS, full frame 400, horizontal flip |
| simpleclick | uncbiag/SimpleClick · 2f4efd2d9800732b7d509ac4343756e628bc91fe | ViT-Base COCO+LVIS | NoBRS, full frame 448, horizontal flip |
| focalclick | XavierCHEN34/ClickSEG · 0c801cfa5f67f066fdaab28ff8f3afde1cb71ace | HR18S-S2 COCO+LVIS | Full frame 400, local inference 256, native progressive merge with unchanged-pixel guard |
| scribbleprompt | halleewong/ScribblePrompt · 182c44975f77749b559974ce8db558c8bde57788 | UNet v1 nf192 | Separate PET and CT, zero box, signed maps and prior logits at 128, latest sign per mapped coordinate |

The RITM code and weights were obtained from mirrors, including Supervisely v0.1
for the weights. Original-release equivalence has not been established. RITM
and ClickSEG may need deprecated NumPy aliases replaced by their equivalent
built-ins. The historical environments included albumentations 0.5.2, mmcv
1.7.2 and pycocotools where required. Use only trusted sources. The initial
file must match its [recorded SHA-256](../baselines/initial_sha256.json).
Legacy isegm artifacts use Python pickle to construct the model configuration.
Keep these files private and check provenance before deserialization.

```sh
# Set UPSTREAM to the directory containing the selected upstream modules.
export PYTHONPATH="$UPSTREAM${PYTHONPATH:+:$PYTHONPATH}"
python -m baselines.adapt --arm focuscut --data-root "$DATA" --seed 2026 \
  --initial "$INITIAL" --output "$WORK/focuscut_2026"
python -m scripts.evaluate --arm focuscut --data-root "$DATA" --seed 2026 \
  --initial "$INITIAL" --checkpoint "$WORK/focuscut_2026/last_checkpoint.pth" \
  --private-counts "$WORK/focuscut_2026.csv"
```

The RGB adapters use PET, CT and their arithmetic mean after reversing the
post-PNG normalization. The dual-modality ScribblePrompt initialization splits
the original image kernel equally over PET and CT. All five adaptations use
batches of four. The following seed-specific epochs and scheduler milestones
match the frozen main comparison. Learning rates and supervised versus
auxiliary passes are implemented in `baselines/adapt.py` and `baselines/petct.py`.

| Seed | Epochs | Milestones |
|---|---:|---|
| 2026 | 54 | 44, 50 |
| 2027 | 50 | 41, 46 |
| 2028 | 57 | 46, 53 |

For the matched extra-budget experiment use the original FocusCut parent and
restore its optimizer. Ten additional epochs at the retained learning rates give
33,590 effective updates on the study training set. Use the new checkpoint for
evaluation. Run the corresponding IterClick continuation in [training.md](training.md).

```sh
python -m baselines.adapt --arm focuscut --seed 2026 --data-root "$DATA" \
  --initial "$INITIAL" --added-from "$WORK/focuscut_2026/last_checkpoint.pth" \
  --output "$WORK/focuscut_added_2026"
```

## Source scope

The click selector, position perturbations, transition accounting, threshold
events and ScribblePrompt collision policy retain the frozen project modules.
The portable API consolidates the project curve, completion, reliability,
additional-budget and external evaluation workers. It replaces server manifests,
schedulers and case archives with local arguments, optional restricted counts
and aggregate output. It calls upstream methods through imports and keeps the
adaptation losses, 0–10 budget and model-specific feedback. CLI checkpoints use
the local model dictionaries written by these scripts. CPU synthetic tests
exercise the evaluation contracts without reproducing trained-model scores.
