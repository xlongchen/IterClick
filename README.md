# IterClick

**Iterative correction training for interactive PET/CT tumor segmentation**

Xiaolong Chen, Konglan Huang, Jianbo Lu\*, Xiaochen Wang

\* Corresponding author

This is the research code for IterClick. Starting from a shared
automatic contour (Auto), each click corrects a residual error on a positive 2D
slice. A prompt encoder maps positive and negative click maps plus two zero box
maps to eight features. A U-Net receives PET, CT, the current binary mask and
these eight features (11 channels). Three supervised passes share weights.
Each pass contributes one third of the BCE plus soft Dice loss. Only the detached
binary state is fed back. The optimizer attempts one update after the three passes.

The repository supports two ways to work with the method. You can check the
paper's aggregate tables, rebuild the quantitative figures and run the synthetic
tests immediately after installation. Training and patient-level reanalysis
require separately authorized data and private inputs.

## Quick start

Run from the repository root in a fresh Python 3.10 environment. The reference
environment was Linux with PyTorch 2.1.2 and CUDA 11.8. For another compute
platform install the matching PyTorch build first. The direct package versions
in [requirements.txt](requirements.txt) describe the tested core environment.
Each optional baseline uses its own upstream dependencies.

```sh
git clone https://github.com/CC2023GitHub/IterClick.git
cd IterClick
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m analysis.verify
python -m analysis.plot --output outputs/figures
```

The tests generate small geometric patterns in temporary storage. The
[end-to-end test](tests/test_pipeline.py) runs all three seeds through Auto,
initialization, two continuation arms, evaluation and paired analysis on CPU.
It reduces the spatial dimensions, channel width and batch size. It checks
software behavior only.

The plotting command reads seven aggregate tables and produces Figures 3, 5,
6 and 7 as SVG, PDF and 600 dpi PNG. The manuscript's clinical illustrations
and image panels are excluded. See [analysis](docs/analysis.md) for the
estimators, units, interval designs and checks.

## Run with authorized inputs

Set `DATA` to a private processed dataset directory and `WORK` to a separate
private run directory, both outside the checkout. Use one patient-disjoint
partition and keep its ordering fixed. The loader reads aligned grayscale
PET, CT and target PNGs from `images/<patient>/` and local slice keys from
`splits/train.txt` and `splits/val.txt`. The [data contract](docs/training.md)
specifies filenames, preprocessing and mask encoding. No downloader or
patient partition is included.

The following commands train the principal model for one seed. Repeat for
2027 and 2028. Use fresh run directories and only load trusted checkpoints.

```sh
set -eu
: "${DATA:?Set DATA to your private data root}"
: "${WORK:?Set WORK to your private run directory}"
seed=2026
run="$WORK/continuations/$seed/gt_n1/seq_mask"
python -m scripts.prepare_parents --data-root "$DATA" --output "$WORK/parents" --seed "$seed"
python -m scripts.train_correction --data-root "$DATA" --seed "$seed" \
  --source gt_n1 --arm seq_mask --parent "$WORK/parents/$seed/gt_n1/last_checkpoint.pth" \
  --output "$run"
python -m scripts.evaluate --data-root "$DATA" --seed "$seed" --arm iterclick \
  --checkpoint "$run/last_checkpoint.pth"
```

The default evaluation prints aggregate results. Optional `--private-counts`
writes sensitive per-slice records for local paired analyses. Keep those files
under restricted access. The [evaluation guide](docs/evaluation.md) covers the
five comparison adapters, additional training and click perturbations.

## Study design and interpretation

- The training cohort comprised 387 PCLT20k patients. The 97-patient
  development cohort contributed to selection of Auto and the upstream
  prompt initializer. Results on these patients describe development
  performance. [Parent models](docs/parents.md) explains checkpoint selection.
- Each seed shares Auto and the first click across methods. Later clicks
  follow each model's own residuals. An exhausted click budget or error-free
  state leaves the last prediction available. The evaluation records budgets
  0–10 per positive slice. Patient Dice pools TP, FP and FN before taking
  the ratio. Restricted NoC90 caps the first successful budget at ten.
  The separate success rate includes any hit by ten clicks. Both metrics
  average slices within patient before weighting patients and seeds equally.
- At three clicks the development means are 87.26% for IterClick and 83.74%
  for FocusCut. The paired difference is 3.52 percentage points. Results
  differed on the two previously studied external cohorts. STS used
  GTV_Mass in 41 patients. NSCLC-Radiogenomics used a technically eligible
  subset of 10 patients. Evaluate these cohorts separately with fixed models.
  The released quantitative plotting tables cover the development analysis.
- Use the [four-arm comparison](docs/training.md) to distinguish static
  training, first-round point replacement, iterative training without the
  mask and iterative training with the mask. These comparisons estimate
  differences between the specified training procedures. Simulated clicks
  do not measure clinical time savings.

## Code map

| Area | Entry points |
|---|---|
| Image pairs and signed prompts | `datasets/petct_prompt_dataset.py`, `prompts/click_simulator.py`, `prompts/prompt_builder.py` |
| Network | `models/mapi_pet/` contains Auto, the prompt encoder, U-Net blocks and mask conditioning |
| Stages and protocols | `configs/`, `training/`, `scripts/prepare_parents.py`, `scripts/train_correction.py`, `scripts/train_budget.py` |
| Click trajectories and metrics | `evaluation/iterative_click_policy.py`, `evaluation/trajectories.py`, `scripts/evaluate.py` |
| Optional comparisons | `baselines/` contains PET/CT adaptation and native prediction interfaces |
| Statistics and figures | `analysis/aggregate.py`, `analysis/verify.py`, `analysis/plot.py`, `analysis/tables/` |
| Offline checks | `tests/` |

The original project namespace was MAPI-PET. [Source correspondence](docs/provenance.md)
distinguishes preserved research code from the portable command-line interfaces.

## Availability and citation

The authors' code is distributed under
[PolyForm Noncommercial 1.0.0](LICENSE). See the [required notice](NOTICE.md)
and [third-party notices](THIRD_PARTY_NOTICES.md). The archive excludes
medical images, patient records, split lists, prompt manifests, individual
predictions, training logs, weights and third-party repositories. Obtain all
necessary data and software permissions separately. Recovery of the exact
patient-level results requires access to the original authorized inputs.

Please cite the software using the commit you used. For example, record the
output of `git rev-parse HEAD` with this citation.

> Chen X, Huang K, Lu J, Wang X. IterClick: Error-driven iterative training
> with multi-round supervision for few-click interactive PET/CT tumor
> segmentation. 2026. [GitHub repository](https://github.com/CC2023GitHub/IterClick).

This is a research implementation. No clinical deployment has been validated.
