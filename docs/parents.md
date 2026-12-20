# Preparing the shared starting point and parent models

Use a private data root and a separate private work directory as described in
the [README](../README.md). All stages run once per seed. Use a fresh output
location. The command below prepares both continuation parents for seed 2026.

```sh
python -m scripts.prepare_parents --data-root "$DATA" --output "$WORK/parents" --seed 2026
```

Repeat for 2027 and 2028. For separate jobs supply one `--stage` at a time in
the order below. Each training stage runs on one device. The training and
development files must come from disjoint patients.

| Stage | Initialization and supervision | Kept artifact under the seed directory |
|---|---|---|
| `auto_unet` | PET/CT, no prompt, 30 epochs | `auto_unet/best_dice.pth` |
| `cache` | Shared Auto, no augmentation, threshold 0.50 | Private prediction, FN and FP masks in the data root |
| `prompt_unet` | From scratch, 30 epochs, independent prompt schedule | `prompt_unet/best_dice.pth` |
| `gt_n1` | Selected prompt U-Net, target-source positives, one negative on point batches | `gt_n1/last_checkpoint.pth` |
| `mix_n1` | Same initializer, positive-source weights 0.7 Auto FN and 0.3 target, one negative on point batches | `mix_n1/last_checkpoint.pth` |

The first two trained models use the best development Dice aggregated from
pixel counts, retaining the first maximum. For the prompt initializer this
is deterministic single-click Dice. In the archived study the maxima were
at epochs 17, 17, 19 for Auto and 14, 10, 17 for the prompt initializer in
seed order. Both later parents train for a fixed 30 epochs. A shared
deterministic three-positive-click validation protocol monitors training.
It does not select either parent. The subsequent four conditions all start
from the corresponding epoch-30 parent. Evaluation uses patient-level Dice.

[Parent settings](../configs/parents.json) reproduce the common single-device
settings read from the three E1 runs and six P018 positive/negative runs.
[Continuation settings](../configs/iterclick.json) supply shared preprocessing,
prompt sampling and network dimensions. The portable entry point combines
the single-device loops of the prior Auto and prompt trainers, their Auto
cache generator and the fixed-epoch training protocol. It preserves the
independent negative-click RNG. Distributed launchers, machine-specific job
scheduling, per-slice logs and optimizer snapshots for these upstream stages
are omitted. The tests exercise this interface with small artificial patterns.

To prepare masks for an external cohort, use the **already selected** Auto
of the same seed. Do not invoke the training stages on external data.
See [evaluation](evaluation.md) for the evaluation interface.

For each external cohort use a separate private root with aligned images,
reference masks and only the approved positive evaluation keys in
`splits/val.txt`. The command reads the existing Auto from the same parent run.

```sh
python -m scripts.prepare_parents --stage cache-val --data-root "$EXTERNAL" \
    --output "$WORK/parents" --seed 2026
```
