# Source correspondence

This archive separates the numerical code used in the study from the local
job infrastructure. A frozen function can be checked against the source
digests below. The command-line programs consolidate single-device run logic
for use with an independently prepared private workspace. They have new path,
metadata and failure checks. Access to the source alone cannot recover the
original training data, private checkpoints, slice order or per-patient
sampling distributions.

| Experiment record | Preserved behavior | Portable interface |
|---|---|---|
| E1 and P018 | Two development-selected upstream models, independent negative random stream and two fixed epoch-30 parent sources | `scripts.prepare_parents` |
| P021 | Matched three-round correction, first-layer expansion, per-epoch order, state detachment and final-epoch retention | `scripts.train_correction` |
| First-round intervention | Consume the original static schedule, replace only first-round point batches and retain later draws | `scripts.train_correction --arm replacement` |
| Main comparison and reliability | Per-model error correction, accumulated points, shared Auto and position perturbations | `scripts.evaluate` |
| PET/CT comparisons and added budget | Upstream interfaces, accepted model-specific corrections and update matching | `baselines.adapt` and `scripts.train_budget` |
| Fixed external reevaluation | Apply the same frozen initialization and policy separately to each prepared dataset | `scripts.prepare_parents --stage cache-val` and `scripts.evaluate` |
| Quantitative figures | Aggregate plotting rows, seed order, directions and descriptive intervals | `analysis.verify`, `analysis.plot` and `analysis.aggregate` |

Private launch plans, hard-coded paths, recovery controllers and artifact
inventories have been removed. The loader operates on prepared PET/CT pairs.
The entry points write their own checkpoint dictionaries and validate
compatibility. The supplementary [analysis guide](analysis.md) describes which
figures can be regenerated from published aggregates and what requires
authorized paired inputs.

## Frozen code checks

The checksums in [frozen.sha256](frozen.sha256) cover unmodified Python
files matched to the frozen research snapshots. They include the U-Nets,
prompt encoder, fusion blocks, click simulator, correction kernel, loss,
click policy, error accounting and selected baseline policies. The independent
negative sampling module moved from the scripts directory into training.
The remaining portable code and tests are versioned by the Git commit.

From the checkout root on Linux run

```sh
sha256sum --check docs/frozen.sha256
python -m analysis.verify
```

The following hashes identify sources used to prepare the modified interfaces.
The corresponding **original** files are outside the release.

| Original module | SHA-256 |
|---|---|
| PET/CT dataset loader | `dfa2aba0bf0f0a94224f1c9f601275a2a144d9292764efa7349b8c1201a50d29` |
| P021 launcher and training loop | `6e36d9c11d43d623de2401935e5c1f51d5528e379f12558c520325d2101e588d` |
| First-round prompt intervention | `dc6df603f8abd47099427e82f7c188305bb2dfe4757050a9ccc4573ae86a546f` |
| Original IterClick curve worker | `1549fa8fd4c14acfe590ee4a68f1bd70e84b010a155d798262e603bcc6f8bc83` |
| Added-update experiment worker | `a3bfe8bf8e4ed9ef17a7b09f16d4f3819a80dd4135ee22fb668e536b977d8428` |
