# Statistical analysis and quantitative figures

Run commands from the repository root. No image data or checkpoints are needed for the table check and figure build.

## Check the paper tables and regenerate the figures

```sh
python -m analysis.verify
python -m analysis.plot --output outputs/figures
python -m pytest -q tests/test_analysis.py
```

The seven CSV files in `analysis/tables` contain 219 aggregate rows. They come from the paper's aggregate plotting tables. Figure 5 retains the plotted strata and supporting arm estimates and seed summaries. The remaining tables retain their original rows. All values preserve the original precision. The column value `mapi_p021` denotes IterClick. The release excludes the individual clinical example in Figure 4.

| Figure | Tables | Interpretation |
| --- | --- | --- |
| 3 | `fig3_click_curves`, `fig3_dice3_paired` | Patient-mean Dice from zero to ten clicks, and IterClick minus each comparator at three clicks. Values are fractions. |
| 5 | `fig5_original`, `fig5_replacement`, `fig5_strata` | Static (A), first-round replacement (B), iterative without and with mask. The two initializations are target source (`gt_n1`) and mixed source (`mix_n1`). Values are fractions. |
| 6 | `fig67_figure6_strata` | Three-click Dice in percent. Initial Auto Dice is stratified per slice and seed. Target area counts foreground pixels on the resized 512 × 512 slice. |
| 7 | `fig67_figure7_robustness` | Location perturbations and 33,590 additional effective updates. Absolute scores are percentages. Differences and sample SDs are percentage points. |

The verifier checks table hashes, shared starting values, seed means, paired differences, coverage, the agreement of the target-source mask arm with the main method, and the change in the IterClick–FocusCut gap. It cannot recover the original bootstrap distributions from group means. The provided intervals are frozen descriptive estimates on the PCLT20k development set, which was used during development and model selection.

The plotting code implements the quantitative figure builders and checks text overlap, page bounds and panel alignment. Each build writes a PDF, editable SVG, 600 dpi PNG and layout report. Add `--figures 3 7` to select figures. The reference render used Matplotlib 3.10.9, NumPy 1.26.4 and a locally installed Arial. Liberation Sans or DejaVu Sans is used when needed. Substituted fonts can change layout and trigger the alignment or overlap checks.

## Analyze private count files

These commands are for a separate, authorized evaluation. Use one dataset, one initialization, one policy and one training phase per file set. Supply every evaluation's `--private-counts` file as described in [evaluation.md](evaluation.md). Keep the files and newly generated summaries outside the checkout. The variables below name private directories. Use a new output filename each time.

```sh
python -m analysis.aggregate --candidate iterclick --reference focuscut \
  --output "$PRIVATE/paired.json" "$CENTER_PAIR"/*.csv
python -m analysis.aggregate --candidate replacement --reference static \
  --output "$PRIVATE/replacement.json" "$TRAINING_PAIR"/*.csv
python -m analysis.aggregate --candidate iterclick --reference focuscut \
  --output "$PRIVATE/gap.json" "$AFTER_PAIR"/*.csv --before "$CENTER_PAIR"/*.csv
```

Each center comparison requires six files for the two arms and three seeds (2026, 2027, 2028), with replicate 0. A jitter or random-interior comparison requires 18 files, using replicates 11, 22 and 33. Perturbation replicates are averaged within patient and training seed. The command rejects missing or duplicate runs, unequal coverage, changes in the reference or Auto counts across budgets, and differences in the shared Auto digest or first click within each matched pair. It checks the files supplied. Confirm the intended population and checkpoint identity separately against the local protocol. An omission shared by every file cannot be detected from count tables alone.

The script adapts the study's `click_parallel_statistics`, `click_reliability_analysis` and first-click recount routines to the portable evaluation interface.

- Per patient and seed, sum TP, FP and FN within the relevant slices before computing Dice. Report each seed separately and weight patients equally within each seed. Dice and rates in the JSON use fractions. All signed contrasts use candidate minus reference.
- Restricted NoC90 is the first budget reaching Dice ≥ 0.90 on each slice, including budget zero. A miss receives 10 clicks. Ever-attainment separates a hit at budget ten from a miss. Average each outcome first over slices within patient.
- The main design uses 10,000 crossed seed and patient bootstrap draws with random seed 2026. Each draw uses one set of sampled patient columns across the sampled seed rows. The same columns provide a patient-only sensitivity analysis with the three fitted seeds fixed. The 95% and 98.75% intervals use percentile endpoints. The gap change is computed within each patient and seed before resampling.
- For Figure 5, use `fixed_training_comparison` for the overall paired Dice contrast at budgets 0, 1 and 3, and the corresponding stratum estimates for signed first clicks. The fixed-seed analysis draws patients 5,000 times with seed 20261208, preserving patient membership across seeds. Undefined denominators are excluded separately per seed. The report includes coverage, valid resample counts and nulls for non-estimable summaries. Negative first clicks use initial TP as the denominator for lost TP and reference area for removed FP. Positive first clicks use reference area for recovered FN and new FP.
- A patient can contribute to several strata. The utility also returns fixed-seed summaries for the Figure 6 groups. The plotted short bars use the three-seed means. Interpret the intervals as descriptive, conditional on the evaluated design.

The JSON contains aggregate results only. Review sample sizes and disclosure constraints before sharing any new summaries.
