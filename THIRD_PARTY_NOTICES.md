# Third-party notices

The [project license](LICENSE) covers the authors' IterClick code. External
repositories, binary packages, fonts, datasets and pretrained parameters are
obtained separately and remain subject to their respective terms. There is no
vendor directory, download step or embedded checkpoint in this archive.

## Optional comparison software

The table identifies the source revisions used by the comparison adapters.
License labels refer to the upstream code at those revisions. Check model,
backbone, data and redistribution terms independently before use.

| Method | Source at the recorded revision | Source license |
|---|---|---|
| FocusCut | [frazerlin/focuscut](https://github.com/frazerlin/focuscut/tree/42fb82ae7eab0ce8c6b9c54139e7c738c666cd5d) | CC BY-NC 4.0 |
| RITM | [Kei-Ito/ritm_interactive_segmentation](https://github.com/Kei-Ito/ritm_interactive_segmentation/tree/b9b44603672e15aa0be878b54fd26e7e1c5d2311) (mirror) | MIT |
| SimpleClick | [uncbiag/SimpleClick](https://github.com/uncbiag/SimpleClick/tree/2f4efd2d9800732b7d509ac4343756e628bc91fe) | MIT |
| FocalClick | [XavierCHEN34/ClickSEG](https://github.com/XavierCHEN34/ClickSEG/tree/0c801cfa5f67f066fdaab28ff8f3afde1cb71ace) | Apache-2.0 |
| ScribblePrompt | [halleewong/ScribblePrompt](https://github.com/halleewong/ScribblePrompt/tree/182c44975f77749b559974ce8db558c8bde57788) | Apache-2.0 |

The adapters implement the project's PET/CT inputs, correction protocol and
evaluation interface. Please cite the original method papers when reporting
results for these baselines. The RITM comparison used a mirrored initialization.
The digests in [initial_sha256.json](baselines/initial_sha256.json) identify
upstream artifacts. They confer no permission to redistribute model files.
Some native loaders require Python object deserialization. Use only trusted,
independently obtained software and files in an isolated environment.

## Runtime and data

The Python environment uses [PyTorch](https://pytorch.org/),
[NumPy](https://numpy.org/), [SciPy](https://scipy.org/),
[OpenCV](https://opencv.org/), [Matplotlib](https://matplotlib.org/) and
[pytest](https://pytest.org/). Refer to each installed distribution for all
applicable component notices. Fonts such as Arial are resolved locally.

PCLT20k, STS and NSCLC-Radiogenomics are separately managed datasets. Obtain
permission from the relevant custodians, follow their data-use terms and cite
their original releases. This software license does not grant data access.
