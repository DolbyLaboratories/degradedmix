# DegradedMix

This repository contains code to generate DegradedMix from [MuddyMix](https://github.com/WikiChao/VisAH) dataset.
DegradedMix adds additional degradations to mimic real-world audio enhancement scenarios.

## Environment Setup

Check the PyTorch to match your system requirements.

```bash
conda create --name degradedmix python=3.12 -y
conda activate degradedmix
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
conda install 'conda-forge::ffmpeg<7' -y
conda install conda-forge::sox -y
pip install -e .
```

## Data

Download the MuddyMix data following the author instructions [here](https://github.com/WikiChao/VisAH).
Download WHAM!48kHz dataset from [here](https://wham.whisper.ai/).

## Data Generation

To get help with the individual script arguments, run:

```bash
python -m degradedmix.generate_muddymix_eval_degraded_audio --help
```

To generate the DegradedMix data, run:

```bash
python -m degradedmix.generate_muddymix_eval_degraded_audio \
    --muddymix-root <path_to_muddymix_data> \
    --bg-noise-root <path_to_wham_data> \
    --degrader-config-json degradedmix/metadata/degrader_config.json
```

Alternatively, after installing the package (via `pip install -e .`):

```bash
python -m degradedmix.generate_muddymix_eval_degraded_audio \
    --muddymix-root <path_to_muddymix_data> \
    --bg-noise-root <path_to_wham_data> \
    --degrader-config-json <path_to>/degrader_config.json
```

Note that you could also use `AudioDegrader` as a data transformation in your own PyTorch dataset, and generate degradations on-the-fly.
Note that you need to follow original VisAH work on how to apply the gain degradations.

## License

The source code in this repository is licensed under the [BSD-3-Clause license](LICENSE).

This project relies on the following third-party components, which are not distributed as part of
this repository:

| Component | License | How it's used |
| --- | --- | --- |
| [pysndfx](https://github.com/carlthome/python-audio-effects) | MIT | Python package dependency (see `pyproject.toml`); builds SoX command-line strings. |
| [SoX](https://sourceforge.net/projects/sox/) (`sox` executable) | GPLv2 | Invoked at runtime as a separate, independently installed command-line process. |
| [libsox](https://sourceforge.net/projects/sox/) (SoX's library) | LGPLv2.1 | Not used or linked by this project; noted here since it ships alongside the `sox` executable. |

Neither pysndfx nor SoX is statically or dynamically linked into this project's code, and SoX is
not bundled, distributed, or modified by this repository. See the [LICENSE](LICENSE) file for full
details, including the GPL copyleft implications for anyone redistributing this project alongside
a SoX installation.
