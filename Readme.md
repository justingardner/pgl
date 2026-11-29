## Setup

Install [Miniforge](https://github.com/conda-forge/miniforge), then run the setup commands.

```sh
git clone https://github.com/justingardner/pgl.git
cd pgl
python install.py
conda activate pgl
```

Select `pgl` as your notebook kernel. MRI and MNE are included by default.

Use `--omit` to skip features and `--update` to update an existing `pgl` environment.

```sh
python install.py --omit mri,mne
python install.py --omit macos
python install.py --update
```
