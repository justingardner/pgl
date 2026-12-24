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

The install adds two apps (in `~/Applications` on macOS, the Start menu on
Windows, or the desktop's application menu on Linux): **PGL Launcher**, the
pgl launcher (`pgl.launcher()`) for running experiments and editing settings, and
**PGL Database**, the database viewer. From a terminal, the `pglLauncher` and
`pglDatabase` commands open them. Use `--omit apps` to skip the apps, or
`--apps` to install only the apps for an existing `pgl` environment.

```sh
python install.py --omit apps
python install.py --apps
```
