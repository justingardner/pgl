## Setup

Install [Miniforge](https://github.com/conda-forge/miniforge) or another Conda distribution before running the setup commands.

```sh
git clone https://github.com/justingardner/pgl.git
cd pgl
python install.py
conda activate pgl
```

Select **pgl** as the Python interpreter or notebook kernel in your IDE. This environment includes JupyterLab, MRI tools including GLMsingle, and MNE. On Intel and Apple Silicon Macs, use the Miniforge installer for your chip. Conda selects the packages for that architecture. PGL builds native graphics and acquisition support on macOS and prompts you to install Apple's command-line compiler tools if needed. Linux and Windows automatically skip the macOS components.

Use PGL's separate tool setup for external applications such as AFNI and MATLAB when your workflow requires them.

### Omit features

Every option still uses the `pgl` environment. Use a comma-separated list to omit multiple features.

```sh
python install.py --omit mri
python install.py --omit mri,mne
python install.py --omit macos
```

`--omit macos` is useful on a Mac for analysis without the native graphics build. Add `--update` to install into an existing `pgl` environment. Omitted groups are skipped during an update. To get a smaller environment, use the omission options on a fresh install. If you previously used `pgl_mri` or `pgl_mne`, select `pgl` after installation.

### Verify or repair GLMsingle

Run this in your `pgl` notebook kernel. The check uses the same Python interpreter as the kernel.

```python
from pgl.pglExternalTools import pglGLMsingle
pglGLMsingle.validate(timeout=120)
```

If the import fails, run `pglGLMsingle.validate(timeout=120, repair=True)`. This authorizes pip to install GLMsingle into the active environment and runs a fresh check afterward. It reuses a GLMsingle checkout in the configured source directory when one is available, or fetches the official repository. Restart the kernel after a repair before fitting data.
