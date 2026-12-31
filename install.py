#!/usr/bin/env python3
"""
Install PGL (requires Conda 23.10 or newer, e.g. Miniforge: an older conda's solver can take hours on
PGL's environment; without one, this offers to install Miniforge, in ~/miniforge3 or a folder you choose).

Run from the PGL repository folder:

    python install.py                  # All supported features in pgl
    python install.py --omit mri,mne    # Skip MRI and MNE dependencies
    python install.py --omit macos      # Skip macOS graphics and acquisition
    python install.py --omit apps       # Skip the PGL Database and PGL Launcher apps

Already installed? Add --update:
    python install.py --update

Only the PGL Database and PGL Launcher apps (Applications folder, Start menu or desktop menu):
    python install.py --apps

An environment at a folder of its own, with PGL's dependencies but not PGL itself (as
pglActionRunnerSSH.setup() makes for runs on another computer, which run PGL from a
checkout of the run's commit):
    python install.py --prefix ~/.pgl/runner/env --no-editable
PGL Launcher is installed on macOS only: runs need mglMetal, which is macOS only.

macOS graphics and acquisition are omitted automatically on Linux and Windows.
Native macOS builds require Apple's compiler tools:
    xcode-select --install

After installation, activate the environment:
    conda activate pgl

Open the database viewer with the PGL Database app or the pglDatabase command, and
the pgl launcher (pgl.launcher()) with the PGL Launcher app (macOS) or the pglLauncher command.

No activation is needed before installation. Use python3 if needed.
PGL is installed in editable mode; keep this repository folder in place.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import importlib.util


ROOT = Path(__file__).resolve().parent

# scripts/makeEnvironments.py, loaded from its file: "import scripts.makeEnvironments" can find another package named scripts
# instead (e.g. Anaconda's base environment has one in site-packages, which wins over this folder, as it has no __init__.py)
_spec = importlib.util.spec_from_file_location("_pglMakeEnvironments", ROOT / "scripts" / "makeEnvironments.py")
_makeEnvironments = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_makeEnvironments)
FEATURES, renderEnvironment = _makeEnvironments.FEATURES, _makeEnvironments.renderEnvironment

# ========================================================================
# the oldest conda used (the first whose default solver, libmamba, makes PGL's environment in minutes; an older one's can take
# hours), and where Miniforge goes unless another folder is chosen (its own installer's default). pglActionRunnerSSH.CONDA_MODERN
# and MINIFORGE_FOLDER are the same, for runners' environments.
CONDA_MODERN = (23, 10)
MINIFORGE_FOLDER = "~/miniforge3"


# ========================================================================
def condaVersion(executable):
    """conda's version as a tuple of numbers (e.g. (23, 1, 0)), or None if it cannot be told."""
    try:
        output = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    words = output.split()
    if len(words) < 2: return None
    try:
        return tuple(int(part) for part in words[1].split(".")[:3])
    except ValueError:
        return None


# ========================================================================
def miniforgeConda(folder):
    """The conda of a Miniforge installed in folder."""
    folder = Path(folder).expanduser()
    return folder / "Scripts" / "conda.exe" if os.name == "nt" else folder / "bin" / "conda"


# ========================================================================
def findConda(ask=True):
    """The conda to install with: the first 23.10 or newer of CONDA_EXE (which can locate conda even when it is not on PATH), conda on
    PATH and Miniforge in its usual folder. Without one, asks (in the terminal) to install Miniforge (installMiniforge), in
    MINIFORGE_FOLDER or another folder, or to go on with the older conda found; ask False: the older one, without asking (for what
    needs no solving, e.g. installing the apps). Raises RuntimeError if there is none to use."""
    found = []
    for candidate in (os.environ.get("CONDA_EXE"), "conda", str(miniforgeConda(MINIFORGE_FOLDER))):
        executable = shutil.which(candidate) if candidate else None
        if executable and executable not in [path for path, _ in found]: found.append((executable, condaVersion(executable)))
    for executable, version in found:
        if version is not None and version[:2] >= CONDA_MODERN: return executable
    old = found[0] if found else None
    if not ask and old: return old[0]
    modern = ".".join(str(number) for number in CONDA_MODERN)
    what = f"The conda found ({old[0]}, version {'.'.join(str(n) for n in old[1]) if old[1] else 'unknown'}) is older than {modern}: its solver can take hours on PGL's environment." if old else "Conda was not found."
    if not sys.stdin.isatty():
        raise RuntimeError(f"{what}\n\nRun this script in a terminal to install Miniforge (a current conda, no administrator password needed), or install conda {modern} or newer yourself.")
    print(f"\n{what}\n\nInstall Miniforge, a current conda (about 500 MB, no administrator password needed), to install PGL with?{' The conda you have is left as it is.' if old else ''}")
    while True:
        prompt = f"Press Enter to install it in {MINIFORGE_FOLDER}, type another folder for it, " + ("'old' to go on with the older conda (slow), " if old else "") + "or 'n' to stop: "
        reply = input(prompt).strip()
        if reply.lower() in ("n", "no"): raise RuntimeError("Miniforge was not installed, so PGL was not installed.")
        if reply.lower() == "old" and old:
            print(f"Going on with {old[0]}: solving PGL's environment may take a long time.")
            return old[0]
        folder = Path(reply or MINIFORGE_FOLDER).expanduser().absolute()
        if folder.exists() and any(folder.iterdir()) and not miniforgeConda(folder).exists():
            print(f"{folder} is not empty and has no conda in it: choose a new or empty folder.")
            continue
        return installMiniforge(folder)


# ========================================================================
def installMiniforge(folder):
    """Install Miniforge in folder (unless one is there already), from conda-forge's latest release. Returns its conda."""
    folder = Path(folder).expanduser()
    conda = miniforgeConda(folder)
    if conda.exists():
        print(f"Miniforge is in {folder} already: using it.")
        return str(conda)
    import platform
    import urllib.request
    system, machine = platform.system(), platform.machine()
    if system == "Windows": installer = "Miniforge3-Windows-x86_64.exe"
    else: installer = f"Miniforge3-{system}-{'arm64' if system == 'Darwin' and machine == 'arm64' else machine}.sh"
    url = f"https://github.com/conda-forge/miniforge/releases/latest/download/{installer}"
    with TemporaryDirectory(prefix="pgl-miniforge-") as temporaryDir:
        path = Path(temporaryDir) / installer
        print(f"\nDownloading {url}", flush=True)
        urllib.request.urlretrieve(url, path)
        folder.parent.mkdir(parents=True, exist_ok=True)
        # (for this user only, without changing PATH, the shell's startup files or the registry)
        if system == "Windows": run([str(path), "/InstallationType=JustMe", "/RegisterPython=0", "/AddToPath=0", "/S", f"/D={folder}"])
        else: run(["/bin/bash", str(path), "-b", "-p", str(folder)])
    if not conda.exists(): raise RuntimeError(f"Miniforge's installer ended, but {conda} is not there.")
    print(f"Miniforge installed in {folder}.")
    return str(conda)


# ========================================================================
def checkNativeRequirements():
    xcrun = shutil.which("xcrun")
    if xcrun:
        result = subprocess.run(
            [xcrun, "--find", "clang"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode == 0:
            return

    raise RuntimeError(
        "Apple's command-line compiler tools were not found. "
        "Run 'xcode-select --install', complete the installation, "
        "then run this script again. Use --omit macos for analysis without native graphics."
    )


# ========================================================================
def run(command, env=None):
    # Display only; subprocess receives an argument list, not a shell command.
    print("\nRunning:", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=str(ROOT), env=env, check=True)


# ========================================================================
def installApps(conda):
    # Runs in the pgl environment, so the apps start with its Python.
    script = "import sys; from pgl.pglDialog import _pglDesktopApp; sys.exit(0 if _pglDesktopApp.installLaunchers() else 1)"
    try:
        run([conda, "run", "--no-capture-output", "--name", "pgl", "python", "-c", script])
    except subprocess.CalledProcessError:
        apps = "The PGL Database and PGL Launcher apps were" if sys.platform == "darwin" else "The PGL Database app was"
        print(f"\n{apps} not all installed (see above). The pglDatabase and pglLauncher commands still open them.", file=sys.stderr)


# ========================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("profile", nargs="?", choices=("all",), help=argparse.SUPPRESS)
    parser.add_argument(
        "-omit", "--omit",
        action="append",
        default=[],
        metavar="FEATURES",
        help="Skip comma-separated features: mri, mne, macos, apps.",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Update the existing pgl environment.",
    )
    parser.add_argument(
        "--apps",
        action="store_true",
        help="Install only the PGL Database and PGL Launcher apps, for an existing pgl environment.",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        metavar="PATH",
        help="Make (or update) the environment at this folder instead of the environment named pgl. The apps are not installed.",
    )
    parser.add_argument(
        "--no-editable",
        action="store_true",
        help="Install PGL's dependencies only, not PGL itself (run PGL from a checkout on PYTHONPATH).",
    )
    args = parser.parse_args()

    if args.apps:
        installApps(findConda(ask=False))
        return

    omitted = {feature.strip().lower() for value in args.omit for feature in value.split(",")}
    unknown = omitted - FEATURES.keys() - {"apps"}
    if unknown:
        parser.error(f"unknown --omit feature(s): {', '.join(repr(feature) for feature in sorted(unknown))}. Choose mri, mne, macos, or apps.")

    if sys.platform != "darwin": omitted.add("macos")
    # an environment at a folder (e.g. the action runner's) gets no apps: they would start the pgl environment's PGL
    if args.prefix is not None: omitted.add("apps")
    buildNative = "macos" not in omitted and not args.no_editable
    conda = findConda()
    if buildNative: checkNativeRequirements()
    environment = ["--prefix", str(Path(args.prefix).expanduser())] if args.prefix is not None else ["--name", "pgl"]

    # Override any inherited setting in the editable-install subprocess.
    buildEnv = os.environ.copy()
    buildEnv["PGL_BUILD_NATIVE"] = "1" if buildNative else "0"

    with TemporaryDirectory(prefix="pgl-environments-") as temporaryDir:
        yamlPath = Path(temporaryDir) / "environment.yml"
        yamlPath.write_text(renderEnvironment(omit=omitted - {"apps"}), encoding="utf-8")
        print(f"\nInstalling PGL in {environment[1]}", flush=True)
        run([conda, "env", "update" if args.update else "create", *environment, "--file", str(yamlPath)])
        if not args.no_editable:
            run([
                conda, "run", "--no-capture-output", *environment, "python",
                "-m", "pip", "install", "--no-deps", "--no-build-isolation", "-e", str(ROOT),
            ], env=buildEnv)

    if "apps" not in omitted: installApps(conda)

    if args.prefix is not None:
        print(f"\nInstallation complete: {environment[1]}")
        return
    # conda activate needs the shell to know that conda (conda init), which may be another (e.g. Miniforge just installed)
    print("\nInstallation complete. Activate the environment with:\n    conda activate pgl")
    if Path(conda).resolve() != Path(shutil.which("conda") or "").resolve():
        print(f"That needs the shell to use {conda}: run\n    {conda} init\nonce (it changes your shell's startup file), then open a new terminal. Or, without it:\n    conda activate {Path(conda).parents[1] / 'envs' / 'pgl'}")
    if sys.platform == "darwin": print("Open the database viewer with the PGL Database app (or pglDatabase), and the pgl launcher with the PGL Launcher app (or pglLauncher).")
    else: print("Open the database viewer with the PGL Database app (or pglDatabase). PGL Launcher is installed on macOS only, since runs need mglMetal.")

if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError) as error:
        print("\nInstallation failed: {}".format(error), file=sys.stderr)
        sys.exit(1)
    except subprocess.CalledProcessError as error:
        print(
            "\nInstallation failed with exit code {}. "
            "See the command output above.".format(error.returncode),
            file=sys.stderr,
        )
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInstallation cancelled.", file=sys.stderr)
        sys.exit(130)
