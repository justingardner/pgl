#!/usr/bin/env python3
"""
Install PGL (requires Conda / Miniforge).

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
def findConda():
    # CONDA_EXE can locate Conda even when its executable is not on PATH.
    candidates = [os.environ.get("CONDA_EXE"), "conda"]

    for candidate in candidates:
        if candidate:
            executable = shutil.which(candidate)
            if executable:
                return executable

    raise RuntimeError(
        "Conda was not found. Install Miniforge or another Conda distribution "
        "and run this script from a terminal where Conda is available."
    )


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
        installApps(findConda())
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
    print("\nInstallation complete. Activate the environment with:\n    conda activate pgl")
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
