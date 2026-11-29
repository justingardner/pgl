#!/usr/bin/env python3
"""
Install PGL (requires Conda / Miniforge).

Run from the PGL repository folder:

    python install.py                  # All supported features in pgl
    python install.py --omit mri,mne    # Skip MRI and MNE dependencies
    python install.py --omit macos      # Skip macOS graphics and acquisition

Already installed? Add --update:
    python install.py --update

macOS graphics and acquisition are omitted automatically on Linux and Windows.
Native macOS builds require Apple's compiler tools:
    xcode-select --install

After installation, activate the environment:
    conda activate pgl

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

from scripts.makeEnvironments import FEATURES, renderEnvironment


ROOT = Path(__file__).resolve().parent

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
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("profile", nargs="?", choices=("all",), help=argparse.SUPPRESS)
    parser.add_argument(
        "-omit", "--omit",
        action="append",
        default=[],
        metavar="FEATURES",
        help="Skip comma-separated features: mri, mne, macos.",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Update the existing pgl environment.",
    )
    args = parser.parse_args()

    omitted = {feature.strip().lower() for value in args.omit for feature in value.split(",")}
    unknown = omitted - FEATURES.keys()
    if unknown:
        parser.error(f"unknown --omit feature(s): {', '.join(repr(feature) for feature in sorted(unknown))}. Choose mri, mne, or macos.")

    if sys.platform != "darwin": omitted.add("macos")
    buildNative = "macos" not in omitted
    conda = findConda()
    if buildNative: checkNativeRequirements()

    # Override any inherited setting in the editable-install subprocess.
    buildEnv = os.environ.copy()
    buildEnv["PGL_BUILD_NATIVE"] = "1" if buildNative else "0"

    with TemporaryDirectory(prefix="pgl-environments-") as temporaryDir:
        yamlPath = Path(temporaryDir) / "environment.yml"
        yamlPath.write_text(renderEnvironment(omit=omitted), encoding="utf-8")
        print("\nInstalling PGL in pgl", flush=True)
        run([conda, "env", "update" if args.update else "create", "--name", "pgl", "--file", str(yamlPath)])
        run([
            conda, "run", "--no-capture-output", "--name", "pgl", "python",
            "-m", "pip", "install", "--no-deps", "--no-build-isolation", "-e", str(ROOT),
        ], env=buildEnv)

    print("\nInstallation complete. Activate the environment with:\n    conda activate pgl")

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
