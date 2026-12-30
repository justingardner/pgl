# syntax=docker/dockerfile:1
# The containers runs on Sherlock run in (pglActionRunnerSherlock), as Apptainer images: each is PGL's environment for runs (as
# install.py --prefix --no-editable makes it, with dcm2niix, GLMsingle and REMoDNaV) at /opt/pgl, and the external tools its TOOLS
# names (comma separated; "-" for none), as container/containers.json lists them for each container:
#   afni        AFNI's own binaries for Rocky Linux 8, at /opt/afni
#   freesurfer  FreeSurfer (the version PGL uses, pglFreeSurfer.version, with its published patches) at /opt/freesurfer. Its license
#               is not in the image: runs read ~/.pgl/freesurfer/license.txt on Sherlock.
#   edf2asc     EyeLink's edf2asc (SR Research's EyeLink Developers Kit for Linux), at /usr/local/bin/edf2asc
#   neuropythy  neuropythy (the release PGL uses, pglNeuropythy.release) in its own Python environment at /opt/neuropythy/<release>
# Images have PGL's dependencies but not PGL itself: a run uses a checkout of its commit (PYTHONPATH). MATLAB (licensed) and
# FastSurfer (PGL runs it only on Apple-silicon Macs) are in none.
#
# .github/workflows/runnerImages.yml builds them when what they are built from changes, and publishes them as ghcr.io/<owner>/<image>,
# tagged as scripts/makeEnvironments.py's runnerImages() names them. To build one here, from the repository folder:
#     docker build -f container/Dockerfile --target pgl --build-arg TOOLS=afni,freesurfer -t pgl-runner-freesurfer .

# ===========================================================================
# pgl-environment: PGL's environment for runs, which every image has
# ===========================================================================
# Rocky Linux 8: what FreeSurfer's Linux package is built for
FROM rockylinux/rockylinux:8.10.20240528 AS pgl-environment
ARG MINIFORGE_VERSION=26.9.4-2
ARG MINIFORGE_SHA256=bbaf16b3897da24c4be50315934ba74848f617b4495982841d6a0a60e0edbbdf
ARG SOURCE=https://github.com/justingardner/pgl
LABEL org.opencontainers.image.source=${SOURCE} \
      org.opencontainers.image.description="PGL's environment for action runs on Sherlock (pglActionRunnerSherlock)"
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# ssh (runs reach the database through SSH tunnels), git, and what conda's and AFNI's scripts use
RUN dnf install -y --setopt=install_weak_deps=False curl openssh-clients git which procps-ng findutils hostname tar bzip2 gzip \
 && dnf clean all && rm -rf /var/cache/dnf

# Miniforge (conda), the release pinned and its installer checked against its published checksum
RUN curl -fsSL -o /tmp/miniforge.sh "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh" \
 && echo "${MINIFORGE_SHA256}  /tmp/miniforge.sh" | sha256sum -c - \
 && bash /tmp/miniforge.sh -b -p /opt/conda \
 && rm -f /tmp/miniforge.sh

# the environment, from PGL's environment definition (as pglActionRunnerSSH.setup() makes it elsewhere)
COPY install.py /tmp/pglsrc/install.py
COPY scripts/makeEnvironments.py /tmp/pglsrc/scripts/makeEnvironments.py
RUN cd /tmp/pglsrc \
 && CONDA_EXE=/opt/conda/bin/conda /opt/conda/bin/python install.py --prefix /opt/pgl --no-editable \
 && /opt/conda/bin/conda clean -afy \
 && rm -rf /tmp/pglsrc /root/.cache

# AFNI's programs (where an image has them), then the environment's, first (PGL finds AFNI as the afni on PATH); FreeSurfer where
# pglFreeSurfer finds it ($FREESURFER_HOME, where an image has it; it sets up FreeSurfer's environment itself); Python ignores packages
# in the home folder (Sherlock's ~/.local), and plots need no display
ENV PATH=/opt/afni:/opt/pgl/bin:$PATH \
    FREESURFER_HOME=/opt/freesurfer \
    PYTHONNOUSERSITE=1 \
    MPLBACKEND=Agg


# ===========================================================================
# pgl: an image, with the external tools TOOLS names
# ===========================================================================
FROM pgl-environment AS pgl
ARG TOOLS=-
# EyeLink's Developers Kit for Linux, as SR Research publishes it (its apt repository: a Debian package, unpacked here)
ARG EYELINK_VERSION=5.1.607.0
ARG EYELINK_PACKAGES=https://apt.sr-research.com/dists/release_2026/main/binary-amd64/api64/linuxDisplaySoftwareRelease/deb
LABEL org.opencontainers.image.description="PGL's environment for action runs on Sherlock (pglActionRunnerSherlock), with ${TOOLS}"

# whether TOOLS names a tool (a function each step below defines), and no tool this file cannot install
RUN for tool in ${TOOLS//,/ }; do case "$tool" in -|afni|freesurfer|edf2asc|neuropythy) ;; *) echo "No such tool here: $tool (TOOLS=$TOOLS)"; exit 1;; esac; done \
 && echo "Tools: $TOOLS"

# PGL's code, for the versions of FreeSurfer and neuropythy it uses (and FreeSurfer's patches); removed at the end
COPY pgl /tmp/pglsrc/pgl

# afni: AFNI's own binaries for Rocky Linux 8, at /opt/afni, with the system libraries the programs PGL runs link to (afni's own
# libmri and libf2c come with it; Motif and X11 for afni itself, which PGL runs for its version). Not conda-forge's afni package: it
# has only about 70 of AFNI's programs, without 3dAllineate or 3dAttribute, which PGL's AFNI actions run (pglAFNI.requiredPrograms).
# AFNI publishes only its current build, so it is not pinned: its version is in the build log. The build stops, saying why, if a
# program PGL runs is missing or cannot find a library it needs.
RUN has() { case ",$TOOLS," in *",$1,"*) true;; *) false;; esac; }; if has afni; then \
    dnf install -y --setopt=install_weak_deps=False tcsh motif libXt libXft libXpm libXext libXmu libSM libICE libX11 libpng zlib expat libgomp \
 && dnf clean all && rm -rf /var/cache/dnf \
 && curl -fsSL --retry 3 -o /tmp/afni.tgz https://afni.nimh.nih.gov/pub/dist/tgz/linux_rocky_8.tgz \
 && mkdir -p /opt/afni && tar -xzf /tmp/afni.tgz -C /opt/afni --strip-components=1 && rm -f /tmp/afni.tgz \
 && missing="$(for program in afni 3dvolreg 3dAllineate 3dAttribute; do \
                 if [ ! -x "/opt/afni/$program" ]; then echo "$program: not in AFNI's package"; continue; fi; \
                 ldd "/opt/afni/$program" 2>&1 | grep 'not found' | sed "s|^|$program needs|" || true; done)" \
 && if [ -n "$missing" ]; then echo "AFNI cannot run here:"; echo "$missing"; exit 1; fi \
 && /opt/afni/afni -ver \
 && /opt/afni/3dAttribute -help > /dev/null && /opt/afni/3dAllineate -help > /dev/null && /opt/afni/3dvolreg -help > /dev/null; \
    else echo "No AFNI in this image"; fi

# freesurfer: FreeSurfer's Linux package for the version PGL uses, as pglFreeSurfer names it, with the system libraries it needs
# (some from EPEL and PowerTools); then, in the same step so the image never holds them, without what runs do not use (sample
# subjects, the smallest fsaverages, TRACULA's training data); and FreeSurfer's published patches, applied as PGL applies them
# (pglFreeSurfer._applyPatches)
RUN has() { case ",$TOOLS," in *",$1,"*) true;; *) false;; esac; }; if has freesurfer; then \
    dnf install -y epel-release dnf-plugins-core \
 && dnf config-manager --set-enabled powertools \
 && package="$(cd /tmp/pglsrc && python -c 'from pgl.pglExternalTools import pglFreeSurfer as f; print(f"{f.downloadRoot}/{f.version}/" + f.packageNames["linux_x86_64"].format(version=f.version))')" \
 && echo "Installing ${package}" \
 && dnf install -y --setopt=install_weak_deps=False "${package}" \
 && dnf clean all && rm -rf /var/cache/dnf \
 && home="$(ls -d /usr/local/freesurfer/*/ | head -n 1)" && home="${home%/}" \
 && test -x "${home}/bin/recon-all" \
 && rm -rf "${home}/average/mult-comp-cor" "${home}/lib/cuda" "${home}/trctrain" \
           "${home}/subjects/bert" "${home}/subjects/cvs_avg35" "${home}/subjects/cvs_avg35_inMNI152" \
           "${home}/subjects/fsaverage3" "${home}/subjects/fsaverage4" "${home}/subjects/fsaverage_sym" "${home}/subjects/V1_average" \
 && (cd /tmp/pglsrc && python -c 'import sys; from pathlib import Path; from pgl.pglExternalTools import pglFreeSurfer; print("FreeSurfer patches applied:", pglFreeSurfer()._applyPatches(Path(sys.argv[1]), "linux_x86_64") or "none")' "${home}") \
 && ln -s "${home}" /opt/freesurfer; \
    else echo "No FreeSurfer in this image"; fi

# edf2asc: from SR Research's package of it, the version pinned (it needs only the C and C++ libraries: not SR Research's EDF library)
RUN has() { case ",$TOOLS," in *",$1,"*) true;; *) false;; esac; }; if has edf2asc; then \
    dnf install -y --setopt=install_weak_deps=False binutils xz libstdc++ zlib \
 && dnf clean all && rm -rf /var/cache/dnf \
 && mkdir -p /tmp/eyelink /opt/eyelink/bin && cd /tmp/eyelink \
 && curl -fsSL --retry 3 -o edf2asc.deb "${EYELINK_PACKAGES}/edf2asc_${EYELINK_VERSION}_amd64.deb" \
 && ar x edf2asc.deb && tar -xJf data.tar.xz ./usr/bin/edf2asc \
 && install -m 755 usr/bin/edf2asc /opt/eyelink/bin/edf2asc && ln -s /opt/eyelink/bin/edf2asc /usr/local/bin/edf2asc \
 && cd / && rm -rf /tmp/eyelink \
 && if ldd /opt/eyelink/bin/edf2asc | grep 'not found'; then echo "edf2asc cannot run here"; exit 1; fi \
 && (/usr/local/bin/edf2asc 2>&1 | head -n 3 || true); \
    else echo "No edf2asc in this image"; fi

# neuropythy: in a Python environment of its own (made with the environment's Python), as pglNeuropythy.install makes it, where
# pglNeuropythy looks in a container (/opt/neuropythy/<release>)
RUN has() { case ",$TOOLS," in *",$1,"*) true;; *) false;; esac; }; if has neuropythy; then \
    release="$(cd /tmp/pglsrc && python -c 'from pgl.pglExternalTools import pglNeuropythy; print(pglNeuropythy.release)')" \
 && python -m venv --copies "/opt/neuropythy/${release}" \
 && "/opt/neuropythy/${release}/bin/python" -m pip install --no-input --no-cache-dir --upgrade pip \
 && "/opt/neuropythy/${release}/bin/python" -m pip install --no-input --no-cache-dir "neuropythy==${release}" \
 && "/opt/neuropythy/${release}/bin/python" -s -c 'import neuropythy; print("neuropythy", neuropythy.__version__)'; \
    else echo "No neuropythy in this image"; fi

RUN rm -rf /tmp/pglsrc /root/.pgl /root/.cache /root/.matplotlib /root/.config
