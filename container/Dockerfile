# syntax=docker/dockerfile:1
# The containers runs on Sherlock run in (pglActionRunnerSherlock), as Apptainer images:
#   pgl             PGL's environment for runs (as install.py --prefix --no-editable makes it) at /opt/pgl, with AFNI (its own
#                   binaries for Rocky Linux 8) at /opt/afni.
#                   It has PGL's dependencies but not PGL itself: a run uses a checkout of its commit (PYTHONPATH).
#   pgl-freesurfer  the same, with FreeSurfer (the version PGL uses, pglFreeSurfer.version, with its published patches)
#                   at /opt/freesurfer. Its license is not in the image: runs read ~/.pgl/freesurfer/license.txt on Sherlock.
# MATLAB is in neither.
#
# .github/workflows/runnerImages.yml builds them when what they are built from changes, and publishes them as
# ghcr.io/<owner>/pgl-runner and pgl-runner-freesurfer, tagged as scripts/makeEnvironments.py's runnerImages() names them.
# To build one here, from the repository folder:
#     docker build -f container/Dockerfile --target pgl -t pgl-runner .
#     docker build -f container/Dockerfile --target pgl-freesurfer -t pgl-runner-freesurfer .

# ===========================================================================
# pgl: PGL's environment for runs
# ===========================================================================
# Rocky Linux 8: what FreeSurfer's Linux package is built for
FROM rockylinux/rockylinux:8.10.20240528 AS pgl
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

# AFNI's own binaries for Rocky Linux 8, at /opt/afni, with the system libraries the programs PGL runs link to (afni's own libmri
# and libf2c come with it; Motif and X11 for afni itself, which PGL runs for its version). Not conda-forge's afni package: it has only
# about 70 of AFNI's programs, without 3dAllineate or 3dAttribute, which PGL's AFNI actions run (pglAFNI.requiredPrograms). AFNI
# publishes only its current build, so it is not pinned: its version is in the build log. The build stops, saying why, if a program
# PGL runs is missing or cannot find a library it needs.
RUN dnf install -y --setopt=install_weak_deps=False tcsh motif libXt libXft libXpm libXext libXmu libSM libICE libX11 libpng zlib expat libgomp \
 && dnf clean all && rm -rf /var/cache/dnf \
 && curl -fsSL --retry 3 -o /tmp/afni.tgz https://afni.nimh.nih.gov/pub/dist/tgz/linux_rocky_8.tgz \
 && mkdir -p /opt/afni && tar -xzf /tmp/afni.tgz -C /opt/afni --strip-components=1 && rm -f /tmp/afni.tgz \
 && missing="$(for program in afni 3dvolreg 3dAllineate 3dAttribute; do \
                 if [ ! -x "/opt/afni/$program" ]; then echo "$program: not in AFNI's package"; continue; fi; \
                 ldd "/opt/afni/$program" 2>&1 | grep 'not found' | sed "s|^|$program needs|" || true; done)" \
 && if [ -n "$missing" ]; then echo "AFNI cannot run here:"; echo "$missing"; exit 1; fi \
 && /opt/afni/afni -ver \
 && /opt/afni/3dAttribute -help > /dev/null && /opt/afni/3dAllineate -help > /dev/null && /opt/afni/3dvolreg -help > /dev/null

# AFNI's programs, then the environment's, first (PGL finds AFNI as the afni on PATH); Python ignores packages in the home folder
# (Sherlock's ~/.local), and plots need no display
ENV PATH=/opt/afni:/opt/pgl/bin:$PATH \
    PYTHONNOUSERSITE=1 \
    MPLBACKEND=Agg


# ===========================================================================
# pgl-freesurfer: the same, with FreeSurfer
# ===========================================================================
FROM pgl AS pgl-freesurfer
LABEL org.opencontainers.image.description="PGL's environment for action runs on Sherlock (pglActionRunnerSherlock), with FreeSurfer"

# FreeSurfer's Linux package for the version PGL uses, as pglFreeSurfer names it, with the system libraries it needs (some from
# EPEL and PowerTools); then, in the same step so the image never holds them, without what runs do not use (sample subjects,
# the smallest fsaverages, TRACULA's training data); and FreeSurfer's published patches, applied as PGL applies them
# (pglFreeSurfer._applyPatches). PGL's code is used only for that, and removed.
COPY pgl /tmp/pglsrc/pgl
RUN dnf install -y epel-release dnf-plugins-core \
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
 && ln -s "${home}" /opt/freesurfer \
 && rm -rf /tmp/pglsrc /root/.pgl /root/.cache /root/.matplotlib /root/.config

# pglFreeSurfer finds it here ($FREESURFER_HOME) and sets up its environment itself (SetUpFreeSurfer.sh)
ENV FREESURFER_HOME=/opt/freesurfer
