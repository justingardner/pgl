################################################################
#   filename: pglActionsMRI.py
#    purpose: actions for processing MRI data
#         by: JLG
#       date: Nov 15, 2026
################################################################

#############
# Imports
#############
from .pglActionProgress import actionProgress, operationProgress, currentProgress, progressCall, statusOutput, noProgressBar, daskProgress
from copy import deepcopy

from .pglMessages import pglMessages
from .pglPipeline import pglActionCollection

from traitlets import Bool, Dict, Enum, Float, Instance, Int, List, Unicode, Union

from .pglPipeline import pglAction, pglDeferredAction, pglProductSelector


################################################################
# No alignment scan is set (yet)
################################################################
class _pglNoAlignmentScan(ValueError):
    """The session has no alignment scan. At configure time an earlier queued mriSetAlignmentScan may still set it,
    so configure() only notes it; when the action runs, it stops."""


# ==============================================================
def _noteNoAlignmentScanYet(actionName):
    """Print, at configure time, that the alignment scan is resolved when the action runs."""
    pglMessages.message(f"{actionName}: the session has no alignment scan yet. The action is queued; it uses the alignment scan set when it runs "
                        "(queue pglActionsMRI.mriSetAlignmentScan before it), and stops if there is none then.")


################################################################
# Shared steps of the FreeSurfer and FastSurfer actions
################################################################
class _pglSurfaceReconstruction:
    """Shared steps of pglActionsMRI.mriFreeSurfer and mriFastSurfer (a mixin, not an action itself).

    Both make the same four products from a FreeSurfer subject folder, so
    later actions use them the same way whichever tool made them:
        anatomy: the conformed anatomy the surfaces were built on (orig.mgz)
            and related volumes (rawavg, T1, brainmask, norm), with the
            matrices between voxels, scanner RAS and FreeSurfer's tkregister
            RAS in the product metadata.
        segmentation: aseg, aparc+aseg, ribbon, wm and the statistics.
        surfaces: white and pial (and inflated, sphere, curvature, thickness)
            surfaces and the parcellation labels, with a figure of the white
            and pial outlines on slices.
        freesurferSubject: the whole subject folder as a .tar.gz, for
            FreeSurfer's own programs.
    """

    productKinds = {"anatomy": "freesurferAnatomy", "segmentation": "freesurferSegmentation", "surfaces": "freesurferSurfaces", "freesurferSubject": "freesurferSubject"}
    # Files kept in each product when the run made them (paths in the subject folder); the first of each is required.
    productFiles = {
        "anatomy": ("mri/orig.mgz", "mri/rawavg.mgz", "mri/T1.mgz", "mri/brainmask.mgz", "mri/norm.mgz", "mri/nu.mgz", "mri/orig_nu.mgz", "mri/mask.mgz", "mri/transforms/talairach.xfm"),
        "segmentation": ("mri/aseg.mgz", "mri/aparc+aseg.mgz", "mri/aparc.a2009s+aseg.mgz", "mri/aparc.DKTatlas+aseg.mgz", "mri/aparc.DKTatlas+aseg.deep.mgz", "mri/aparc.DKTatlas+aseg.mapped.mgz",
                         "mri/wmparc.mgz", "mri/ribbon.mgz", "mri/lh.ribbon.mgz", "mri/rh.ribbon.mgz", "mri/wm.mgz", "mri/filled.mgz",
                         "stats/aseg.stats", "stats/wmparc.stats", "stats/lh.aparc.stats", "stats/rh.aparc.stats", "stats/lh.aparc.DKTatlas.stats", "stats/rh.aparc.DKTatlas.stats"),
        "surfaces": tuple(f"surf/{hemi}.{name}" for name in ("white", "pial", "orig", "smoothwm", "inflated", "sphere", "sphere.reg", "thickness", "curv", "sulc", "area") for hemi in ("lh", "rh"))
                    + tuple(f"label/{hemi}.{name}" for name in ("aparc.annot", "aparc.DKTatlas.annot", "aparc.a2009s.annot", "cortex.label") for hemi in ("lh", "rh")),
    }
    requiredFiles = {"anatomy": ("mri/orig.mgz",), "segmentation": ("mri/aseg.mgz",), "surfaces": ("surf/lh.white", "surf/rh.white", "surf/lh.pial", "surf/rh.pial")}
    # the options the command line is made from: grayed while the command is edited freely (commandFrom metadata of command)
    commandOptions = ["threads", "highResolution", "extraArguments"]

    ################################################################
    # The command line
    ################################################################
    @staticmethod
    def _commandHelp(tool, program):
        return (f"The {tool} command line that runs. It follows the options below as they change; check Free edit to edit it as text instead "
                f"(the options are then not used), and uncheck it to drop the edits. Placeholders are filled in where it runs: {{input}} (the input scan), "
                f"{{subjects}} (the subjects folder), {{subject}} (the session's subject ID, else \"subject\"), {{threeTesla}} (the 3T atlas when the scan "
                f"was made at 3 T, from its MagneticFieldStrength) and, when those options are None, {{threads}} (every CPU thread there) and the resolution "
                f"(sub-millimeter when the input voxels are smaller than 0.95 mm). None: the command the options make ({program}).")

    # ==============================================================
    def optionsCommand(self):
        """The command line the options make, with placeholders for values decided where it runs (what the dialog shows until it is edited)."""
        raise NotImplementedError

    # ==============================================================
    def getCommand(self):
        """The command line that runs: command when edited freely, else the one the options make."""
        return self.command if self.command is not None else self.optionsCommand()

    # ==============================================================
    def getResolutionLabels(self, traitName, values):
        """The highResolution dropdown's labels (its itemLabelsFunction): None, True and False."""
        return [{None: "Automatic (sub-millimeter when the input voxels are under 0.95 mm)", True: "Sub-millimeter (the input's voxel size)", False: "1 mm"}[value] for value in values]

    # ==============================================================
    @staticmethod
    def _sessionSubject(session):
        """The FreeSurfer subject folder's name for a session: its subject ID (letters, digits, ., _ and -), else "subject"."""
        import re
        subjectID = session.subjectID
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(subjectID)).strip("._") if subjectID else ""
        return name or "subject"

    # ==============================================================
    def _plan(self, session):
        """The input scan: inputScan, else the session's alignment scan; a single-volume image."""
        from .pglSession import pglSession

        if not isinstance(session, pglSession) or session.mri is None or not session.mri.scans:
            raise ValueError("A surface reconstruction needs a session with MRI scans.")
        scans = list(session.mri.scans)
        if self.inputScan is not None:
            if not 0 <= self.inputScan < len(scans): raise ValueError(f"inputScan {self.inputScan} is out of range; valid scans are 0 through {len(scans) - 1}.")
            index, source = self.inputScan, "inputScan"
        else:
            index = session.mri.getAlignmentScan()
            if index is None: raise _pglNoAlignmentScan("The session has no alignment scan to reconstruct. Run pglActionsMRI.mriSetAlignmentScan first (it chooses the T1-weighted anatomy), or set inputScan.")
            source = "alignmentScan"
            # an MP2RAGE INV2 aligns well but has little gray/white contrast: reconstruct its UNI image (same grid) instead
            uniIndex = self._mp2rageUNI(scans, index)
            if uniIndex is not None: index, source = uniIndex, "alignmentScanUNI"
        summary = scans[index].getScanSummary(readHeaders=True)
        dims = summary["scanDims"]
        if dims is None: raise ValueError(f"The size of scan {index} is unknown: its NIfTI header could not be read.")
        if dims[3] > 1: raise ValueError(f"Scan {index} is a time series ({dims[3]} volumes); a reconstruction needs a single T1-weighted anatomy.")
        voxel = [float(value) for value in (summary["voxelDims"] or [1.0, 1.0, 1.0])[:3]]
        highResolution = min(voxel) < 0.95 if self.highResolution is None else bool(self.highResolution)
        name = (scans[index].name or f"Scan {index}").replace("\n", " ").replace("\r", " ").split(": ")[0]
        # the subject: the one the command names, the session's subject ID for {subject}
        subject = self._toolClass().commandSubject(self.getCommand(), self._sessionSubject(session))
        if not subject: raise ValueError(f"The {self._toolClass().toolLabel} command must name its subject ({' or '.join(self._toolClass().subjectFlags)}).")
        # the 3T atlas for a scan made at 3 T (its MagneticFieldStrength), for {threeTesla}
        fieldStrength = scans[index].getFieldStrength()
        return {"scanIndex": index, "scanUUID": scans[index].uuid, "name": name, "source": source, "shape": [int(value) for value in dims[:3]], "voxelMM": voxel, "highResolution": highResolution,
                "subject": subject, "fieldStrength": fieldStrength, "threeTesla": fieldStrength is not None and 2.5 <= fieldStrength <= 3.5}

    # ==============================================================
    @staticmethod
    def _mp2rageUNI(scans, index):
        """The index of the MP2RAGE UNI image on the same voxel grid as scan index when that scan is an MP2RAGE INV2, preferring
        the denoised UNI-DEN image; None otherwise."""
        import numpy as np

        def kind(scan):
            sidecar = scan.sidecar or {}
            text = " ".join(str(value) for value in (scan.name, sidecar.get("SeriesDescription"), sidecar.get("ProtocolName")) if value).lower()
            return text, pglActionsMRI.exportBIDS._anatomyKindFromText(text)

        def grid(scan):
            summary, qform = scan.getScanSummary(readHeaders=True), scan.getTransforms()["qform"]
            if summary["scanDims"] is None or qform is None: return None
            return [int(value) for value in summary["scanDims"][:3]], qform

        if kind(scans[index])[1] != ("MP2RAGE", (("inv", "2"),)): return None
        reference = grid(scans[index])
        if reference is None: return None
        matches = []
        for candidate, scan in enumerate(scans):
            text, candidateKind = kind(scan)
            if candidateKind != ("UNIT1", ()): continue
            other = grid(scan)
            if other is None or other[0] != reference[0] or not np.allclose(other[1], reference[1], atol=1e-3): continue
            matches.append((0 if "den" in text else 1, candidate))
        return min(matches)[1] if matches else None

    # ==============================================================
    def _printPlan(self, plan, tool, details):
        pglMessages.printHeader(f"{tool} plan")
        size = "×".join(str(value) for value in plan["shape"])
        voxel = "×".join(f"{value:g}" for value in plan["voxelMM"])
        source = {"alignmentScan": "the session's alignment scan", "alignmentScanUNI": "the UNI image of the session's alignment scan, an MP2RAGE INV2"}.get(plan["source"], "inputScan")
        pglMessages.print(f"Reconstruct scan {plan['scanIndex']}: {plan['name']} ({size}, {voxel} mm voxels; {source})")
        field = "field strength not recorded" if plan["fieldStrength"] is None else f"{plan['fieldStrength']:g} T"
        atlas = "the 3T atlas" if plan["threeTesla"] else "the standard atlas"
        pglMessages.print(f"  {'Keeps its sub-millimeter voxels' if plan['highResolution'] else 'Resampled to 1 mm voxels'}; subject {plan['subject']!r}; {field}, so {atlas} where the command has {{threeTesla}}.")
        pglMessages.print(f"  {details}")
        pglMessages.print("  Products: anatomy, segmentation, surfaces, freesurferSubject; this becomes the canonical session (the one other sessions align to).")

    # ==============================================================
    def _reconstruct(self, session, tool, runReconstruction, toolVersion, settings):
        """Run the reconstruction on the planned scan, then attach and register the products. Returns the products by name."""
        plan = self._plan(session)
        self._printPlan(plan, tool, settings)
        self._executionApplication = {"schemaVersion": 1, "operation": "surfaceReconstruction", "tool": tool, "applicationStatus": "notStarted", "scanIndex": plan["scanIndex"], "scanUUID": plan["scanUUID"]}

        source = pglActionsMRI._resolveImageSource(session, {"schemaVersion": 1, "kind": "acquisition", "scanUUID": plan["scanUUID"]})
        workspace = session._workingFolder(tool.lower())
        subjects = workspace / "subjects"
        result = runReconstruction(source["localPath"], subjects, plan, workspace)
        if result is None: raise RuntimeError(f"{tool} did not finish.")
        subjectDirectory = subjects / plan["subject"]

        inputRecord = {"scanIndex": plan["scanIndex"], "scanUUID": plan["scanUUID"], "name": plan["name"], "sourceStageID": source.get("sourceStageID"), "voxelMM": plan["voxelMM"], "selectedBy": plan["source"]}
        products = self._registerProducts(session, subjectDirectory, workspace, tool=tool, toolVersion=toolVersion, inputRecord=inputRecord, highResolution=plan["highResolution"], settings=settings, invocationIDs=[result.invocationID], subjectID=plan["subject"])

        productIDs = {name: record["productID"] for name, record in products.items()}
        # checked against the reconstruction's own copy of its input: its products, which hold it, are committed only once this action succeeds
        session.mri._setCanonicalSession({"schemaVersion": 1, "tool": tool, "toolVersion": toolVersion, "subjectID": plan["subject"], "scanUUID": plan["scanUUID"], "productIDs": productIDs, "setBy": type(self).__name__},
                                         inputImage=subjectDirectory / "mri" / "rawavg.mgz")
        self._executionApplication.update(applicationStatus="applied", productIDs=productIDs, canonical=True)
        self._productIDs = productIDs
        return products

    # ==============================================================
    @staticmethod
    def _attachmentName(session, productName, role):
        """A new session attachment name for a product file, versioned when the name is taken."""
        name = f"{productName}_{role.replace('/', '_')}"
        extension = next((ending for ending in (".tar.gz", ".nii.gz", ".mgz", ".annot", ".stats", ".label", ".png", ".xfm") if name.endswith(ending)), "")
        stem = name[:len(name) - len(extension)]
        candidate, suffix = name, 2
        while candidate in session.derivedFiles:
            candidate = f"{stem}_v{suffix}{extension}"
            suffix += 1
        return candidate

    # ==============================================================
    def _attach(self, session, productName, role, path, mediaType="application/octet-stream"):
        """Attach one file (following symlinks, such as lh.pial) and return its attachment name."""
        from .pglExternalTools import pglExternalTool

        path = path.resolve()
        name = self._attachmentName(session, productName, role)
        identity = pglExternalTool._fileIdentity(path)
        session.addDerivedFile(name, path, mediaType=mediaType)
        if any(session.derivedFiles[name][key] != identity[key] for key in ("sha256", "size_bytes")):
            raise ValueError(f"{role} changed while it was attached.")
        return name

    # ==============================================================
    @staticmethod
    def _coordinates(subjectDirectory):
        """The transforms of the subject's orig.mgz: orig2scanner (FreeSurfer's vox2ras), orig2tkr (vox2ras-tkr) and tkr2scanner."""
        import nibabel as nib
        import numpy as np

        image = nib.load(str(subjectDirectory / "mri" / "orig.mgz"))
        orig2scanner, orig2tkr = image.header.get_vox2ras(), image.header.get_vox2ras_tkr()
        return {
            "frame": "FreeSurfer orig.mgz",
            "shape": [int(value) for value in image.shape[:3]],
            "orientation": "".join(nib.aff2axcodes(orig2scanner)),
            "orig2scanner": orig2scanner.tolist(),
            "orig2tkr": orig2tkr.tolist(),
            "tkr2scanner": (orig2scanner @ np.linalg.inv(orig2tkr)).tolist(),
            "note": "orig: orig.mgz voxel indices; scanner: scanner RAS (mm) of the input anatomy (FreeSurfer's vox2ras); tkr: tkregister RAS, the space of the surface vertices (vox2ras-tkr). tkr2scanner = orig2scanner · inv(orig2tkr).",
        }

    # ==============================================================
    def _registerProducts(self, session, subjectDirectory, workspace, *, tool, toolVersion, inputRecord, highResolution, settings, invocationIDs, subjectID):
        """Attach each product's files and register the four products, replacing earlier ones with the same names."""
        import tarfile

        from .pglPipeline import pglActionStatus

        coordinates = self._coordinates(subjectDirectory)
        common = {"schemaVersion": 1, "operation": "surfaceReconstruction", "tool": tool, "toolVersion": toolVersion, "subjectID": subjectID, "inputScan": inputRecord, "highResolution": highResolution, "settings": settings, "coordinates": coordinates}

        pending = {}
        for productName, roles in self.productFiles.items():
            missing = [role for role in self.requiredFiles[productName] if not (subjectDirectory / role).exists()]
            if missing: raise ValueError(f"{tool} did not make {', '.join(missing)}.")
            pending[productName] = [(role, subjectDirectory / role, "application/octet-stream") for role in roles if (subjectDirectory / role).exists()]

        pglMessages.message("Drawing the white and pial surfaces on slices")
        figure = workspace / "surfaces.png"
        self._surfaceFigure(subjectDirectory, figure, title=f"{tool}: white (yellow) and pial (red) surfaces, scan {inputRecord['scanIndex']} ({inputRecord['name']})")
        pending["surfaces"].append(("figures/surfaces.png", figure, "image/png"))

        pglMessages.message(f"Archiving the subject folder {subjectDirectory.name}")
        archive = workspace / f"{subjectID}.tar.gz"
        with tarfile.open(archive, "w:gz", compresslevel=6) as bundle: bundle.add(subjectDirectory, arcname=subjectID)
        pending["freesurferSubject"] = [(f"{subjectID}.tar.gz", archive, "application/gzip")]

        products = {}
        for productName, items in pending.items():
            files = {role: self._attach(session, productName, role, path, mediaType) for role, path, mediaType in items}
            kind = self.productKinds[productName]
            previous = next((record["productID"] for entry in reversed(session.actionHistory) if entry.actionStatus == pglActionStatus.SUCCESS for record in entry.actionProducts
                             if record.get("name") == productName and record.get("kind") == kind and record.get("recordStatus") == "committed"), None)
            metadata = {**common, "product": productName}
            if productName == "surfaces": metadata["supportArtifacts"] = [{"role": "figures/surfaces.png", "relativePath": "figures/surfaces.png"}]
            if productName == "freesurferSubject": metadata["archive"] = {"role": f"{subjectID}.tar.gz", "format": "tar.gz", "topFolder": subjectID}
            labels = {"anatomy": f"{tool} anatomy", "segmentation": f"{tool} segmentation", "surfaces": f"{tool} surfaces", "freesurferSubject": f"{tool} subject folder"}
            products[productName] = self.registerProduct(productName, kind, session=session, files=files, metadata=metadata, invocationIDs=invocationIDs, supersedesProductID=previous, label=labels[productName])
        return products

    # ==============================================================
    @staticmethod
    def _surfaceFigure(subjectDirectory, path, *, title, volume=None):
        """Draw the white (yellow) and pial (red) outlines on coronal, axial and sagittal slices of the subject's T1 (or orig).

        volume: (values, affine) of an image on the subject's orig.mgz grid to draw on instead, such as another session's scan
        resampled there (pglActionsMRI.mriAlignToCanonical)."""
        import nibabel as nib
        import numpy as np
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.collections import LineCollection
        from matplotlib.figure import Figure

        from .pglMRI import pglMRISurface

        mri = subjectDirectory / "mri"
        if volume is None:
            image = nib.load(str(mri / "T1.mgz" if (mri / "T1.mgz").exists() else mri / "orig.mgz"))
            volume, affine = np.asarray(image.dataobj, dtype=np.float32), image.affine
        else:
            volume, affine = np.asarray(volume[0], dtype=np.float32), np.asarray(volume[1], dtype=float)
        worldToVoxel = np.linalg.inv(affine)
        # orig.mgz's transforms, as the reconstruction records them
        tkr2scanner = np.asarray(_pglSurfaceReconstruction._coordinates(subjectDirectory)["tkr2scanner"], dtype=float)
        surfaces = [(pglMRISurface.load(subjectDirectory / "surf" / f"{hemi}.{name}", tkr2scanner), color) for name, color in pglMRISurface.COLORS.items() for hemi in ("lh", "rh")]

        segmentation = np.asarray(nib.load(str(mri / "aseg.mgz")).dataobj) if (mri / "aseg.mgz").exists() else volume > np.percentile(volume, 75)
        if segmentation.shape != volume.shape: segmentation = volume > np.percentile(volume, 75)
        inside = np.argwhere(segmentation > 0)
        low, high = inside.min(axis=0), inside.max(axis=0)
        codes = nib.aff2axcodes(affine)
        axisOf = {letter: next(axis for axis, code in enumerate(codes) if code in pair) for letter, pair in (("x", "LR"), ("y", "AP"), ("z", "SI"))}
        # Each view: the fixed axis, the image's column and row axes, and whether each runs against the voxel order
        # (left on the left, superior at the top, anterior at the top of axial and on the right of sagittal slices).
        views = [("Coronal", axisOf["y"], axisOf["x"], axisOf["z"]), ("Axial", axisOf["z"], axisOf["x"], axisOf["y"]), ("Sagittal", axisOf["x"], axisOf["y"], axisOf["z"])]
        flipColumn = {axisOf["x"]: codes[axisOf["x"]] == "L", axisOf["y"]: codes[axisOf["y"]] == "P"}
        flipRow = {axisOf["z"]: codes[axisOf["z"]] == "S", axisOf["y"]: codes[axisOf["y"]] == "A"}

        finite = volume[segmentation > 0]
        vmax = float(np.percentile(finite, 99.5)) if finite.size else float(volume.max() or 1)
        columns = 4
        figure = Figure(figsize=(12, 9.6))
        FigureCanvasAgg(figure)
        for row, (viewName, fixed, columnAxis, rowAxis) in enumerate(views):
            positions = np.linspace(low[fixed], high[fixed], columns + 2)[1:-1].round().astype(int)
            for column, position in enumerate(positions):
                axis = figure.add_axes([column / columns, 1 - (row + 1) * 0.31 - 0.03, 1 / columns - 0.004, 0.30])
                index = [slice(None)] * 3
                index[fixed] = int(position)
                plane = volume[tuple(index)]
                remaining = [axis for axis in range(3) if axis != fixed]
                if remaining.index(rowAxis) != 0: plane = plane.T
                axis.imshow(plane, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
                segments = []
                colors = []
                for surface, color in surfaces:
                    lines = surface.sliceSegments(worldToVoxel, fixed, float(position))
                    if len(lines):
                        segments.append(lines[..., [columnAxis, rowAxis]])
                        colors += [color] * len(lines)
                if segments: axis.add_collection(LineCollection(np.concatenate(segments), colors=colors, linewidths=0.6))
                margin = 8
                columnRange, rowRange = (low[columnAxis] - margin, high[columnAxis] + margin), (low[rowAxis] - margin, high[rowAxis] + margin)
                axis.set_xlim(columnRange[::-1] if flipColumn.get(columnAxis) else columnRange)
                axis.set_ylim(rowRange if flipRow.get(rowAxis) else rowRange[::-1])
                axis.set_axis_off()
                axis.text(0.02, 0.97, f"{viewName} {position}", transform=axis.transAxes, color="white", fontsize=8, va="top", bbox={"facecolor": "black", "alpha": 0.6, "edgecolor": "none", "pad": 1.5})
        figure.suptitle(title, fontsize=11, y=0.995, color="white")
        figure.savefig(str(path), dpi=150, facecolor="black")

    ################################################################
    # Open the products in Freeview
    ################################################################
    @classmethod
    def productViewers(cls, product):
        """Each FreeSurfer product opens in Freeview (pglDerivedProduct.viewers)."""
        return ["Freeview"] if product.kind in cls.productKinds.values() else []

    # ==============================================================
    @classmethod
    def openProduct(cls, product, viewer, *, session, cacheDirectory=None):
        """Open a product in Freeview (pglDerivedProduct.openIn): the anatomy's volumes; the segmentation (aseg, aparc+aseg) over the
        anatomy; the white (yellow) and pial (red) surfaces over it; or, for the subject folder, all three. The anatomy and surfaces
        are the products the same run made. Returns Freeview's process."""
        from .pglExternalTools import pglFreeSurfer

        if viewer != "Freeview": raise ValueError(f"{viewer!r} is not a viewer of FreeSurfer products.")
        entry = product.getProducingAction(session)
        if entry is None: raise ValueError("the run that made it is not in the session's history.")
        siblings = {record.get("name"): record.get("productID") for record in entry.actionProducts if record.get("kind") in cls.productKinds.values()}

        def files(name, roles):
            """The local paths of the roles a product of the same run has, by role (retrieved as needed)."""
            other = product if name == product.name else session.getProduct(productID=siblings.get(name)) if siblings.get(name) else None
            if other is None: raise ValueError(f"the run that made it has no {name} product.")
            present = set(other.listArtifacts())
            paths = {role: other.getFile(role, cacheDirectory=cacheDirectory) for role in roles if role in present}
            missing = [role for role, path in paths.items() if path is None]
            if missing: raise ValueError(f"{', '.join(missing)} of {name} could not be retrieved.")
            return paths

        kind = {value: key for key, value in cls.productKinds.items()}[product.kind]
        volumes, surfaces = [], []
        if kind == "anatomy":
            anatomy = files("anatomy", ("mri/rawavg.mgz", "mri/orig.mgz", "mri/norm.mgz", "mri/brainmask.mgz", "mri/T1.mgz"))
            # bottom layer first: T1 on top and shown, the others hidden beneath it
            for role, path in anatomy.items(): volumes.append((path, "" if role == "mri/T1.mgz" else "visible=0"))
        else:
            anatomy = files("anatomy", ("mri/T1.mgz", "mri/orig.mgz"))
            volumes.append(anatomy.get("mri/T1.mgz") or anatomy["mri/orig.mgz"])
        if kind in ("segmentation", "freesurferSubject"):
            segmentation = files("segmentation", ("mri/aparc+aseg.mgz", "mri/aseg.mgz"))
            for role, path in segmentation.items(): volumes.append((path, "colormap=lut:opacity=0.4" + ("" if role == "mri/aseg.mgz" else ":visible=0")))
        if kind in ("surfaces", "freesurferSubject"):
            paths = files("surfaces", tuple(f"surf/{hemi}.{name}" for name in ("white", "pial") for hemi in ("lh", "rh")))
            for role, path in paths.items(): surfaces.append((path, f"edgecolor={'yellow' if role.endswith('white') else 'red'}"))
        pglMessages.message(f"Opening {product.name} in Freeview")
        return pglFreeSurfer().freeview(volumes, surfaces, viewport="coronal")

    # ==============================================================
    def _showSurfaceFigure(self, session):
        """Show the surface figure in a notebook, or say where it is."""
        productID = (getattr(self, "_productIDs", None) or {}).get("surfaces")
        product = session.getProduct(productID=productID) if productID else None
        path = product.getFile("figures/surfaces.png") if product is not None else None
        if path is None: return
        try:
            from IPython import get_ipython
            from IPython.display import Image, display
            if get_ipython() is not None:
                display(Image(filename=str(path)))
                return
        except ImportError:
            pass
        pglMessages.message(f"Surface figure: {path}")


################################################################
# The canonical session an action reads (a mixin, not an action itself)
################################################################
class _pglCanonicalSession:
    """How pglActionsMRI.mriAlignToCanonical and mriBensonAtlas find the canonical session they read: canonicalSessionID, else the
    session this one is aligned to, else this session itself; and its FreeSurfer or FastSurfer products, recorded as inputs."""

    ################################################################
    # The session with the canonical anatomy, and its products
    ################################################################
    def _canonicalSessionID(self, session):
        """The checkpoint with the canonical anatomy: canonicalSessionID; with None, the one this session is aligned to
        (getAnatomyAlignment), else this session's own (None)."""
        if self.canonicalSessionID is not None: return None if self.canonicalSessionID == session.sessionID else self.canonicalSessionID
        alignment = session.mri.getAnatomyAlignment() if session.mri is not None else None
        return alignment["anatomy"].get("sessionID") if alignment is not None else None

    # ==============================================================
    def _canonicalSession(self, session):
        """This session, or the checkpoint with the canonical anatomy (_canonicalSessionID) from this session's database."""
        from .pglDatabase import pglDatabase

        sessionID = self._canonicalSessionID(session)
        if sessionID is None: return session
        reference = pglDatabase._getBoundCheckpointReference(session)
        settingsName = reference["databaseName"] if reference is not None else None
        pglMessages.message(f"Loading checkpoint {sessionID}, which has the canonical anatomy" + (f", from the {settingsName} database" if settingsName else ""))
        # in this session's database (its UUID checked)
        from .pglMRI import pglMRI
        return pglMRI._loadReferencedSession({"sessionID": sessionID, "databaseName": settingsName, "databaseID": reference["databaseID"] if reference is not None else None},
                                             "with the canonical anatomy (canonicalSessionID)")

    # ==============================================================
    @staticmethod
    def _canonicalProducts(anatomySession, label):
        """The anatomy, surfaces and (when there is one) segmentation products of the session's canonical anatomy, recorded as
        inputs. Without a canonical anatomy, its products of those names. Returns (products by name, the canonical record or None)."""
        canonical = anatomySession.mri.getCanonicalSession() if anatomySession.mri is not None else None
        products = {}
        for name in ("anatomy", "surfaces", "segmentation"):
            kind = _pglSurfaceReconstruction.productKinds[name]
            selector = pglProductSelector(productID=canonical["productIDs"][name], kind=kind) if canonical is not None else pglProductSelector(name, kind=kind)
            try:
                products[name] = selector.resolve(anatomySession)
            except ValueError as error:
                if name == "segmentation": continue
                raise ValueError(f"{label} has no {name} product from FreeSurfer or FastSurfer ({error}). Run pglActionsMRI.mriFreeSurfer or mriFastSurfer there first, "
                                 "or set canonicalSessionID to the checkpoint saved after it ran.") from None
        return products, canonical

    # ==============================================================
    @staticmethod
    def _subjectFolder(products, folder, roles=None):
        """A FreeSurfer-like subject folder of links to product files: roles, {product name: [file roles]}, by default those the
        surface figure needs (orig, aseg, white and pial). Segmentation files are optional."""
        if roles is None: roles = {"anatomy": ["mri/orig.mgz"], "segmentation": ["mri/aseg.mgz"], "surfaces": [f"surf/{hemi}.{name}" for name in ("white", "pial") for hemi in ("lh", "rh")]}
        for productName, names in roles.items():
            if productName not in products: continue
            for role in names:
                path = products[productName].getFile(role)
                if path is None:
                    if productName == "segmentation": continue
                    raise ValueError(f"The {productName} product's file {role} could not be retrieved.")
                target = folder / role
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(path)
        return folder


################################################################
# MRI actions
################################################################
class pglActionsMRI(pglActionCollection):
    """MRI preprocessing actions.

    Private preparation helpers do not execute tools, change image geometry,
    publish products, or append action history.
    """

    # the color the viewers draw its actions in (teal; pglActionCollection.color)
    color = "#3a9e8f"

    ################################################################
    # Run a staged mrTools script through the configured MATLAB installation
    ################################################################
    @staticmethod
    def _runMLRBatch(staging, matlab, scriptName, code, marker):
        import json
        from pathlib import Path

        directories = []
        for directory in (matlab.mglDirectory, matlab.mrToolsDirectory):
            if not directory: continue
            path = Path(directory).expanduser().resolve()
            if not path.is_dir():
                raise matlab._setupError("Toolbox not configured", f"Configured MATLAB toolbox directory is missing: {path}.")
            directories.append(str(path))
        (staging / "toolboxes.json").write_text(json.dumps(directories), encoding="utf-8")
        # User-supplied values travel as data. Callers provide fixed scripts and names.
        setup = """
toolboxes = jsondecode(fileread('toolboxes.json'));
for toolbox = 1:numel(toolboxes)
    addpath(genpath(toolboxes{toolbox}));
end
"""
        (staging / scriptName).write_text(setup + code, encoding="utf-8")
        result = matlab._runCommand(
            arguments=["-batch", f"run('{scriptName}')"], cwd=staging, timeout=300, streamOutput=True,
        )
        with result.stdoutPath.open("rb") as log:
            if not any(line.strip() == marker.encode("ascii") for line in log):
                raise RuntimeError("MATLAB exited before verifying the mrTools output. Review the MATLAB logs.")

    _actionHeader_scans = "Scans and runs"

    ################################################################
    # Propose and set scan/run matches from recorded acquisition times
    ################################################################
    class matchScansToRuns(pglAction):
        """Match behavioral runs to MRI scans by acquisition time.

        Each run is anchored at its first volume trigger (its start time when
        it has no triggers) and compared with each functional scan's recorded
        acquisition start. The scanner and behavioral computer clocks may
        differ, so a single clock offset is estimated: the offset that lines
        up the most run/scan pairs within maxResidual seconds. Each run then
        gets the closest remaining scan after removing that offset.

        Only scans with an acquisition timestamp and more than one volume are
        considered. Volume counts need not agree, for example when the run was
        stopped before the scan; such pairs are printed in red with a note.

        Configuring with a session prints the proposed matches with start
        times, durations, volume counts, and TRs. Running sets them with
        session.setScanRunMatches(), replacing any existing matches. Use
        setScanRunMatches() directly to change a proposal by hand.

        Usage:
            session.configure(pglActionsMRI.matchScansToRuns)
            session = session.run()
        """

        maxClockOffset = Float(300.0, min=0.0, help="Largest expected difference between the scanner and behavioral computer clocks, in seconds")
        maxResidual = Float(30.0, min=0.0, help="Largest difference, after removing the clock offset, between a run's first trigger and its scan's start, in seconds")

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.version = "1.0"

        ################################################################
        # Configure and print the proposed matches
        ################################################################
        def configure(self, *, session=None, **kwargs) -> None:
            super().configure(session=session, **kwargs)
            if session is None: return

            try:
                plan = self._plan(session)
            except (TypeError, ValueError) as error:
                pglMessages.warning(f"matchScansToRuns: {error}")
                return

            self._printPlan(plan, session)
            if not plan["pairs"]:
                pglMessages.warning(f"matchScansToRuns found no run/scan pairs within {self.maxResidual:g} s after a clock offset of at most {self.maxClockOffset:g} s. Check the acquisition times above, raise maxClockOffset or maxResidual, or set matches with session.setScanRunMatches().")

        ################################################################
        # Collect run and scan timing, estimate the clock offset, and pair
        ################################################################
        def _plan(self, session):
            """Return the proposed pairs and the timing used to choose them."""
            import math
            import numpy as np
            from .pglSession import pglSession
            from .pglPlots import pglScanTimelinePlot

            if not isinstance(session, pglSession): raise TypeError("Supply a pglSession.")
            runs = list(session.runs or [])
            scans = list(session.mri.scans) if session.mri is not None else []
            if not runs: raise ValueError("The session has no behavioral runs.")
            if not scans: raise ValueError("The session has no MRI scans. Load them first, for example with pglActions.loadFlywheel.")

            # Behavioral timing on the behavioral computer's clock (UTC seconds).
            runInfo, unusableRuns = [], []
            for runIndex, run in enumerate(runs):
                try:
                    data = run.data
                    if data is None: raise ValueError("experiment data is unavailable")
                    start = pglScanTimelinePlot.getUtcSeconds(data.startDateTime, "startDateTime")
                    triggers = [start + pglScanTimelinePlot.getEventOffset(event, data.startTime, runIndex) for event in data.events if event.type == "volumeTrigger"]
                except ValueError as error:
                    unusableRuns.append({"runIndex": runIndex, "reason": str(error)})
                    continue
                tr = float(np.median(np.diff(triggers))) if len(triggers) > 1 else None
                duration = triggers[-1] - triggers[0] + tr if tr is not None else float(data.endTime - data.startTime)
                # Volumes removed by mriRemoveSteadyStateVolumes were acquired before the first kept trigger.
                nDiscarded = run.getDiscardedVolumeCount()
                anchor = triggers[0] - nDiscarded * (tr or 0.0) if triggers else start
                runInfo.append({"runIndex": runIndex, "start": start, "firstTrigger": triggers[0] if triggers else None, "anchor": anchor, "nTriggers": len(triggers) + nDiscarded, "tr": tr, "duration": duration + nDiscarded * (tr or 0.0)})

            # Functional scans on the scanner's clock (UTC seconds).
            scanInfo, skippedScans = [], []
            for scanIndex, scan in enumerate(scans):
                # Series name only; Flywheel names append ": <file name>".
                name = " ".join((scan.name or f"Scan {scanIndex}").split(": ")[0].split())
                acquisition = scan.sourceMetadata.get("acquisition", {})
                timestamp = acquisition.get("timestamp") if isinstance(acquisition, dict) else None
                try:
                    start = pglScanTimelinePlot.getUtcSeconds(timestamp, "acquisition timestamp")
                    summary = scan.getScanSummary()
                except (ValueError, OSError) as error:
                    skippedScans.append({"scanIndex": scanIndex, "name": name, "reason": str(error)})
                    continue
                dims = summary["scanDims"]
                nVolumes = int(dims[3]) if dims is not None and len(dims) > 3 else 1
                tr = summary["trSeconds"]
                if nVolumes < 2 or tr is None or not math.isfinite(tr) or tr <= 0:
                    skippedScans.append({"scanIndex": scanIndex, "name": name, "reason": "not a functional time series"})
                    continue
                scanInfo.append({"scanIndex": scanIndex, "name": name, "start": start, "nVolumes": nVolumes, "tr": float(tr), "duration": nVolumes * float(tr)})

            # ==============================================================
            def assign(offset):
                """Greedily pair runs and scans by residual after removing offset."""
                candidates = sorted((abs(scan["start"] - run["anchor"] - offset), run["runIndex"], scan["scanIndex"]) for run in runInfo for scan in scanInfo)
                pairs, usedRuns, usedScans = [], set(), set()
                for residual, runIndex, scanIndex in candidates:
                    if residual > self.maxResidual: break
                    if runIndex in usedRuns or scanIndex in usedScans: continue
                    pairs.append((runIndex, scanIndex))
                    usedRuns.add(runIndex)
                    usedScans.add(scanIndex)
                return pairs

            # Try each plausible pairwise difference as the clock offset; keep
            # the one pairing the most runs, then the smallest total residual.
            runsByIndex = {run["runIndex"]: run for run in runInfo}
            scansByIndex = {scan["scanIndex"]: scan for scan in scanInfo}
            difference = lambda runIndex, scanIndex: scansByIndex[scanIndex]["start"] - runsByIndex[runIndex]["anchor"]
            best, bestScore = (0.0, []), None
            for run in runInfo:
                for scan in scanInfo:
                    offset = scan["start"] - run["anchor"]
                    if abs(offset) > self.maxClockOffset: continue
                    pairs = assign(offset)
                    score = (len(pairs), -sum(abs(difference(*pair) - offset) for pair in pairs))
                    if bestScore is None or score > bestScore: best, bestScore = (offset, pairs), score

            # Refine the offset as the median over the chosen pairs.
            offset, pairs = best
            if pairs:
                offset = float(np.median([difference(*pair) for pair in pairs]))
                pairs = assign(offset)

            records = []
            for runIndex, scanIndex in sorted(pairs):
                run, scan = runsByIndex[runIndex], scansByIndex[scanIndex]
                notes = []
                if run["nTriggers"] != scan["nVolumes"]:
                    note = f"volumes don't match: run has {run['nTriggers']} triggers, scan has {scan['nVolumes']} volumes"
                    if run["nTriggers"] < scan["nVolumes"]: note += " (the run may have stopped before the scan)"
                    notes.append(note)
                if run["tr"] is not None and abs(run["tr"] - scan["tr"]) > 0.05 * scan["tr"]:
                    notes.append(f"TRs don't match: run {run['tr']:.3f}s, scan {scan['tr']:.3f}s")
                records.append({"runIndex": runIndex, "scanIndex": scanIndex, "residual": difference(runIndex, scanIndex) - offset, "notes": notes})

            matchedRuns = {record["runIndex"] for record in records}
            matchedScans = {record["scanIndex"] for record in records}
            return {
                "clockOffset": offset if records else None,
                "pairs": records,
                "runs": runsByIndex,
                "scans": scansByIndex,
                "unmatchedRuns": [index for index in runsByIndex if index not in matchedRuns],
                "unmatchedScans": [index for index in scansByIndex if index not in matchedScans],
                "unusableRuns": unusableRuns,
                "skippedScans": skippedScans,
            }

        # ==============================================================
        def _printPlan(self, plan, session):
            from datetime import datetime

            clock = lambda seconds: datetime.fromtimestamp(seconds).strftime("%H:%M:%S")
            length = lambda seconds: f"{int(seconds // 60)}m {seconds % 60:04.1f}s"
            red = lambda text: f"\033[31m{text}\033[0m"
            runs, scans = plan["runs"], plan["scans"]

            if plan["clockOffset"] is not None:
                pglMessages.print(f"Proposed scan/run matches (scanner clock − behavioral clock ≈ {plan['clockOffset']:+.1f} s; local times):")
            for record in plan["pairs"]:
                run, scan = runs[record["runIndex"]], scans[record["scanIndex"]]
                trigger = f", first trigger {clock(run['firstTrigger'])}" if run["firstTrigger"] is not None else ", no volume triggers"
                runTR = f", TR {run['tr']:.3f}s" if run["tr"] is not None else ""
                lines = [
                    f"  Run {record['runIndex']} ↔ Scan {record['scanIndex']} ({scan['name']})",
                    f"      run:  started {clock(run['start'])}{trigger}, {length(run['duration'])}, {run['nTriggers']} volumes{runTR}",
                    f"      scan: started {clock(scan['start'])} ({record['residual']:+.1f} s from expected), {length(scan['duration'])}, {scan['nVolumes']} volumes, TR {scan['tr']:.3f}s",
                ] + [f"      Note: {note}" for note in record["notes"]]
                for line in lines: pglMessages.print(red(line) if record["notes"] else line)

            for runIndex in plan["unmatchedRuns"]:
                pglMessages.print(f"  Run {runIndex}: no matching scan (started {clock(runs[runIndex]['start'])}, {runs[runIndex]['nTriggers']} volumes)")
            for scanIndex in plan["unmatchedScans"]:
                scan = scans[scanIndex]
                pglMessages.print(f"  Scan {scanIndex} ({scan['name']}): no matching run (started {clock(scan['start'])}, {scan['nVolumes']} volumes)")
            for record in plan["unusableRuns"]:
                pglMessages.print(red(f"  Run {record['runIndex']}: cannot be matched: {record['reason']}"))
            if plan["skippedScans"]:
                pglMessages.print(f"  {len(plan['skippedScans'])} scan(s) without a timestamp or volume series were not considered (e.g. anatomy): {[record['scanIndex'] for record in plan['skippedScans']]}")
            if session.scanRunCorrespondence is not None and plan["pairs"]:
                existing = set(session.getScanRunMatches())
                proposed = {(record["scanIndex"], record["runIndex"]) for record in plan["pairs"]}
                pglMessages.print("  Same as the existing matches." if existing == proposed else "  Running this replaces the existing matches.")

        ################################################################
        # Set the proposed matches on the session
        ################################################################
        def _run(self, session):
            self._executionApplication = {"schemaVersion": 1, "operation": "matchScansToRuns", "applicationStatus": "notStarted", "clockOffset": None, "pairs": []}

            try:
                plan = self._plan(session)
            except (TypeError, ValueError) as error:
                self.setError(f"Scan/run matches were not set: {error}")
                return None
            if not plan["pairs"]:
                self.setError(f"Scan/run matches were not set: no run/scan pairs were found within {self.maxResidual:g} s after a clock offset of at most {self.maxClockOffset:g} s. Raise maxClockOffset or maxResidual, or set matches with session.setScanRunMatches().")
                return None

            matches = [(record["scanIndex"], record["runIndex"]) for record in plan["pairs"]]
            self._executionApplication["clockOffset"] = plan["clockOffset"]
            self._executionApplication["pairs"] = [{"scanIndex": record["scanIndex"], "runIndex": record["runIndex"], "scanUUID": session.mri.scans[record["scanIndex"]].uuid, "behaviorDataUUID": session.runs[record["runIndex"]].data.uuid, "residual": record["residual"], "notes": record["notes"]} for record in plan["pairs"]]
            session.setScanRunMatches(matches, verbose=False)
            self._executionApplication["applicationStatus"] = "applied"
            return session

        ################################################################
        # Report only after successful execution/history finalization
        ################################################################
        def _afterSuccess(self, session):
            session.printScanRunMatches()
            nMismatched = sum(1 for record in self._executionApplication["pairs"] if record["notes"])
            if nMismatched: pglMessages.message(f"{nMismatched} matched pair(s) have notes (see the proposal above).")
            pglMessages.message("Check with session.displayScanRunMapping(), and use session.saveSession() to save the matches.")

    ################################################################
    # Remove the first volumes of each run, acquired before steady state
    ################################################################
    class mriRemoveSteadyStateVolumes(pglAction):
        """Remove the first volumes of each matched run, with their triggers.

        The first volumes of an EPI run are brighter than the rest until the
        magnetization reaches steady state. This action removes the first
        nVolumes of each run matched to a scan (session.setScanRunMatches()
        or pglActionsMRI.matchScansToRuns):
            Behavioral run: the first nVolumes volume triggers are removed, so
                trial volume numbers (getTrialsInfo() volumes) count from the
                first kept volume. run.getDiscardedVolumeCount() reports how
                many were removed.
            MRI scan: those volumes are left out of session.mri.getDataMatrix()
                for every source and stage, including raw and later motion
                correction; includeDiscarded=True returns them. The
                originalVolumeIndex coordinate keeps acquisition numbering, and
                session.mri.getDiscardedVolumes() lists the removed volumes.
            The scan's BIDS sidecar records the total removed as
                NumberOfVolumesDiscardedByUser, added to any earlier value.
        GLMsingle and exportToMLR combine the two, so trial onsets land on the
        right volumes; mrTools exports leave the removed volumes out.

        Before removing anything, the first 5 x nVolumes acquired volumes of
        each run (after any already removed) are read and their mean plotted, so you can check that the
        bright volumes are gone. The mean is over the newest brain mask
        (pglActionsMRI.mriBrainMaskAFNI) when there is one, otherwise over
        voxels brighter than the image mean. Each run is shown as percent
        change from the mean of the volumes after the first kept one. A run
        whose first kept volume is still more than 3 standard deviations
        above that mean is flagged; remove more volumes for it.

        Configuring with a session prints the plan and lists existing
        products that use these runs or scans and may need recomputing.
        Typically run right after matching scans to runs. Running again
        removes nVolumes more from each run.

        Usage:
            session.configure(pglActionsMRI.mriRemoveSteadyStateVolumes, nVolumes=2)
            session = session.run()
            session.getProduct("steadyStateRemoval").display()
        """

        nVolumes = Int(2, min=1, help="Number of volumes to remove from the start of each run")
        scanIndices = List(Int(min=0), default_value=None, allow_none=True, textList=True, help="Zero-based matched MRI scans; None uses every scan matched to a run")
        outputName = Unicode("steadyStateRemoval", help="Name of the product recording the removed volumes and the signal figure")
        outputLabel = Unicode("Steady-state volumes removed", help="Readable title of the product, shown in the database viewer's history. outputName stays the name session.getProduct() selects it by.")
        showFigure = Bool(True, help="Display the signal figure after success")

        # Volumes read for the figure, as a multiple of nVolumes.
        plotFactor = 5

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.version = "1.0"
            self._productID = None

        ################################################################
        # Configure and print the plan
        ################################################################
        def configure(self, *, session=None, **kwargs) -> None:
            super().configure(session=session, **kwargs)
            if session is None: return

            try:
                plan = self._plan(session)
            except (TypeError, ValueError) as error:
                pglMessages.warning(f"mriRemoveSteadyStateVolumes: {error}")
                return
            self._printPlan(plan)

        ################################################################
        # Check each matched run/scan pair and collect what will change
        ################################################################
        def _plan(self, session):
            """Return one record per selected run/scan pair; raises ValueError when it cannot run."""
            import math

            import numpy as np

            from .pglSession import pglSession

            if not isinstance(session, pglSession): raise TypeError("Supply a pglSession.")
            if session.mri is None or not session.mri.scans: raise ValueError("The session has no MRI scans. Load them first, for example with pglActions.loadFlywheel.")
            if not session.runs: raise ValueError("The session has no behavioral runs.")
            matches = session.getScanRunMatches() if session.scanRunCorrespondence is not None else []
            if not matches:
                raise ValueError("No MRI scans are matched to behavioral runs, so it is unknown which volume triggers belong to which scan. Match them first with pglActionsMRI.matchScansToRuns or session.setScanRunMatches().")

            byScan = dict(matches)
            selected = sorted(byScan) if self.scanIndices is None else list(self.scanIndices)
            if not selected: raise ValueError("scanIndices must be nonempty, or None for every matched scan.")
            if len(set(selected)) != len(selected): raise ValueError("scanIndices must not contain duplicates.")
            unmatched = [index for index in selected if index not in byScan]
            if unmatched: raise ValueError(f"Scan(s) {unmatched} are not matched to a run. Matched scans: {sorted(byScan)}.")

            scans = list(session.mri.scans)
            discards = session.mri._getCommittedVolumeDiscards()
            records = []
            for scanIndex in selected:
                runIndex = byScan[scanIndex]
                scan, run = scans[scanIndex], session.runs[runIndex]
                label = f"Run {runIndex} ↔ scan {scanIndex}"
                data = run.data
                if data is None: raise ValueError(f"{label}: the run's experiment data is unavailable.")

                summary = scan.getScanSummary(readHeaders=False)
                dims = summary["scanDims"]
                nAcquired = int(dims[3]) if dims is not None and len(dims) > 3 else 1
                removed = discards.get(scan.uuid, {}).get("volumeIndices", [])
                kept = [index for index in range(nAcquired) if index not in set(removed)]
                triggers = [float(event.timestamp) for event in data.events if event.type == "volumeTrigger"]
                nRemovedTriggers = run.getDiscardedVolumeCount()

                if len(removed) != nRemovedTriggers:
                    raise ValueError(f"{label}: the scan has {len(removed)} removed volume(s) but the run has {nRemovedTriggers} removed trigger(s). The scan/run match may have changed since volumes were last removed; check session.printScanRunMatches().")
                if len(kept) <= self.nVolumes:
                    raise ValueError(f"{label}: the scan has only {len(kept)} volume(s) left, so {self.nVolumes} cannot be removed.")
                if len(triggers) <= self.nVolumes:
                    raise ValueError(f"{label}: the run has only {len(triggers)} volume trigger(s), so {self.nVolumes} cannot be removed.")

                tr = summary["trSeconds"]
                if tr is None or not math.isfinite(tr) or tr <= 0: tr = float(np.median(np.diff(triggers)))
                notes = []
                if len(triggers) + nRemovedTriggers != nAcquired:
                    notes.append(f"the run has {len(triggers) + nRemovedTriggers} triggers and the scan {nAcquired} volumes; both start together, so removing the first {self.nVolumes} of each keeps them aligned")

                # Trials that start during the removed volumes would be misplaced.
                firstKept = triggers[self.nVolumes]
                early = [trial for trial in self._trialStarts(run) if triggers[0] - tr / 2 <= trial[1] < firstKept - tr / 2]

                records.append({
                    "scanIndex": scanIndex,
                    "runIndex": runIndex,
                    "scanUUID": scan.uuid,
                    "behaviorDataUUID": data.uuid,
                    "name": " ".join((scan.name or f"Scan {scanIndex}").split(": ")[0].split()),
                    "nAcquired": nAcquired,
                    "previouslyRemoved": list(removed),
                    "removing": kept[:self.nVolumes],
                    "nVolumesBefore": len(kept),
                    "nVolumesAfter": len(kept) - self.nVolumes,
                    "nTriggersBefore": len(triggers),
                    "nTriggersAfter": len(triggers) - self.nVolumes,
                    "removedTriggerTimestamps": triggers[:self.nVolumes],
                    "trSeconds": float(tr),
                    "earlyTrials": [{"trialNum": trialNum, "secondsBeforeFirstKept": firstKept - timestamp} for trialNum, timestamp in early],
                    "notes": notes,
                })
            return {"runs": records, "affected": self._affectedProducts(session, records)}

        # ==============================================================
        @staticmethod
        def _trialStarts(run):
            """Return (trialNum, timestamp) for each nonblank trial START of the run's main task."""
            info = run.getTrialsInfo(groupAll=True)
            if info is None: return []
            return [(int(trialNum), float(timestamp)) for trialNums, timestamps in zip(info.trialNums, info.onsetTimestamps) for trialNum, timestamp in zip(trialNums, timestamps)]

        # ==============================================================
        @staticmethod
        def _affectedProducts(session, records):
            """List committed products that refer to these scans or runs, and the cached behavioral matrix."""
            import json

            from .pglPipeline import pglActionStatus

            identifiers = {record["scanUUID"] for record in records} | {record["behaviorDataUUID"] for record in records}
            affected = []
            for historyIndex, entry in enumerate(session.actionHistory):
                if entry.actionStatus != pglActionStatus.SUCCESS: continue
                for product in entry.actionProducts:
                    if product.get("recordStatus") != "committed" or product.get("kind") in ("notebook", "volumeDiscard"): continue
                    # mrTools exports keep scan details in their manifest, not product metadata.
                    text = json.dumps(product.get("metadata"), default=str)
                    if product.get("kind") == "mrToolsSession" or any(identifier in text for identifier in identifiers):
                        affected.append({"name": product.get("name"), "kind": product.get("kind"), "historyIndex": historyIndex, "actionName": entry.actionName})
            if "behavior" in session.dataMatrices:
                affected.append({"name": "behavior", "kind": "cached behavioral matrix", "historyIndex": None, "actionName": None})
            return affected

        # ==============================================================
        def _printPlan(self, plan):
            span = lambda indices: f"{indices[0]}" if len(indices) == 1 else f"{indices[0]}–{indices[-1]}"
            pglMessages.printHeader("remove steady-state volumes plan")
            pglMessages.print(f"Remove the first {self.nVolumes} volume(s) and volume trigger(s) of {len(plan['runs'])} matched run(s):")
            for record in plan["runs"]:
                pglMessages.print(f"  Run {record['runIndex']} ↔ scan {record['scanIndex']} ({record['name']}): volumes {record['nVolumesBefore']} → {record['nVolumesAfter']} (removing acquisition volume(s) {span(record['removing'])}), triggers {record['nTriggersBefore']} → {record['nTriggersAfter']}")
                if record["previouslyRemoved"]:
                    pglMessages.print(f"      Already removed: acquisition volume(s) {span(record['previouslyRemoved'])}")
                for note in record["notes"]: pglMessages.print(f"      Note: {note}")
            pglMessages.print(f"Plots the mean signal of the first {self.plotFactor * self.nVolumes} volumes of each run before removing them.")

            for record in plan["runs"]:
                if record["earlyTrials"]:
                    trials = ", ".join(f"{trial['trialNum']} ({trial['secondsBeforeFirstKept']:.1f} s early)" for trial in record["earlyTrials"])
                    pglMessages.warning(f"Run {record['runIndex']}: nonblank trial(s) {trials} start during the volumes to be removed. If their stimulus onsets fall there too, GLMsingle will refuse this run and mrTools stimvols will leave them out. Remove fewer volumes, or leave this run out with scanIndices.", level=1)

            if plan["affected"]:
                lines = ["Existing products that use these runs or scans and may need to be recomputed after removing volumes:"]
                for product in plan["affected"]:
                    where = f" (history {product['historyIndex']}: {product['actionName']})" if product["historyIndex"] is not None else " (rebuilt from the runs on next use)"
                    lines.append(f"  {product['name']} [{product['kind']}]{where}")
                pglMessages.print("\n".join(lines), emphasize=True)

        ################################################################
        # Read the first volumes of each run and summarize their mean signal
        ################################################################
        def _signalSummary(self, session, plan):
            """Return one signal record per run and the voxel selection used. Reads current data only."""
            import nibabel as nib
            import numpy as np

            from .pglPipeline import pglActionStatus

            nVolumes = self.nVolumes
            masks = [
                record for entry in reversed(session.actionHistory)
                if entry.actionStatus == pglActionStatus.SUCCESS
                for record in entry.actionProducts
                if record.get("kind") == "brainMask" and record.get("recordStatus") == "committed"
            ]
            results, maskNames = [], set()
            for position, record in enumerate(plan["runs"]):
                statusOutput(f"Reading the first volumes of scan {record['scanIndex']} ({position + 1} of {len(plan['runs'])})")
                # The bright volumes come from the acquisition, which is read from
                # the local cache; later stages may be stored remotely and slow.
                # Volumes already removed are left out, so this starts at the
                # first volume this run will remove.
                matrix = session.mri.getDataMatrix(record["scanIndex"], source="raw")
                if matrix is None: raise ValueError(f"Scan {record['scanIndex']}: the acquisition is unavailable.")
                try:
                    data = matrix.requireData()
                    nPlot = min(self.plotFactor * nVolumes, int(data.shape[1]))
                    window = np.asarray(data[:, :nPlot].values, dtype=np.float32)
                    indices = [int(index) for index in data.coords["originalVolumeIndex"].values[:nPlot]]
                    shape = list(data.attrs["pglMRI"]["spatialShape"])
                finally:
                    matrix.close()

                # Newest brain mask covering this scan, if its grid matches.
                mask, maskName = None, None
                for product in masks:
                    scanRecord = next((item for item in product.get("metadata", {}).get("scans", []) if item.get("scanUUID") == record["scanUUID"]), None)
                    if scanRecord is None or list(scanRecord["spatialShape"]) != shape: continue
                    resolved = pglProductSelector(productID=product["productID"], kind="brainMask").resolve(session)
                    path = resolved.getFile(role=scanRecord["maskRole"]) if resolved is not None else None
                    if path is None: continue
                    mask = np.asanyarray(nib.load(str(path)).dataobj).reshape(-1, order="C") != 0
                    maskName = product["name"]
                    break
                if mask is None:
                    # Voxels brighter than the mean of the kept volumes' average image.
                    reference = window[:, nVolumes:].mean(axis=1)
                    mask = reference > reference.mean()
                maskNames.add(maskName)
                if not mask.any(): raise ValueError(f"Scan {record['scanIndex']}: no voxels to average.")

                series = window[mask].mean(axis=0, dtype=np.float64)
                later = series[nVolumes + 1:]
                if later.size == 0 or not np.isfinite(series).all() or later.mean() == 0:
                    raise ValueError(f"Scan {record['scanIndex']}: too few volumes to estimate the steady-state signal.")
                percent = 100 * (series / later.mean() - 1)
                spread = float(np.std(percent[nVolumes + 1:], ddof=1)) if later.size > 1 else None
                firstKept = float(percent[nVolumes])
                z = (firstKept - float(np.mean(percent[nVolumes + 1:]))) / spread if spread else None
                results.append({
                    "volumeIndices": indices,
                    "percentChange": [float(value) for value in percent],
                    "removedPercentChange": [float(value) for value in percent[:nVolumes]],
                    "firstKeptPercentChange": firstKept,
                    "steadyStateSD": spread,
                    "firstKeptZ": z,
                    "flagged": bool(z is not None and z > 3),
                    "nMaskVoxels": int(mask.sum()),
                    "mask": maskName or "brighterThanMean",
                })

            names = sorted(name for name in maskNames if name)
            if names and None not in maskNames: description = f"brain mask {', '.join(names)}"
            elif names: description = f"brain mask {', '.join(names)} where available, otherwise voxels brighter than the image mean"
            else: description = "voxels brighter than the image mean"
            return results, description

        ################################################################
        # Plot the mean signal of each run around the removed volumes
        ################################################################
        def _signalFigure(self, plan, signals, maskDescription, path):
            import numpy as np
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure

            nVolumes = self.nVolumes
            gray, blue, orange, ink, muted = "#9e9e9e", "#257de0", "#f47230", "#191919", "#666666"
            figure = Figure(figsize=(12, 4.6))
            FigureCanvasAgg(figure)
            left, right = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.25]})

            # Median across runs by position from each run's first plotted volume.
            length = min(len(signal["percentChange"]) for signal in signals)
            median = np.median([signal["percentChange"][:length] for signal in signals], axis=0)
            xMedian = signals[0]["volumeIndices"][:length]

            for axis, start in ((left, 0), (right, nVolumes)):
                for record, signal in zip(plan["runs"], signals):
                    x, y = signal["volumeIndices"][start:], signal["percentChange"][start:]
                    if signal["flagged"]:
                        axis.plot(x, y, color=orange, linewidth=1.5, zorder=3)
                    else:
                        axis.plot(x, y, color=gray, linewidth=1, zorder=2)
                axis.plot(xMedian[start:], median[start:], color=blue, linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1, zorder=4)
                axis.axhline(0, color=muted, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
                axis.grid(True, color="#e6e6e6", linewidth=0.6)
                axis.set_axisbelow(True)
                for side in ("top", "right"): axis.spines[side].set_visible(False)
                for side in ("left", "bottom"): axis.spines[side].set_color("#bdbdbd")
                axis.tick_params(colors=muted, labelsize=9)
                axis.set_xlabel("Acquisition volume", color=ink, fontsize=10)
                axis.xaxis.get_major_locator().set_params(integer=True)

            # Shade the removed volumes on the full view.
            removedEnd = signals[0]["volumeIndices"][nVolumes - 1]
            left.axvspan(signals[0]["volumeIndices"][0] - 0.5, removedEnd + 0.5, color="#ececec", zorder=0)
            left.text(removedEnd + 0.4, 0.03, "removed", transform=left.get_xaxis_transform(), ha="right", va="bottom", fontsize=9, color=muted)
            left.set_ylabel("Signal change from steady state (%)", color=ink, fontsize=10)
            left.set_title("All plotted volumes", color=ink, fontsize=11, loc="left")
            right.set_title("Kept volumes only (zoomed)", color=ink, fontsize=11, loc="left")

            from matplotlib.lines import Line2D
            handles = [Line2D([], [], color=gray, linewidth=1, label=f"each run (n={len(signals)})"), Line2D([], [], color=blue, linewidth=2, marker="o", markersize=5, markeredgecolor="white", label="median across runs")]
            flagged = [str(record["runIndex"]) for record, signal in zip(plan["runs"], signals) if signal["flagged"]]
            if flagged:
                handles.append(Line2D([], [], color=orange, linewidth=1.5, label=f"first kept volume > 3 SD above steady state: run{'s' if len(flagged) > 1 else ''} {', '.join(flagged)}"))
            right.legend(handles=handles, loc="upper right", frameon=False, fontsize=9, labelcolor=ink)

            laterIndices = signals[0]["volumeIndices"][nVolumes + 1:length]
            later = f"{laterIndices[0]}–{laterIndices[-1]}" if len(laterIndices) > 1 else f"{laterIndices[0]}"
            figure.suptitle(f"Signal at the start of each run: first {nVolumes} volume(s) removed", x=0.01, y=0.985, ha="left", fontsize=12, color=ink)
            figure.text(0.01, 0.915, f"Mean over {maskDescription}, as percent change from the mean of volumes {later} (the volumes after the first kept one)", fontsize=9, color=muted)
            figure.tight_layout(rect=(0, 0, 1, 0.91))
            figure.savefig(str(path), dpi=150, facecolor="white")

        ################################################################
        # Summarize, remove the volumes and triggers, and register the product
        ################################################################
        def _run(self, session):

            from .pglExternalTools import pglExternalTool
            from .pglPipeline import pglActionStatus

            self._productID = None
            self._executionApplication = {"schemaVersion": 1, "operation": "removeSteadyStateVolumes", "applicationStatus": "notStarted", "runs": []}
            try:
                plan = self._plan(session)
            except (TypeError, ValueError) as error:
                self.setError(f"Volumes were not removed: {error}")
                return None
            if not self.outputName.strip() or any(character in self.outputName for character in ("\x00", "\n", "\r", "/")):
                self.setError("Volumes were not removed: outputName must be nonblank and contain no slashes, NULs, or newlines.")
                return None

            # Summarize the signal before changing anything.
            signals, maskDescription = self._signalSummary(session, plan)
            # in the session's working folder in the cache (pglSession._workingFolder)
            workspace = session._workingFolder("steadyState")
            figurePath = workspace / "steadyState.png"
            self._signalFigure(plan, signals, maskDescription, figurePath)

            # Prepare every run's events before changing any run.
            actionID = self.actionHistory[-1].actionID
            prepared, declarations = [], []
            for record, signal in zip(plan["runs"], signals):
                runData = session.runs[record["runIndex"]].data
                originalEvents = list(runData.events)
                removedPositions = set([index for index, event in enumerate(originalEvents) if event.type == "volumeTrigger"][:self.nVolumes])
                events = [event for index, event in enumerate(originalEvents) if index not in removedPositions]
                removal = {"actionID": actionID, "scanUUID": record["scanUUID"], "scanIndex": record["scanIndex"], "count": self.nVolumes, "acquisitionVolumeIndices": record["removing"], "timestamps": record["removedTriggerTimestamps"]}
                prepared.append((runData, originalEvents, events, removal))
                declarations.append({
                    **{key: record[key] for key in ("scanUUID", "scanIndex", "runIndex", "behaviorDataUUID", "nVolumesBefore", "nVolumesAfter", "nTriggersBefore", "nTriggersAfter", "removedTriggerTimestamps", "trSeconds")},
                    "discardedVolumeIndices": sorted(record["previouslyRemoved"] + record["removing"]),
                    "removedVolumeIndices": record["removing"],
                    "signal": signal,
                })

            for runData, originalEvents, events, removal in prepared:
                if len(runData.events) != len(originalEvents) or any(current is not original for current, original in zip(runData.events, originalEvents)):
                    raise ValueError("An event collection changed while preparing the volume removal.")

            # Attach the figure, keeping the extension at the end of a versioned name.
            attachmentName, suffix = f"{self.outputName}_steadyState.png", 2
            while attachmentName in session.derivedFiles:
                attachmentName = f"{self.outputName}_steadyState_v{suffix}.png"
                suffix += 1
            identity = pglExternalTool._fileIdentity(figurePath)
            session.addDerivedFile(attachmentName, figurePath, mediaType="image/png")
            if any(session.derivedFiles[attachmentName][key] != identity[key] for key in ("sha256", "size_bytes")):
                raise ValueError("The signal figure changed while it was attached.")

            # Running again with the same name supersedes the earlier record;
            # each record lists every volume removed so far for its scans.
            previous = next((
                record["productID"] for entry in reversed(session.actionHistory)
                if entry.actionStatus == pglActionStatus.SUCCESS
                for record in entry.actionProducts
                if record.get("name") == self.outputName and record.get("kind") == "volumeDiscard" and record.get("recordStatus") == "committed"
            ), None)
            figureRole = "figures/steadyState.png"
            product = self.registerProduct(
                self.outputName, "volumeDiscard", session=session, files={figureRole: attachmentName}, supersedesProductID=previous,
                metadata={
                    "schemaVersion": 1,
                    "operation": "removeSteadyStateVolumes",
                    "nVolumes": self.nVolumes,
                    "volumeDiscards": declarations,
                    "signalMask": maskDescription,
                    "figureRole": figureRole,
                    "supportArtifacts": [{"role": figureRole, "relativePath": figureRole}],
                },
            )

            # Apply: triggers, BIDS sidecars, and the stale behavioral cache.
            self._executionApplication["applicationStatus"] = "running"
            try:
                for runData, originalEvents, events, removal in prepared:
                    runData.events = events
                    runData.discardedVolumeTriggers = [*runData.discardedVolumeTriggers, removal]
                for record in plan["runs"]:
                    scan = session.mri.scans[record["scanIndex"]]
                    previousCount = scan.sidecar.get("NumberOfVolumesDiscardedByUser", 0)
                    if type(previousCount) is not int or previousCount < 0: previousCount = 0
                    scan.sidecar = {**scan.sidecar, "NumberOfVolumesDiscardedByUser": previousCount + self.nVolumes}
                # The cached matrix holds the removed triggers; it is rebuilt from the runs on next use.
                if "behavior" in session.dataMatrices:
                    session.dataMatrices = {name: matrix for name, matrix in session.dataMatrices.items() if name != "behavior"}
            except BaseException:
                # Framework failure handling marks the session unsafe to save.
                self._executionApplication["applicationStatus"] = "failed"
                raise

            self._productID = product["productID"]
            self._executionApplication.update({"applicationStatus": "applied", "productID": self._productID, "nAffectedProducts": len(plan["affected"]), "runs": [{key: record[key] for key in ("runIndex", "scanIndex", "removing", "nVolumesAfter", "nTriggersAfter")} for record in plan["runs"]]})
            return session

        ################################################################
        # Report only after successful execution/history finalization
        ################################################################
        def _afterSuccess(self, session):
            product = session.getProduct(productID=self._productID) if self._productID else None
            if product is None: return
            for record in product.metadata["volumeDiscards"]:
                signal = record["signal"]
                removed = ", ".join(f"{value:+.1f}%" for value in signal["removedPercentChange"])
                spread = f" (steady-state SD {signal['steadyStateSD']:.2f}%)" if signal["steadyStateSD"] is not None else ""
                line = f"Run {record['runIndex']} ↔ scan {record['scanIndex']}: removed {removed}; first kept {signal['firstKeptPercentChange']:+.2f}%{spread}; {record['nVolumesAfter']} volumes left"
                pglMessages.message(line)
            flagged = [record["runIndex"] for record in product.metadata["volumeDiscards"] if record["signal"]["flagged"]]
            if flagged:
                pglMessages.warning(f"Run(s) {flagged}: the first kept volume is still more than 3 SD above steady state. Check the figure, and consider running again to remove more volumes.", level=1)
            nAffected = self._executionApplication.get("nAffectedProducts", 0)
            if nAffected: pglMessages.message(f"{nAffected} existing product(s) may need recomputing (listed in the plan above).")
            pglMessages.message("Use session.saveSession() to save the change in a new checkpoint.")
            if self.showFigure: product.display()

        ################################################################
        # Show the saved signal figure
        ################################################################
        @classmethod
        def displayProduct(cls, product, *, cacheDirectory=None):
            """Show the figure of each run's mean signal around the removed volumes."""
            return product.displayArtifacts(role=product.metadata["figureRole"], cacheDirectory=cacheDirectory)

    ################################################################
    # The scans linked to runs, and a scan's volume count
    ################################################################
    @staticmethod
    def _linkedScanIndices(session, what):
        """The MRI scans linked to behavioral runs (the saved scan/run matches), in order, for an action whose scanIndices is None
        (resolved when it runs). Raises ValueError, saying what to do, when there are none: what (e.g. "Motion estimation") stops."""
        matches = session.getScanRunMatches() if session.scanRunCorrespondence is not None else []
        if not matches:
            raise ValueError(f"{what} has no scans to run on: scanIndices is None (every scan linked to a run), and no MRI scans are linked to behavioral "
                             "runs in this session. Link them first with pglActionsMRI.matchScansToRuns (or session.setScanRunMatches()), or set "
                             "scanIndices to the scans to use, e.g. 4, 5, 6.")
        return sorted(scanIndex for scanIndex, _ in matches)

    # ==============================================================
    @staticmethod
    def _scanVolumeCount(session, scanIndex):
        """The number of volumes of an MRI scan, from its acquisition header (never its data). Raises ValueError if it cannot be read."""
        from .pglMRI import pglMRINiftiMetadata
        scan = session.mri.scans[scanIndex]
        snapshot = scan.sourceMetadata.get("nifti")
        if snapshot is None:
            if scan._backing is not None: snapshot = pglMRINiftiMetadata.readBacking(scan._backing)
            elif scan.localPath: snapshot = pglMRINiftiMetadata.read(scan.localPath)
            else: raise ValueError("No acquisition header or source.")
        dimensions = snapshot["fields"].get("dim")
        if (
            not isinstance(dimensions, list) or not dimensions
            or type(dimensions[0]) is not int or dimensions[0] not in (3, 4)
            or len(dimensions) <= dimensions[0]
            or any(type(size) is not int or size <= 0 for size in dimensions[1:dimensions[0] + 1])
        ):
            raise ValueError("Unsupported or invalid image dimensions; expected a valid 3D/4D image.")
        return dimensions[4] if dimensions[0] == 4 else 1

    ################################################################
    # Select acquisitions without imposing geometry relationships
    ################################################################
    @staticmethod
    def _selectAcquisitionScans(mri, scanIndices=None):
        """Return selected scan indices and UUIDs without comparing geometry.

        None selects all attached scans. No implicit scan classification,
        header inspection, or cross-run grouping is performed.
        """
        from .pglMRI import pglMRI

        if not isinstance(mri, pglMRI): raise TypeError("Expected pglMRI.")

        scans = list(mri.scans)
        if not scans: raise ValueError("No MRI scans are attached.")

        if scanIndices is None:
            indices = list(range(len(scans)))
        elif isinstance(scanIndices, (list, tuple)):
            indices = list(scanIndices)
        else:
            raise TypeError("scanIndices must be a list/tuple of indices or None.")

        if not indices: raise ValueError("Select at least one MRI scan.")
        if any(type(index) is not int or not 0 <= index < len(scans) for index in indices):
            raise ValueError("scanIndices must contain valid zero-based session.mri.scans indices.")
        if len(set(indices)) != len(indices):
            raise ValueError("scanIndices must not contain duplicates.")

        identifiers = [scans[index].uuid for index in indices]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Select each acquisition UUID only once.")

        return [{"scanIndex": index, "scanUUID": scans[index].uuid} for index in indices]

    ################################################################
    # Prepare geometry groups and explicit run-alignment references
    ################################################################
    @staticmethod
    def _prepareRunAlignment(mri, scanIndices=None, *, referenceRun="middle", allowGeometryMismatch=False, spatialToleranceMM=0.001, orientationTolerance=0.000001):
        """Prepare the inputs for the run-alignment action.

        scanIndices:
            Zero-based indices in session.mri.scans.
            None selects all attached scans; no implicit functional-scan
            classification or acquisition-time sorting is performed.

        referenceRun:
            "first", "middle", or "last", independently within each group.
            An integer is an explicit index in session.mri.scans.
            A list provides one choice per geometry group.
            Middle means len(group) // 2, the later middle for even counts.

        Geometry:
            Uses preserved acquisition-header metadata, or reads the source
            header when no original snapshot exists.
            Never reads editable metadata or accesses scan.data.

            Requires a coded qform and recognized spatial units.
            Uses qform for acquisition-grid comparisons; sform does not
            participate and may describe a different coordinate system.
            A coded qform alone is not proof that its coordinates faithfully
            represent the physical acquisition.

            Compares spatial shape, voxel sizes, orientation, origin, and
            voxel-center corner positions. Unit conversion is for comparison
            only and never changes the image/header.

            Tolerances are absolute. spatialToleranceMM is in millimeters;
            orientationTolerance applies to normalized axis components.

        allowGeometryMismatch:
            False forms independent geometry-compatible alignment groups.
            True requires one explicit selected reference index and authorizes
            one cross-geometry alignment group. Application must then resolve
            its output grid explicitly if the selected geometries differ.

        Returns:
            A JSON-compatible resolved plan for the action to record.

        Errors raise internally to the action runner. Multiple independent
        groups, or an authorized mismatch, warn at level=1 and continue.

        Does not estimate transforms, select reference volumes, read voxel
        arrays, or mutate scans. Backing filesystems may independently verify
        or spool source files when their header streams are opened.

        Concurrent modification of scans, sources, or metadata is unsupported.
        """
        import math
        import numpy as np

        from .pglMRI import pglMRI, pglMRINiftiMetadata

        if not isinstance(mri, pglMRI): raise TypeError("Expected pglMRI.")
        if type(allowGeometryMismatch) is not bool:
            raise TypeError("allowGeometryMismatch must be Boolean.")

        for name, value in (
            ("spatialToleranceMM", spatialToleranceMM),
            ("orientationTolerance", orientationTolerance),
        ):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")

        selectedScans = pglActionsMRI._selectAcquisitionScans(mri, scanIndices)
        scans = list(mri.scans)
        indices = [record["scanIndex"] for record in selectedScans]

        def validChoice(value):
            return type(value) is int or (
                isinstance(value, str) and value in ("first", "middle", "last")
            )

        if isinstance(referenceRun, list):
            if not referenceRun or not all(validChoice(value) for value in referenceRun):
                raise ValueError("Invalid per-group referenceRun choices.")
        elif not validChoice(referenceRun):
            raise ValueError("referenceRun must be an index, first/middle/last, or a list of those choices.")

        if allowGeometryMismatch and type(referenceRun) is not int:
            raise ValueError("Cross-geometry alignment requires an explicit referenceRun index.")

        geometries = {}
        scanRecords = []

        for index in indices:
            scan = scans[index]
            snapshot = scan.sourceMetadata.get("nifti")

            # Acquisition geometry remains authoritative even when a working
            # image or editable metadata contains different header values.
            if snapshot is None:
                if scan._backing is not None:
                    snapshot = pglMRINiftiMetadata.readBacking(scan._backing)
                elif scan.localPath:
                    snapshot = pglMRINiftiMetadata.read(scan.localPath)
                else:
                    raise ValueError(f"Scan {index} has no acquisition header or source.")

            if not isinstance(snapshot, dict):
                raise ValueError(f"Scan {index}: invalid acquisition-header snapshot.")

            fields = snapshot.get("fields")
            transforms = snapshot.get("transforms")
            if not isinstance(fields, dict) or not isinstance(transforms, dict):
                raise ValueError(f"Scan {index}: incomplete acquisition-header snapshot.")

            dimensions = fields.get("dim")
            if (
                not isinstance(dimensions, list) or not dimensions
                or type(dimensions[0]) is not int or dimensions[0] not in (3, 4)
                or len(dimensions) <= dimensions[0]
                or any(type(size) is not int or size <= 0 for size in dimensions[1:dimensions[0] + 1])
            ):
                raise ValueError(f"Scan {index}: select a valid 3D/4D image; higher axes are not implicitly collapsed.")

            shape = dimensions[1:4]
            volumeCount = dimensions[4] if dimensions[0] == 4 else 1
            units = fields.get("xyzt_units")
            factor = {1: 1000.0, 2: 1.0, 3: 0.001}.get(units & 7) if type(units) is int else None
            if factor is None:
                raise ValueError(f"Scan {index}: unknown or unsupported spatial units.")

            qformCode = fields.get("qform_code")
            sformCode = fields.get("sform_code")
            if type(qformCode) is not int or qformCode <= 0:
                raise ValueError(f"Scan {index}: a coded acquisition qform is required; geometry will not be guessed.")
            if transforms.get("qform_code", qformCode) != qformCode:
                raise ValueError(f"Scan {index}: inconsistent recorded qform code.")

            def readAffine(value, label):
                """Interpret a recorded affine in mm without editing its source."""
                try:
                    matrix = np.asarray(value, dtype=float)
                except (TypeError, ValueError):
                    raise ValueError(f"Scan {index}: invalid {label}.") from None

                if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                    raise ValueError(f"Scan {index}: invalid or nonfinite {label}.")
                if not np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-8):
                    raise ValueError(f"Scan {index}: invalid {label} homogeneous row.")

                matrix = matrix.copy()
                matrix[:3] *= factor
                if np.linalg.matrix_rank(matrix[:3, :3]) != 3:
                    raise ValueError(f"Scan {index}: singular {label}.")
                return matrix

            qform = readAffine(transforms.get("qform"), "qform")
            sizes = np.linalg.norm(qform[:3, :3], axis=0)
            directions = qform[:3, :3] / sizes
            origin = qform[:3, 3]
            corners = np.array([
                [x, y, z, 1.0]
                for x in (0, shape[0] - 1)
                for y in (0, shape[1] - 1)
                for z in (0, shape[2] - 1)
            ]).T

            pixelDimensions = fields.get("pixdim")
            if not isinstance(pixelDimensions, list) or len(pixelDimensions) < 4:
                raise ValueError(f"Scan {index}: missing voxel sizes.")

            spacing = np.asarray(pixelDimensions[1:4], dtype=float) * factor
            if (
                not np.isfinite(spacing).all() or np.any(spacing <= 0)
                or not np.allclose(spacing, sizes, rtol=0, atol=spatialToleranceMM)
            ):
                raise ValueError(f"Scan {index}: pixdim and qform voxel sizes disagree.")

            # Group acquisition prescriptions using qform, not sform.
            # The sform may independently describe an aligned coordinate system.
            geometries[index] = {
                "shape": shape,
                "matrix": qform,
                "sizes": sizes,
                "directions": directions,
                "origin": origin,
                "corners": corners,
            }
            scanRecords.append({
                "scanIndex": index,
                "scanUUID": scan.uuid,
                "scanName": scan.name,
                "spatialShape": list(shape),
                "volumeCount": volumeCount,
                "qformCode": qformCode,
                "sformCode": sformCode,
                "qformMM": qform.tolist(),
                "voxelSizesMM": sizes.tolist(),
            })

        def sameGrid(leftIndex, rightIndex):
            left, right = geometries[leftIndex], geometries[rightIndex]
            if left["shape"] != right["shape"]: return False
            if not np.allclose(left["sizes"], right["sizes"], rtol=0, atol=spatialToleranceMM): return False
            if not np.allclose(left["origin"], right["origin"], rtol=0, atol=spatialToleranceMM): return False
            if not np.allclose(left["directions"], right["directions"], rtol=0, atol=orientationTolerance): return False

            error = np.linalg.norm(
                ((left["matrix"] - right["matrix"]) @ left["corners"])[:3],
                axis=0,
            ).max()
            return bool(error <= spatialToleranceMM)

        # Comparing every member prevents a chain of small differences from
        # placing mutually incompatible endpoints in the same group.
        groups = []
        for index in indices:
            matches = [
                position for position, members in enumerate(groups)
                if all(sameGrid(index, other) for other in members)
            ]
            if len(matches) > 1:
                raise ValueError(
                    f"Scan {index} matches multiple groups near the tolerance boundary. "
                    "Review the selection/tolerance rather than assigning it arbitrarily."
                )
            if matches: groups[matches[0]].append(index)
            else: groups.append([index])

        def resolveReference(choice, members):
            if type(choice) is int:
                if choice not in members:
                    raise ValueError(
                        f"Reference scan {choice} is not in group {members}. "
                        "Specify one reference per group or explicitly authorize "
                        "cross-geometry alignment with a selected reference index."
                    )
                return choice
            position = {"first": 0, "middle": len(members) // 2, "last": len(members) - 1}[choice]
            return members[position]

        if allowGeometryMismatch:
            reference = resolveReference(referenceRun, indices)
            alignmentGroups = [{
                "groupIndex": 0,
                "scanIndices": list(indices),
                "referenceRule": referenceRun,
                "referenceScanIndex": reference,
                "referenceScanUUID": scans[reference].uuid,
            }]
        else:
            rules = referenceRun if isinstance(referenceRun, list) else [referenceRun] * len(groups)
            if len(rules) != len(groups):
                raise ValueError(f"Expected {len(groups)} reference choices, received {len(rules)}.")

            alignmentGroups = []
            for groupIndex, (members, rule) in enumerate(zip(groups, rules)):
                reference = resolveReference(rule, members)
                alignmentGroups.append({
                    "groupIndex": groupIndex,
                    "scanIndices": list(members),
                    "referenceRule": rule,
                    "referenceScanIndex": reference,
                    "referenceScanUUID": scans[reference].uuid,
                })

        crossGeometry = allowGeometryMismatch and len(groups) > 1
        plan = {
            "schemaVersion": 1,
            "kind": "mriRunAlignmentPreparation",
            "scanIndices": list(indices),
            "requestedReference": deepcopy(referenceRun),
            "allowGeometryMismatch": allowGeometryMismatch,
            "geometryPolicy": {
                "source": "originalQform",
                "spatialToleranceMM": float(spatialToleranceMM),
                "orientationTolerance": float(orientationTolerance),
                "compareSpatialShape": True,
                "compareFieldOfViewCorners": True,
                "groupOrder": "firstAppearanceInSelectedOrder",
                "middleRule": "len(group)//2",
            },
            "scans": scanRecords,
            "geometryGroups": [
                {"groupIndex": index, "scanIndices": list(members)}
                for index, members in enumerate(groups)
            ],
            "alignmentGroups": alignmentGroups,
            "requiresExplicitOutputGrid": crossGeometry,
            "referenceImageResolution": "Required from explicit source/motion product before estimation.",
        }

        if len(groups) > 1:
            message = (
                "Cross-geometry alignment was explicitly authorized. "
                "Application requires an explicit output-grid choice."
                if crossGeometry else
                f"Selected scans contain {len(groups)} acquisition-grid groups. "
                "Alignment will remain independent within each group."
            )
            pglMessages.warning(message, level=1)

        return plan
    
    ################################################################
    # Validate a recorded within-run motion product
    ################################################################
    @staticmethod
    def _validateMotionProduct(record):
        """Validate native or interpreted motion metadata without reading files.

        Returns independent scan records indexed by acquisition UUID.
        Uses the same contract as product inspection and motion plotting.

        Invalid definitions propagate to the owning action runner.
        """
        from .pglMRI import pglMRITransforms

        return pglMRITransforms.validateMotionProduct(record)
    
    ################################################################
    # Resolve explicit motion dependencies and prepare run alignment
    ################################################################
    @staticmethod
    def _prepareRunAlignmentInputs(session, withinRunMotion, scanIndices=None, *, referenceRun="middle", allowGeometryMismatch=False, spatialToleranceMM=0.001, orientationTolerance=0.000001):
        """Prepare run alignment from an explicitly selected motion product.

        Called internally by the run-alignment action. Errors propagate to
        its ordinary action runner, which warns and stops execution.

        withinRunMotion:
            A pglProductSelector for an existing rigidMotion product.
            No latest-product search, implicit producer execution, or fallback
            to another source stage is performed.

        scanIndices:
            Current zero-based indices in session.mri.scans.
            None selects all attached scans, matching the geometry helper.
            The motion product must cover every selected scan.

        Matches product scan records by UUID, not historical scan position.
        Historical indices remain provenance and are returned separately.

        Returns:
            A portable plan identifying geometry groups, reference scans,
            per-scan reference volumes, source requirements, and required
            transform artifacts.

        Source requirements are NOT resolved payloads. A sourceStageID and
        content hash alone do not establish how to open the source image.
        The scientific action must explicitly resolve those stages and verify
        their bytes and geometry before estimating alignment.

        Product resolution automatically records exact input consumption when
        called inside an action. This helper does not append a separate action
        history entry, publish products, execute AFNI, or apply transforms.

        Native AFNI matrix mapping remains unverified. This helper does not
        authorize composition/application of those matrices.
        """
        from .pglPipeline import pglProductSelector
        from .pglSession import pglSession

        if not isinstance(session, pglSession) or session.mri is None:
            raise ValueError("Run alignment requires a session with MRI scans.")
        if not isinstance(withinRunMotion, pglProductSelector):
            raise TypeError("withinRunMotion must be an explicit pglProductSelector.")

        # Resolve through the selector so execution history captures the exact
        # dependency. No file is read by product resolution itself.
        product = withinRunMotion.resolve(session)
        if product is None:
            raise ValueError("The required within-run motion product could not be resolved.")

        productRecord = product.record
        motionByScan = pglActionsMRI._validateMotionProduct(productRecord)

        plan = pglActionsMRI._prepareRunAlignment(
            session.mri,
            scanIndices,
            referenceRun=referenceRun,
            allowGeometryMismatch=allowGeometryMismatch,
            spatialToleranceMM=spatialToleranceMM,
            orientationTolerance=orientationTolerance,
        )

        missing = [
            record["scanIndex"]
            for record in plan["scans"]
            if record["scanUUID"] not in motionByScan
        ]
        if missing:
            raise ValueError(
                f"Within-run motion product {product.name!r} does not cover "
                f"selected MRI scan indices {missing}."
            )

        requirements = []
        requirementsByIndex = {}

        for geometry in plan["scans"]:
            scanIndex = geometry["scanIndex"]
            scanUUID = geometry["scanUUID"]
            motion = motionByScan[scanUUID]
            volumeIndices = motion["volumeIndices"]

            # These are original acquisition indices, not row numbers in a
            # shortened temporal stage or motion-matrix file.
            if any(index >= geometry["volumeCount"] for index in volumeIndices):
                raise ValueError(
                    f"Motion product {product.name!r} refers to an original "
                    f"volume outside scan {scanIndex}'s acquisition."
                )

            referenceVolumeIndex = motion["referenceVolumeIndex"]
            matrixRole = motion["matricesRole"]
            parameterRole = motion["motionParametersRole"]

            requirement = {
                "scanIndex": scanIndex,
                "scanUUID": scanUUID,
                "recordedProducerScanIndex": motion["scanIndex"],
                "sourceStageID": motion["sourceStageID"],
                "sourceIdentity": deepcopy(motion["sourceIdentity"]),
                "volumeIndices": list(volumeIndices),
                "referenceVolumeIndex": referenceVolumeIndex,
                "referenceRow": volumeIndices.index(referenceVolumeIndex),
                "matrixArtifact": deepcopy(productRecord["artifacts"][matrixRole]),
                "motionParametersArtifact": deepcopy(productRecord["artifacts"][parameterRole]),
            }

            requirements.append(requirement)
            requirementsByIndex[scanIndex] = requirement

        alignmentGroups = []

        for group in plan["alignmentGroups"]:
            reference = requirementsByIndex[group["referenceScanIndex"]]

            alignmentGroups.append({
                **deepcopy(group),
                "referenceSourceStageID": reference["sourceStageID"],
                "referenceSourceIdentity": deepcopy(reference["sourceIdentity"]),
                "referenceVolumeIndex": reference["referenceVolumeIndex"],
                "referenceRow": reference["referenceRow"],
            })

        plan["kind"] = "mriRunAlignmentInputs"
        plan["alignmentGroups"] = alignmentGroups
        plan["withinRunMotion"] = {
            "selector": withinRunMotion.toJSONdict(),
            "productID": product.productID,
            "producerActionID": product.producerActionID,
            "matrixConvention": deepcopy(productRecord["metadata"]["matrixConvention"]),
        }
        plan["sourceRequirements"] = requirements
        plan["referenceImageResolution"] = "Explicit source-stage payload resolution required before estimation."
        plan["readyForEstimation"] = False

        return plan
    
    ################################################################
    # Resolve an explicitly declared acquisition or derived image
    ################################################################
    @staticmethod
    def _resolveImageSource(session, source, *, expectedMotionSource=None, cacheDirectory=None):
        """Resolve a verified local image and its original-volume mapping.

        Internal action helper: failures raise to the action runner.
        No fallback source selection, regeneration, or header editing occurs.

        source:
            Acquisition:
                schemaVersion, kind="acquisition", scanUUID

            Derived:
                schemaVersion, kind="derived", scanUUID,
                productID, artifactRole

        Derived image products must declare:
            metadata["imageStages"][artifactRole] = {
                "scanUUID": ...,
                "volumeIndices": [...],
            }

        volumeIndices describes EVERY volume stored in that image, in file
        order. It is not a request to remove or reorder volumes.

        Stage identities:
            acquisition:<scanUUID>
            product:<productID>:<artifactRole>

        expectedMotionSource:
            Optional scan record from a validated motion product. Its scan UUID,
            stage ID, content identity, and original-volume mapping must match.

        cacheDirectory:
            Local cache override for deferred acquisition materialization or
            derived-file retrieval. None uses the source's existing cache
            configuration.

        Returns:
            Runtime dictionary containing localPath, source identity, original
            volume mapping, and the actual on-disk header snapshot.

        Reads file bytes for hashing and headers, not voxel arrays.
        External tools subsequently read voxel data when explicitly invoked.
        Sources must remain unchanged while readers/actions depend on them.

        This establishes source identity and declared volume correspondence.
        Geometry compatibility with acquisition/reference grids must still be
        checked by the scientific action before estimation/application.

        Does not replace scan.localPath, scan._backing, scan._data, or metadata.
        """
        from pathlib import Path

        from .pglExternalTools import _copyProvenance, pglExternalTool
        from .pglMRI import pglMRINiftiMetadata
        from .pglPipeline import pglProductSelector
        from .pglSession import pglSession

        if not isinstance(session, pglSession) or session.mri is None:
            raise ValueError("Image-source resolution requires a session with MRI scans.")

        source = _copyProvenance(source)
        if type(source) is not dict:
            raise TypeError("source must be an explicit image-source dictionary.")
        if type(source.get("schemaVersion")) is not int or source["schemaVersion"] != 1:
            raise ValueError("Unsupported image-source version.")

        kind = source.get("kind")
        expectedFields = {"schemaVersion", "kind", "scanUUID"}
        if kind == "derived":
            expectedFields |= {"productID", "artifactRole"}
        elif kind != "acquisition":
            raise ValueError("Image-source kind must be acquisition or derived.")

        if set(source) != expectedFields:
            raise ValueError("Invalid image-source fields.")

        scanUUID = source["scanUUID"]
        if not isinstance(scanUUID, str) or not scanUUID.strip():
            raise ValueError("Image source requires a scan UUID.")

        matches = [
            (index, scan)
            for index, scan in enumerate(session.mri.scans)
            if scan.uuid == scanUUID
        ]
        if len(matches) != 1:
            raise ValueError("Image source scan UUID is absent or ambiguous in session.mri.scans.")

        scanIndex, scan = matches[0]
        expectedIdentity = None
        volumeIndices = None
        productID = None

        if kind == "acquisition":
            stageID = f"acquisition:{scanUUID}"

            # Access the acquisition backing directly. scan.data could expose
            # an edited working image and is not the source contract here.
            if scan._backing is not None:
                cache = scan._cacheDirectory if cacheDirectory is None else cacheDirectory
                if cache is None or not str(cache).strip():
                    raise ValueError("A local cache directory is required for this acquisition source.")

                path = Path(scan._backing.materialize(cache))
                expectedIdentity = scan._backing.expectedIdentity

            elif scan.localPath:
                path = Path(scan.localPath).expanduser().absolute()
            else:
                raise ValueError(f"Scan {scanIndex} has no acquisition source.")

        else:
            productID = source["productID"]
            role = source["artifactRole"]

            for label, value in (("productID", productID), ("artifactRole", role)):
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{label} must be a nonblank string.")

            # Pinned resolution automatically records exact product consumption
            # when invoked inside an action.
            selector = pglProductSelector(productID=productID)
            product = selector.resolve(session)
            if product is None:
                raise ValueError("The explicitly selected image product is unavailable.")

            artifact = product.artifacts.get(role)
            if not isinstance(artifact, dict):
                raise ValueError(f"Image product has no artifact role {role!r}.")

            imageStages = product.metadata.get("imageStages")
            stage = imageStages.get(role) if isinstance(imageStages, dict) else None

            if not isinstance(stage, dict) or set(stage) != {"scanUUID", "volumeIndices"}:
                raise ValueError("Derived image product lacks an explicit image-stage association.")
            if stage["scanUUID"] != scanUUID:
                raise ValueError("Derived image belongs to a different acquisition scan.")

            volumeIndices = stage["volumeIndices"]
            if (
                type(volumeIndices) is not list or not volumeIndices
                or any(type(index) is not int or index < 0 for index in volumeIndices)
                or len(set(volumeIndices)) != len(volumeIndices)
            ):
                raise ValueError("Derived image volumeIndices must contain unique nonnegative original indices.")

            attachmentName = artifact["attachmentName"]
            attachment = session.derivedFiles.get(attachmentName)
            if attachment is None:
                raise ValueError("The declared image payload is not attached; it may have been discarded.")

            expectedIdentity = {key: artifact[key] for key in ("sha256", "size_bytes")}
            if any(attachment.get(key) != value for key, value in expectedIdentity.items()):
                raise ValueError("The image attachment no longer matches its recorded product identity.")

            path = session.getDerivedFile(attachmentName, cacheDirectory=cacheDirectory)
            if path is None:
                raise ValueError("The declared image payload could not be retrieved.")

            path = Path(path)
            stageID = f"product:{productID}:{role}"

        if not path.is_file() or not path.name.lower().endswith((".nii", ".nii.gz")):
            raise ValueError("Resolved image source must be an existing .nii or .nii.gz file.")

        # Verify the actual file, including local-only acquisition sources and
        # callers whose retrieval implementation returned an unverified path.
        identity = pglExternalTool._fileIdentity(path)
        if expectedIdentity is not None and identity != expectedIdentity:
            raise ValueError("Resolved image bytes differ from their expected identity.")

        snapshot = pglMRINiftiMetadata.read(path)
        dimensions = snapshot["fields"].get("dim")
        if (
            not isinstance(dimensions, list) or not dimensions
            or type(dimensions[0]) is not int or dimensions[0] not in (3, 4)
            or len(dimensions) <= dimensions[0]
            or any(type(size) is not int or size <= 0 for size in dimensions[1:dimensions[0] + 1])
        ):
            raise ValueError("Image-source resolution supports valid 3D/4D images only.")

        volumeCount = dimensions[4] if dimensions[0] == 4 else 1

        if kind == "acquisition":
            original = scan.sourceMetadata.get("nifti")
            if original is not None and not pglMRINiftiMetadata._originalSnapshotsMatch(original, snapshot):
                raise ValueError("Acquisition header differs from its preserved original snapshot.")
            volumeIndices = list(range(volumeCount))

        elif len(volumeIndices) != volumeCount:
            raise ValueError(
                f"Derived image stores {volumeCount} volumes but declares "
                f"{len(volumeIndices)} original-volume indices."
            )

        if expectedMotionSource is not None:
            expected = _copyProvenance(expectedMotionSource)
            if type(expected) is not dict:
                raise TypeError("expectedMotionSource must be a motion scan record.")

            comparisons = {
                "scanUUID": scanUUID,
                "sourceStageID": stageID,
                "sourceIdentity": identity,
                "volumeIndices": volumeIndices,
            }
            for field, actual in comparisons.items():
                if expected.get(field) != actual:
                    raise ValueError(f"Resolved image does not match the motion product's {field}.")

        return {
            "schemaVersion": 1,
            "source": source,
            "scanIndex": scanIndex,
            "scanUUID": scanUUID,
            "sourceStageID": stageID,
            "sourceIdentity": identity,
            "volumeIndices": list(volumeIndices),
            "volumeCount": volumeCount,
            "localPath": path,
            "nifti": snapshot,
            "productID": productID,
        }
        
    ################################################################
    # Apply motion mappings on original acquisition grids
    ################################################################
    @staticmethod
    @operationProgress("Applying MRI motion correction")
    def _applyWithinRunMotion(action, session, productRecord, *, outputName, runAlignmentRecord=None, outputLabel=None):
        """Apply exact acquisition-based motion and publish Zarr replacements.

        Supports interpreted within-run motion and optional matching-grid
        between-run alignment derived from that exact motion product.

        Scientific input:
            Original acquisitions with full original volume sequences.
            Existing corrected stages may be replaced, but are not resampled.

        Sampling:
            Output acquisition voxel -> common reference -> run reference
                -> original input volume.

            Cubic SciPy interpolation, constant-zero boundary, float32 output.
            Each output volume is sampled once using the composed mapping.

        Storage/execution:
            Compressed inputs are decompressed once into local working .nii
            files. Volume reads then use NiBabel's memory-mapped proxy.
            Delayed correction tasks are written through the Zarr publisher
            using a synchronous Dask scheduler.

        Progress:
            Reports acquisition/artifact preflight, decompression, correction,
            Zarr computation/writing, and final identity verification.
            Text updates are captured by the action console logger.

        Does not allocate a full corrected run. Individual volumes,
        interpolation workspace, and storage buffers still require memory.

        Registration remains uncommitted until the action succeeds. A failed
        final identity check fails the action; no current stage is switched.

        Successful working .nii files and Zarr bundles remain cached.
        This function does not evict files or close other consumers' readers.
        Acquisition sources must remain immutable throughout processing.
        """
        _progress = currentProgress()
        import time
        from copy import deepcopy
        from pathlib import Path

        import dask
        import dask.array as da
        import nibabel as nib
        import numpy as np
        from dask import delayed
        from dask.diagnostics import ProgressBar
        from scipy.ndimage import affine_transform

        from .pglData import pglDataMatrix
        from .pglExternalTools import pglExternalTool
        from .pglMRI import pglMRIData, pglMRITransforms
        from .pglPipeline import pglActionStatus
        from .pglSession import pglSession

        if not isinstance(session, pglSession) or session.mri is None:
            raise ValueError("Motion application requires a session with MRI scans.")
        if session.mri._getSession() is not session:
            raise ValueError("MRI collection is not bound to this session.")
        if session._failedActionIDs or session.mri._failedActionIDs:
            raise ValueError("Cannot apply motion to a working object with unresolved failures.")

        if (
            not isinstance(outputName, str) or not outputName.strip()
            or any(character in outputName for character in ("\x00", "\n", "\r"))
        ):
            raise ValueError("outputName must be a nonblank string without NUL or newlines.")

        for entry in session.actionHistory:
            if entry.actionStatus != pglActionStatus.SUCCESS: continue
            if any(
                record.get("name") == outputName
                and record.get("recordStatus") == "committed"
                for record in entry.actionProducts
            ):
                raise ValueError(f"Product {outputName!r} already exists.")

        statusOutput("Motion preflight: validating motion-product metadata.", flush=True)
        motionByScan = pglMRITransforms.validateMotionProduct(productRecord)
        if productRecord["metadata"]["schemaVersion"] < 2:
            raise ValueError("Application requires interpreted motion.")

        compositePlan = None
        alignmentByScan = {}
        compositeByScan = {}

        if runAlignmentRecord is not None:
            alignment = pglMRITransforms.validateRunAlignmentProduct(runAlignmentRecord)
            alignmentByScan = {
                record["scanUUID"]: record
                for record in alignment["scans"]
            }
            selectedUUIDs = list(alignmentByScan)
        else:
            selectedUUIDs = list(motionByScan)

        # Capture the current stages before computation. They are replacement
        # targets, not implicit scientific inputs for acquisition transforms.
        committedStages, _ = session.mri._getCommittedImageStages()
        replacesByScan = {}

        for scanUUID in selectedUUIDs:
            current = pglMRIData._resolveImageStage(scanUUID, committedStages)
            replacesByScan[scanUUID] = (
                f"acquisition:{scanUUID}" if current is None else current["stageID"]
            )

        positions = {}
        for index, scan in enumerate(session.mri.scans):
            positions.setdefault(scan.uuid, []).append(index)

        for scanUUID in selectedUUIDs:
            if len(positions.get(scanUUID, [])) != 1:
                raise ValueError("A motion acquisition is absent or ambiguous in the current MRI collection.")

        # uncompressed sources and corrected images: in the session's working folder in the cache (pglSession._workingFolder)
        outputCache = session._workingFolder("motionCorrection")

        statusOutput(f"Motion working cache: {outputCache}", flush=True)
        statusOutput("Compressed sources will be expanded once; allow space for uncompressed inputs and corrected Zarr outputs.", flush=True)

        verifiedArtifacts = []
        jobs = []

        def scanLabel(index):
            name = " ".join((session.mri.scans[index].name or "unnamed").split())
            return f"scan {index} {name!r}"

        def readArtifact(ownerRecord, role, expectedShape):
            """Retrieve, verify, and read one exact numerical artifact."""
            statusOutput(f"  Retrieving transform artifact: {role}", flush=True)

            artifact = ownerRecord["artifacts"][role]
            attachment = session.derivedFiles.get(artifact["attachmentName"])
            expected = {key: artifact[key] for key in ("sha256", "size_bytes")}

            if attachment is None or any(attachment.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Motion artifact {role!r} is missing or has a different identity.")

            path = session.getDerivedFile(artifact["attachmentName"])
            if path is None:
                raise ValueError(f"Motion artifact {role!r} could not be retrieved.")
            path = Path(path)

            if pglExternalTool._fileIdentity(path) != expected:
                raise ValueError(f"Motion artifact {role!r} failed byte verification.")

            values = np.loadtxt(path, comments="#", ndmin=2)
            if values.shape != expectedShape or not np.isfinite(values).all():
                raise ValueError(f"Motion artifact {role!r} has invalid dimensions or values.")

            verifiedArtifacts.append((path, expected))
            return values

        withinRunRows = {}
        alignmentRows = {}

        def readWithinRunMatrices(motion):
            role = motion["matricesRole"]
            if role not in withinRunRows:
                withinRunRows[role] = readArtifact(productRecord, role, (len(motion["volumeIndices"]), 12))
            return withinRunRows[role]

        def readAlignmentMatrices(entry):
            role = entry["matricesRole"]
            if role not in alignmentRows:
                alignmentRows[role] = readArtifact(runAlignmentRecord, role, (1, 12))
            return alignmentRows[role]

        if runAlignmentRecord is not None:
            statusOutput("Motion preflight: composing between-run and within-run sampling maps.", flush=True)
            compositePlan = pglMRITransforms.composeRunMotion(
                productRecord, runAlignmentRecord, readMatrices=readWithinRunMatrices, readAlignmentMatrices=readAlignmentMatrices,
            )
            compositeByScan = {record["scanUUID"]: record for record in compositePlan["scans"]}

        def requireSourceBytesUnchanged(label):
            """Check actual acquisition and transform bytes around computation."""
            statusOutput(label, flush=True)

            for position, job in enumerate(jobs):
                source = job["source"]
                statusOutput(
                    f"  Verifying acquisition scan {source['scanIndex']} "
                    f"({position} of {len(jobs)} completed).",
                    flush=True,
                )
                if pglExternalTool._fileIdentity(source["localPath"]) != source["sourceIdentity"]:
                    raise ValueError("An acquisition source changed during correction.")

            statusOutput(f"  Verifying {len(verifiedArtifacts)} transform artifacts.", flush=True)
            for path, expected in verifiedArtifacts:
                if pglExternalTool._fileIdentity(path) != expected:
                    raise ValueError("A transform artifact changed during correction.")

        try:
            # Validate all scientific sources/transforms before correction.
            for scanPosition, scanUUID in enumerate(selectedUUIDs):
                motion = motionByScan[scanUUID]
                scanIndex = positions[scanUUID][0]

                statusOutput(
                    f"\nMotion preflight: {scanLabel(scanIndex)} "
                    f"({scanPosition} of {len(selectedUUIDs)} completed).",
                    flush=True,
                )

                if motion["sourceStageID"] != f"acquisition:{scanUUID}":
                    raise ValueError(
                        "This application engine supports original acquisition "
                        "motion sources only."
                    )

                statusOutput("  Resolving original acquisition and checking its identity/header.", flush=True)
                source = progressCall(_progress, 0.04 + 0.16 * scanPosition / len(selectedUUIDs), 0.04 + 0.16 * (scanPosition + 1) / len(selectedUUIDs), f"Preflight scan {scanIndex} — retrieving and verifying acquisition", pglActionsMRI._resolveImageSource, session, {"schemaVersion": 1, "kind": "acquisition", "scanUUID": scanUUID}, expectedMotionSource=motion)
                count = source["volumeCount"]

                matrices = readWithinRunMatrices(motion)
                readArtifact(
                    productRecord, motion["motionParametersRole"], (count, 6),
                )

                statusOutput("  Checking acquisition geometry and sampling transforms.", flush=True)
                image = nib.load(str(source["localPath"]), mmap=True)
                physical = image.get_qform(coded=True)[0]
                sourceFrame = motion["interpretation"]["voxelFrame"]

                if len(image.shape) != 4:
                    raise ValueError("Motion application requires a four-dimensional source.")
                if physical is None or image.header.get_xyzt_units()[0] != "mm":
                    raise ValueError("Application requires a coded millimeter acquisition qform.")
                if (
                    list(image.shape[:3]) != sourceFrame["spatialShape"]
                    or not np.allclose(
                        physical, sourceFrame["voxelToPhysicalMM"],
                        rtol=0, atol=0.0001,
                    )
                ):
                    raise ValueError("Motion interpretation does not describe the acquisition grid.")

                if compositePlan is None:
                    transforms = pglMRITransforms._resolveMotionInterpretation(productRecord, motion, matrices)["voxelTransforms"]
                    alignment = None
                else:
                    if productRecord["metadata"]["schemaVersion"] == 2:
                        pglMRITransforms._resolveMotionInterpretation(productRecord, motion, matrices)
                    alignment = alignmentByScan[scanUUID]

                    if not alignment["isReference"]:
                        rows = readAlignmentMatrices(alignment)
                        readArtifact(
                            runAlignmentRecord, alignment["motionParametersRole"], (1, 6),
                        )
                        if runAlignmentRecord["metadata"]["schemaVersion"] == 1:
                            pglMRITransforms._resolveRunAlignmentTransform(alignment, rows)

                    transforms = [
                        item["transform"]
                        for item in compositeByScan[scanUUID]["composites"]
                    ]

                if len(transforms) != count:
                    raise ValueError("There must be one sampling transform per source volume.")

                validatedTransforms = []
                for transform in transforms:
                    validated = pglMRITransforms._validateTransform(transform)
                    if (
                        validated["purpose"] != "sampling"
                        or validated["interpretationStatus"] != "validated"
                        or validated["domainFrame"] != sourceFrame
                        or validated["codomainFrame"] != sourceFrame
                    ):
                        raise ValueError("Sampling mappings do not connect the acquisition grid to itself.")
                    validatedTransforms.append(validated)

                statusOutput("  Constructing lazy source metadata; no voxel computation is expected.", flush=True)
                sourceMatrix = pglMRIData.fromNifti(
                    source["localPath"],
                    scanUUID=scanUUID,
                    sourceStageID=source["sourceStageID"],
                    volumeIndices=source["volumeIndices"],
                    name=f"motionSource_scan{scanIndex:02d}",
                )

                # Retain the wrapper immediately so failure cleanup can close it.
                job = {
                    "motion": motion,
                    "source": source,
                    "sourceMatrix": sourceMatrix,
                    "transforms": validatedTransforms,
                    "alignment": alignment,
                    "shape": tuple(image.shape),
                }
                jobs.append(job)

                sourceData = pglMRIData.validate(sourceMatrix)
                if tuple(sourceData.shape) != tuple(image.shape):
                    raise ValueError("Source tensor dimensions differ from the verified image.")
                if not np.allclose(sourceData.attrs["pglMRI"]["affine"], image.affine, rtol=0, atol=1e-8):
                    raise ValueError("Source tensor affine differs from the verified image.")

                statusOutput(f"  Preflight complete: {scanPosition + 1} of {len(selectedUUIDs)} scans.", flush=True)

            # Build uncompressed working sources once. The original source path
            # and compressed content identity remain authoritative provenance.
            for position, job in enumerate(jobs):
                source = job["source"]
                statusOutput(
                    f"\nPreparing volume reads for scan {source['scanIndex']} "
                    f"({position} of {len(jobs)} prepared).",
                    flush=True,
                )
                job["volumePath"] = progressCall(_progress, 0.20 + 0.15 * position / len(jobs), 0.20 + 0.15 * (position + 1) / len(jobs), f"Preparing scan {source['scanIndex']} — uncompressed volume access", pglMRIData.prepareVolumeSource, source["localPath"], cacheDirectory=outputCache)

                preparedImage = nib.load(str(job["volumePath"]), mmap=True)
                if tuple(preparedImage.shape) != job["shape"]:
                    raise ValueError("Prepared volume source has different dimensions.")
                if not np.allclose(
                    preparedImage.affine,
                    job["sourceMatrix"].data.attrs["pglMRI"]["affine"],
                    rtol=0, atol=1e-8,
                ):
                    raise ValueError("Prepared volume source has different geometry.")

                details = job["volumePath"].stat()
                job["volumeStat"] = (details.st_size, details.st_mtime_ns)

            totalVolumes = sum(job["source"]["volumeCount"] for job in jobs)
            statusOutput(
                f"\nReady to correct {totalVolumes} volumes across {len(jobs)} scans.\n"
                "Scientific input: original acquisition. Existing corrected images are replacement targets only.\n"
                f"Zarr output cache: {outputCache / 'mriImages'}",
                flush=True,
            )

            correctionProgress = {
                "completed": 0,
                "lastReport": time.monotonic(),
            }

            def correctVolume(filename, row, mapping, spatialShape, scanIndex, scanCount, scanProgress):
                """Read and sample one uncompressed acquisition volume."""
                if scanProgress["started"] is None:
                    scanProgress["started"] = time.monotonic()
                    statusOutput(f"\nCorrecting scan {scanIndex}: {scanCount} volumes.", flush=True)

                sourceImage = nib.load(filename, mmap=True)
                volume = np.asarray(sourceImage.dataobj[..., row], dtype=np.float32)

                if volume.shape != spatialShape or not np.isfinite(volume).all():
                    raise ValueError("Source volume has invalid dimensions or nonfinite values.")

                corrected = affine_transform(
                    volume,
                    matrix=mapping[:3, :3],
                    offset=mapping[:3, 3],
                    output_shape=spatialShape,
                    output=np.float32,
                    order=3,
                    mode="constant",
                    cval=0,
                    prefilter=True,
                )
                if not np.isfinite(corrected).all():
                    raise ValueError("Motion correction produced nonfinite values.")

                # Synchronous scheduler: these counters are updated serially.
                # Completion order is not assumed to match volume-index order.
                scanProgress["completed"] += 1
                correctionProgress["completed"] += 1
                now = time.monotonic()

                if (
                    scanProgress["completed"] == 1
                    or scanProgress["completed"] == scanCount
                    or now - correctionProgress["lastReport"] >= 10
                ):
                    statusOutput(
                        f"  Scan {scanIndex}: {scanProgress['completed']}/{scanCount} "
                        f"volumes corrected; total {correctionProgress['completed']}/{totalVolumes}; "
                        f"last original volume index {row}; "
                        f"{now - scanProgress['started']:.1f}s elapsed for this scan.",
                        flush=True,
                    )
                    correctionProgress["lastReport"] = now

                # Returning a corrected volume is not the same as completing
                # its Zarr write. The Dask/write messages cover that phase.
                return corrected

            replacements = []

            for job in jobs:
                source = job["source"]
                spatialShape = job["shape"][:3]
                scanProgress = {"completed": 0, "started": None}
                volumes = []

                for row, transform in enumerate(job["transforms"]):
                    task = delayed(correctVolume, pure=False)(
                        str(job["volumePath"]),
                        row,
                        np.asarray(transform["matrix"], dtype=float),
                        spatialShape,
                        source["scanIndex"],
                        source["volumeCount"],
                        scanProgress,
                    )
                    volumes.append(da.from_delayed(task, shape=spatialShape, dtype=np.float32))

                correctedData = job["sourceMatrix"].data.copy(deep=False)
                correctedData.attrs = deepcopy(job["sourceMatrix"].data.attrs)
                correctedData.data = da.stack(volumes, axis=3)
                correctedData.attrs["pglMRI"]["niftiMetadataRole"] = "sourceHeaderSnapshot"

                correctedMatrix = pglDataMatrix(
                    correctedData,
                    name=f"{outputName}_scan{source['scanIndex']:02d}",
                )
                correctedMatrix.provenance = {
                    "operation": "motionCorrection",
                    "scanUUID": source["scanUUID"],
                    "sourceStageID": source["sourceStageID"],
                    "sourceIdentity": deepcopy(source["sourceIdentity"]),
                    "originalNifti": deepcopy(source["nifti"]),
                }
                pglMRIData.validate(correctedMatrix)

                replacements.append({
                    "scanNum": source["scanIndex"],
                    "matrix": correctedMatrix,
                    "inputStageID": source["sourceStageID"],
                    "replacesStageID": replacesByScan[source["scanUUID"]],
                })

            productIDs = [productRecord["productID"]]
            metadata = {
                "schemaVersion": 2,
                "operation": (
                    "withinRunMotionApplication"
                    if runAlignmentRecord is None else
                    "withinAndBetweenRunMotionApplication"
                ),
                "appliedMotionProductID": productRecord["productID"],
                "appliedProducerActionID": productRecord["producerActionID"],
                "appliedScanUUIDs": list(selectedUUIDs),
                "sources": [
                    {
                        "scanUUID": job["source"]["scanUUID"],
                        "sourceStageID": job["source"]["sourceStageID"],
                        "sourceIdentity": deepcopy(job["source"]["sourceIdentity"]),
                        "volumeCount": job["source"]["volumeCount"],
                    }
                    for job in jobs
                ],
                "outputGrid": "originalAcquisition",
                "outputStorage": "pgl.matrix.zarr.v1",
                "spatialInterpolationCountPerOutput": 1,
                "sampling": {
                    "implementation": "scipy.ndimage.affine_transform",
                    "order": 3,
                    "mode": "constant",
                    "cval": 0.0,
                    "prefilter": True,
                    "outputDtype": "float32",
                },
                "execution": {
                    "scheduler": "synchronous",
                    "volumeTaskOrder": "schedulerDefined",
                    "timeChunkSize": 1,
                    "inputAccess": "uncompressedNiftiProxy",
                },
            }

            if runAlignmentRecord is not None:
                productIDs.append(runAlignmentRecord["productID"])
                metadata.update({
                    "appliedRunAlignmentProductID": runAlignmentRecord["productID"],
                    "appliedRunAlignmentProducerActionID": runAlignmentRecord["producerActionID"],
                    "composition": {"kind": compositePlan["kind"], "schemaVersion": compositePlan["schemaVersion"], "gridToleranceMM": compositePlan["gridToleranceMM"]},
                })

            progressCall(_progress, 0.35, 0.40, "Verifying source bytes before correction", requireSourceBytesUnchanged, "\nVerifying original source and transform bytes before correction.")

            statusOutput(
                "\nStarting correction and Zarr publication. "
                "The progress bar measures Dask tasks, not bytes or volumes.",
                flush=True,
            )
            with dask.config.set(scheduler="synchronous"):
                with noProgressBar(minimum=0, dt=0.5):
                    registered = progressCall(_progress, 0.40, 0.92, "Correcting volumes and writing Zarr replacements", session.mri.publishImageReplacements, action, replacements, outputName=outputName, cacheDirectory=outputCache, metadata=metadata, inputProductIDs=productIDs, label=outputLabel)

            statusOutput("\nZarr publication finished. Checking working source files.", flush=True)
            for job in jobs:
                details = job["volumePath"].stat()
                if (details.st_size, details.st_mtime_ns) != job["volumeStat"]:
                    raise ValueError("A prepared volume source changed during correction.")

            progressCall(_progress, 0.92, 0.99, "Final source and transform verification", requireSourceBytesUnchanged, "Performing final original-source and transform byte verification.")
            statusOutput(
                "Motion application validated. Returning to the action runner "
                "for product commitment and retention.",
                flush=True,
            )
            return registered

        finally:
            # These wrappers belong only to this invocation. Published matrices
            # were independently reopened from Zarr and are not closed here.
            for job in jobs:
                job["sourceMatrix"].close()
    
    ################################################################
    # Present a completed motion product
    ################################################################
    @staticmethod
    def _showMotionProduct(session, productID):
        """Display completed motion results without repeating estimation."""
        import matplotlib.pyplot as plt

        product = session.getProduct(productID=productID)
        if product is None: return
        figures = product.display()
        if figures:
            plt.show(block=False)
            
    _actionHeader_motion = "Motion correction"

    ################################################################
    # Estimate within-run motion using AFNI
    ################################################################
    class mriEstimateMotionAFNI(pglDeferredAction):
        """Estimate rigid motion and optionally correct original acquisitions.

        scanIndices are zero-based session.mri.scans indices.
        When omitted, saved scan/run matches are selected automatically.
        Without saved correspondence, configuration prompts for scans.
        Single-volume acquisitions cannot be motion-corrected.

        This initial action accepts original acquisition sources only.
        No dummy removal or temporal correction is implicit. Every acquired
        volume is aligned, but referenceVolume picks from the kept volumes:
        after mriRemoveSteadyStateVolumes, "first" is the first kept volume.

        Default execution estimates and applies within-run correction.
        deferApply=True registers motion without creating corrected images.

        Corrected data remain on each original acquisition grid.

        The inherited _run() coordinates _estimate() and _apply().
        """
        EXTERNAL_TOOLS = ("afni",)
        scanIndices = List(Int(), default_value=None, allow_none=True, textList=True, patternHint="blank: every scan linked to a run", help="Zero-based MRI scan indices, e.g. 4, 5, 6; None (blank) uses every scan linked to a run (saved scan/run matches) when it runs, or, configured with a session without matches, opens a selection")
        referenceVolume = Union([Int(min=0), Enum(["mid", "middle", "first", "last"])], default_value="mid", help="Reference within each scan's kept volumes (after steady-state removal): mid (default), middle, first, last, or a zero-based index into the kept volumes.")
        twoPass = Bool(True, help="Use AFNI two-pass motion estimation.")
        outputName = Unicode("motion", help="Name of the motion-estimation product.")
        outputLabel = Unicode("Head motion estimates", help="Readable title of the product, shown in the database viewer's history. outputName stays the name session.getProduct() selects it by.")
        correctedOutputName = Unicode("motionCorrected", help="Name of the corrected-image product.")
        correctedOutputLabel = Unicode("Motion-corrected images", help="Readable title of the corrected-image product, shown in the database viewer's history.")
        showMotion = Bool(True, help="Display motion plots after successful execution.")
        afniDirectory = Unicode(default_value=None, allow_none=True, help="AFNI executable directory; None uses ordinary discovery.")
        timeout = Float(default_value=None, allow_none=True, help="Per-scan estimation timeout in seconds.")

        ################################
        # Configure and select scans
        ################################
        def configure(self, session=None, **kwargs) -> bool:
            """Configure motion estimation using matches or an explicit picker.

            Explicit indices bypass selection. Saved scan/run matches are
            selected automatically; without correspondence, a picker opens.

            Reference rules are resolved independently for each acquisition.
            Single-volume acquisitions are omitted.
            Returns False on cancellation or unavailable selection.
            """
            from .pglPipeline import pglActionStatus
            from .pglSession import pglSession

            # Cancellation must not leave a previous configured status active.
            self.status = pglActionStatus.INITIALIZED
            self.configureTraits(**kwargs)

            if session is not None and (not isinstance(session, pglSession) or session.mri is None):
                raise ValueError("Scan selection requires a session with MRI scans.")

            if self.scanIndices is not None:
                # Explicit indices support noninteractive pipeline setup.
                indices = self.scanIndices
                if not indices or any(type(index) is not int or index < 0 for index in indices):
                    raise ValueError("scanIndices must contain nonnegative integer indices.")
                if len(set(indices)) != len(indices):
                    raise ValueError("scanIndices must not contain duplicates.")
                if session is not None:
                    pglActionsMRI._selectAcquisitionScans(session.mri, indices)

                super().configure(session=session)
                return self.isConfigured()

            if session is None:
                # e.g. a pipeline step: the scans linked to runs are found when it runs (_estimate)
                super().configure()
                return self.isConfigured()

            matchedIndices = (
                None
                if session.scanRunCorrespondence is None else
                [scanIndex for scanIndex, _ in session.getScanRunMatches()]
            )
            if matchedIndices == []:
                pglMessages.warning("No MRI scans are matched to behavioral runs.", level=1)
                return False

            selectedScans = pglActionsMRI._selectAcquisitionScans(
                session.mri,
                matchedIndices,
            )
            scanLabels = []
            eligibleIndices = []

            for scanRecord in selectedScans:
                scanIndex = scanRecord["scanIndex"]
                scan = session.mri.scans[scanIndex]

                try:
                    # from the acquisition header only, never scan.data
                    volumeCount = pglActionsMRI._scanVolumeCount(session, scanIndex)

                    # Single-volume scans are normal, but have no within-run
                    # motion to estimate. Do not print a message for each one.
                    if volumeCount < 2: continue

                    # Removal configured but not yet run is not visible here;
                    # _estimate() resolves the rule again at run time.
                    referenceIndex = self._resolveReferenceVolume(volumeCount, session.mri.getDiscardedVolumes(scanIndex))

                except Exception as error:
                    pglMessages.warning(f"Cannot offer MRI scan {scanIndex}: {error}", level=1)
                    continue

                scanName = scan.name.replace("\n", " ").replace("\r", " ")
                scanLabels.append(f"{scanIndex}: {scanName} — {volumeCount} volumes; reference {referenceIndex} (zero-based)")
                eligibleIndices.append(scanIndex)

            if not scanLabels:
                pglMessages.warning("No scans support within-run motion with the requested reference volume.", level=1)
                return False

            if matchedIndices is None:
                from .pglDialog import pglDialogs

                selectedPositions = pglDialogs.selectItems(
                    scanLabels,
                    title=f"Select MRI scans — within-run reference: {self.referenceVolume}",
                )
                if selectedPositions is None:
                    pglMessages.message("Motion scan selection cancelled; no processing was started.")
                    return False

                # Dialog indices refer to scanLabels, not session.mri.scans.
                indices = [eligibleIndices[position] for position in selectedPositions]
                pglActionsMRI._selectAcquisitionScans(session.mri, indices)
                self.scanIndices = indices
            else:
                # the scans linked to runs: shown here, found again when it runs (scanIndices stays None, so a pipeline made
                # from this history runs on the scans linked in the session it runs on, not on these)
                pglMessages.print("Scans linked to runs, to correct for motion when it runs:\n  " + "\n  ".join(scanLabels))

            super().configure(session=session)
            return self.isConfigured()
        
        ################################################################
        # Estimate through the inherited deferred-action coordinator
        ################################################################
        def _estimate(self, session):
            """Estimate all selected scans, then attach and register outputs."""
            import math
            from pathlib import Path

            import nibabel as nib

            from .pglExternalTools import pglAFNI
            from .pglMRI import pglMRITransforms
            from .pglSession import pglSession

            self._motionRecord = None
            if not isinstance(session, pglSession) or session.mri is None:
                raise ValueError("Motion estimation requires a session with MRI scans.")

            for name in (self.outputName, self.correctedOutputName):
                if not name.strip(): raise ValueError("Product names must not be blank.")
            if self.outputName == self.correctedOutputName:
                raise ValueError("Motion and corrected-image products need different names.")

            existing = {
                record["name"]
                for entry in session.actionHistory
                for record in entry.actionProducts
                if record.get("recordStatus") == "committed"
            }
            requestedNames = {self.outputName}
            if not self.deferApply: requestedNames.add(self.correctedOutputName)
            if requestedNames & existing:
                raise ValueError(f"Output products already exist: {sorted(requestedNames & existing)}")

            # the scans chosen, else every scan linked to a run (with more than one volume), as the session is now
            scanIndices = self.scanIndices
            if scanIndices is None:
                scanIndices = [index for index in pglActionsMRI._linkedScanIndices(session, "Motion estimation") if pglActionsMRI._scanVolumeCount(session, index) >= 2]
                if not scanIndices: raise ValueError("None of the MRI scans linked to runs has more than one volume, so there is no within-run motion to estimate.")
                pglMessages.message(f"Estimating motion for the scans linked to runs: {', '.join(map(str, scanIndices))}.")

            # Within-run motion needs acquisition selection, not cross-run
            # geometry grouping or selection of a reference run.
            selectedScans = pglActionsMRI._selectAcquisitionScans(session.mri, scanIndices)

            sources = []
            for scanRecord in selectedScans:
                source = pglActionsMRI._resolveImageSource(
                    session,
                    {
                        "schemaVersion": 1,
                        "kind": "acquisition",
                        "scanUUID": scanRecord["scanUUID"],
                    },
                )

                # Preflight every selected scan before launching AFNI.
                # Keep the configured rule unchanged; resolve it per source.
                # Removed volumes are read now, not at configure time, so a
                # removal queued earlier in the same chain is respected.
                discarded = session.mri.getDiscardedVolumes(source["scanIndex"]) or []
                try:
                    referenceIndex = self._resolveReferenceVolume(source["volumeCount"], discarded)
                except ValueError as error:
                    raise ValueError(f"MRI scan {source['scanIndex']}: {error}") from error

                sources.append((source, referenceIndex, discarded))

            afni = pglAFNI(directory=self.afniDirectory)
            generated = []
            invocationIDs = []

            for source, referenceIndex, discarded in sources:
                scanName = session.mri.scans[source["scanIndex"]].name.replace("\n", " ").replace("\r", " ")
                keptNote = f" of the volumes kept after removing {len(discarded)}" if discarded else ""
                pglMessages.message(
                    f"Estimating within-run motion: scan {source['scanIndex']} {scanName!r}\n"
                    f"  Aligning {source['volumeCount']} volumes to this scan's original "
                    f"volume {referenceIndex} (zero-based; selection: {self.referenceVolume}{keptNote}).\n"
                    "  No alignment to other scans is performed."
                )

                result = afni.volreg(
                    source["localPath"],
                    referenceVolume=referenceIndex,
                    twoPass=self.twoPass,
                    cacheDirectory=session._workingFolder("motionEstimation"),
                    timeout=self.timeout,
                    sourceStageID=source["sourceStageID"],
                    physicalSpaceID=f"acquisitionPhysical:{source['scanUUID']}",
                )
                if result is None: raise RuntimeError("AFNI motion estimation did not return a result.")

                details = result.provenance["invocation"]["result"]
                if details["sourceIdentity"] != source["sourceIdentity"]:
                    raise ValueError("AFNI input identity differs from the resolved acquisition.")

                image = nib.load(source["localPath"])
                units = image.header.get_xyzt_units()[1]
                secondsPerUnit = {"sec": 1.0, "msec": 0.001, "usec": 0.000001}.get(units)
                tr = None if secondsPerUnit is None else float(image.header.get_zooms()[3] * secondsPerUnit)
                if tr is not None and (not math.isfinite(tr) or tr <= 0): tr = None

                interpretation = details["interpretation"]
                pglMRITransforms.motionSummary(
                    interpretation["voxelTransforms"],
                    volumeIndices=source["volumeIndices"],
                    referenceVolumeIndex=referenceIndex,
                    trSeconds=tr,
                )
                geometry = {key: interpretation[key] for key in ("adapter", "afniVersion", "afniAttributes", "voxelFrame")}
                generated.append((source, referenceIndex, details["outputs"], geometry, tr))
                invocationIDs.append(result.invocationID)

            files = {}
            records = []

            for source, referenceIndex, outputs, geometry, tr in generated:
                roles = {}
                for outputRole in ("matrices", "motionParameters"):
                    output = outputs[outputRole]
                    label = "transforms" if outputRole == "matrices" else "motionParameters"
                    role = f"scan{source['scanIndex']:02d}_{label}"

                    # Preserve the source extension; version before the extension.
                    extension = Path(output["localPath"]).suffix
                    baseName = f"{self.outputName}_{role}"
                    attachmentName = f"{baseName}{extension}"
                    suffix = 2
                    while attachmentName in session.derivedFiles:
                        attachmentName = f"{baseName}_v{suffix}{extension}"
                        suffix += 1

                    session.addDerivedFile(
                        attachmentName,
                        Path(output["localPath"]),
                        mediaType="text/plain",
                    )
                    attachment = session.derivedFiles[attachmentName]
                    if any(attachment[key] != output[key] for key in ("sha256", "size_bytes")):
                        raise ValueError("Motion output changed before registration.")

                    files[role] = attachmentName
                    roles[outputRole] = role

                # Products record the actual integer reference used for this
                # acquisition. The action configuration retains the rule.
                records.append({
                    "scanIndex": source["scanIndex"],
                    "scanUUID": source["scanUUID"],
                    "sourceStageID": source["sourceStageID"],
                    "sourceIdentity": source["sourceIdentity"],
                    "volumeCount": source["volumeCount"],
                    "referenceVolumeIndex": referenceIndex,
                    "matricesRole": roles["matrices"],
                    "motionParametersRole": roles["motionParameters"],
                    "interpretation": geometry,
                    "timing": {"trSeconds": tr, "volumeTimesSeconds": None},
                })

            metadata = {
                "schemaVersion": 3,
                "operation": "withinRunMotion",
                "backend": "AFNI",
                "matrixConvention": {
                    "format": "AFNI aff12.1D",
                    "producerOption": "3dvolreg -1Dmatrix_save",
                    "mappingStatus": "interpreted",
                },
                "scans": records,
            }

            # Scientific validation belongs before action success, not in QC.
            artifactRecords = {
                role: {
                    "attachmentName": name,
                    **{key: session.derivedFiles[name][key] for key in ("sha256", "size_bytes")},
                }
                for role, name in files.items()
            }
            pglMRITransforms.validateMotionProduct({
                "kind": "rigidMotion",
                "metadata": metadata,
                "artifacts": artifactRecords,
            })

            self._motionRecord = self.registerProduct(
                self.outputName,
                "rigidMotion",
                session=session,
                files=files,
                metadata=metadata,
                invocationIDs=invocationIDs,
            )
            return session
        
        ################################################################
        # Apply this execution's prepared motion product
        ################################################################
        def _apply(self, session):
            """Apply this execution's exact motion result, not a named fallback."""
            if self._motionRecord is None:
                raise RuntimeError("No motion result was prepared by this execution.")

            pglActionsMRI._applyWithinRunMotion(
                self,
                session,
                self._motionRecord,
                outputName=self.correctedOutputName,
                outputLabel=self.correctedOutputLabel,
            )
            return session

        ################################################################
        # Present results after successful history/product finalization
        ################################################################
        def _afterSuccess(self, session):
            """Show the committed motion product when requested."""
            if self.showMotion and self._motionRecord is not None:
                pglActionsMRI._showMotionProduct(session, self._motionRecord["productID"])
                
        ################################################################
        # Resolve the reference independently for each acquisition
        ################################################################
        def _resolveReferenceVolume(self, volumeCount, discarded=None):
            """Resolve a reference rule to a zero-based source-volume index.

            The rule applies to the kept volumes, the same ones getDataMatrix()
            returns, so "first" is the first volume after any steady-state
            removal and an integer counts kept volumes. The result is the
            original acquisition index, which AFNI and the product record use.
            """
            if type(volumeCount) is not int or volumeCount < 2:
                raise ValueError("Within-run motion requires at least two volumes.")

            removed = set(discarded or [])
            kept = [index for index in range(volumeCount) if index not in removed]
            if not kept: raise ValueError("Every volume in this scan has been removed.")

            choice = self.referenceVolume
            if type(choice) is int:
                position = choice
            elif choice in ("mid", "middle"):
                # For an even count, choose the later of the two middle volumes.
                position = len(kept) // 2
            elif choice == "first":
                position = 0
            elif choice == "last":
                position = len(kept) - 1
            else:
                raise ValueError("referenceVolume must be mid, middle, first, last, or a nonnegative integer.")

            if not 0 <= position < len(kept):
                raise ValueError(f"Reference volume {position} is outside this scan's {len(kept)} kept volumes.")
            return kept[position]
                
                
    ################################################################
    # Apply explicitly selected transforms
    ################################################################
    class mriApplyTransforms(pglAction):
        """Apply within-run motion, optionally with run alignment.

        transforms:
            One rigidMotion selector, or a list containing exactly one
            rigidMotion selector and one runAlignment selector.
            None (the default) applies the transforms estimated for the
            session's scans, found when it runs: its within-run motion
            product (mriEstimateMotionAFNI) and, if there is one, its
            run-alignment product (mriEstimateRunAlignmentAFNI), which must
            have been estimated from that motion. It stops, saying why, if
            there are none, or more than one product of either kind (then
            supply transforms to choose).

        Composite application verifies that runAlignment was estimated from
        the exact supplied motion product.

        Always samples original acquisition data once on each acquisition grid.
        Does not use previously corrected images or discover pending products.

        Nonlinear warps, mismatched-grid application, and derived source stages
        are not yet supported.
        """

        transforms = Union(
            [Instance(pglProductSelector), List(Instance(pglProductSelector))],
            default_value=None,
            allow_none=True,
            help="Motion selector, or motion and run-alignment selectors; None applies the session's own motion and, if any, run alignment.",
        )
        outputName = Unicode("motionCorrected", help="Name of the corrected-image product.")
        outputLabel = Unicode("Motion-corrected images", help="Readable title of the product, shown in the database viewer's history. outputName stays the name session.getProduct() selects it by.")

        # ==============================================================
        # The transforms estimated for the session's scans (transforms None)
        # ==============================================================
        # the kinds of transform products applied, in the order applied: within-run motion, then run alignment
        TRANSFORMKINDS = (("rigidMotion", "within-run motion", "mriEstimateMotionAFNI"), ("runAlignment", "run alignment", "mriEstimateRunAlignmentAFNI"))

        @staticmethod
        def _productNames(session, kind):
            """The names of the committed products of kind in session's history, in the order they were first made, each with the
            productID of its newest version."""
            from .pglPipeline import pglActionStatus

            names = {}
            for entry in session.actionHistory:
                if entry.actionStatus != pglActionStatus.SUCCESS: continue
                for record in entry.actionProducts:
                    if record.get("recordStatus") == "committed" and record.get("kind") == kind: names[record.get("name")] = record.get("productID")
            return names

        @staticmethod
        def _madeBy(session, productID):
            """e.g. "made by history entry 3, mriEstimateMotionAFNI, on 2026-12-27 21:45": the action that made a product, and when."""
            from datetime import datetime

            for index, entry in enumerate(session.actionHistory):
                if any(record.get("productID") == productID for record in entry.actionProducts):
                    try: when = datetime.fromisoformat(str(entry.runDateTime)).strftime("%Y-%m-%d %H:%M")
                    except (TypeError, ValueError): when = None
                    return f"made by history entry {index}, {entry.actionName}" + (f", on {when}" if when else "")
            return "made by an action not in this history"

        def _sessionTransforms(self, session):
            """The transforms estimated for the session's scans, resolved (recorded as inputs): its motion product and, if any, its
            run alignment (estimated from that motion). Raises, saying what to do, when there are none or which to apply is not clear."""
            from .pglMRI import pglMRITransforms

            resolved = {}
            for kind, what, producer in self.TRANSFORMKINDS:
                names = self._productNames(session, kind)
                if len(names) > 1:
                    made = "; ".join(f"{name!r}, {self._madeBy(session, productID)}" for name, productID in names.items())
                    raise ValueError(f"The session has more than one {what} product: {made}. Choose which to apply in transforms, e.g. "
                                     f"pglProductSelector({list(names)[-1]!r}, kind={kind!r}).")
                if not names:
                    if kind == "rigidMotion":
                        raise ValueError(f"The session has no transforms to apply: estimate its within-run motion first ({producer}), or supply transforms.")
                    continue
                resolved[kind] = pglProductSelector(next(iter(names)), kind=kind).resolve(session)

            alignment = resolved.get("runAlignment")
            if alignment is not None:
                estimatedFrom = pglMRITransforms.validateRunAlignmentProduct(alignment.record)["withinRunMotionProductID"]
                if estimatedFrom != resolved["rigidMotion"].productID:
                    raise ValueError(f"The run alignment {alignment.record.get('name')!r} was estimated from an earlier version of the motion product "
                                     f"{resolved['rigidMotion'].record.get('name')!r}. Estimate run alignment again (mriEstimateRunAlignmentAFNI), or supply transforms.")
            return list(resolved.values())

        # ==============================================================
        def _run(self, session):
            """Resolve the transform products (supplied, or the session's own) and apply their validated sampling maps."""
            if self.transforms is None: chosen = self._sessionTransforms(session)
            else:
                selectors = self.transforms if isinstance(self.transforms, list) else [self.transforms]
                if len(selectors) not in (1, 2):
                    raise ValueError("Supply one motion selector, or one motion and one run-alignment selector.")
                chosen = [selector.resolve(session) for selector in selectors]

            # what is applied: each transform, the action that made it, and when
            if all(product is not None for product in chosen):
                what = dict((kind, text) for kind, text, _ in self.TRANSFORMKINDS)
                lines = [f"  {what.get(product.kind, product.kind)} {product.record.get('name')!r}, {self._madeBy(session, product.productID)}" for product in chosen]
                pglMessages.print(("Applying the transforms estimated for the session's scans:" if self.transforms is None else "Applying the transforms supplied:") + "\n" + "\n".join(lines))

            products = {}
            for product in chosen:
                if product is None:
                    raise ValueError("A required transform product could not be resolved.")
                if product.kind not in ("rigidMotion", "runAlignment"):
                    raise ValueError(f"Application is not implemented for {product.kind!r}.")
                if product.kind in products:
                    raise ValueError(f"More than one {product.kind!r} product was supplied.")
                products[product.kind] = product.record

            if "rigidMotion" not in products:
                raise ValueError("Explicitly supply the within-run motion product as well as run alignment.")

            pglActionsMRI._applyWithinRunMotion(
                self,
                session,
                products["rigidMotion"],
                outputName=self.outputName,
                outputLabel=self.outputLabel,
                runAlignmentRecord=products.get("runAlignment"),
            )
            return session

    ################################################################
    # Apply a committed run alignment and its recorded motion dependency
    ################################################################
    class mriApplyAlignment(pglAction):
        """Apply run alignment and its within-run motion in one resampling pass.

        Uses the original acquisitions and the exact motion product recorded
        by the selected alignment. Publishes corrected images on the original
        grids.
        """

        runAlignment = Instance(pglProductSelector, default_value=None, allow_none=True, help="Selector for the committed runAlignment product.")
        outputName = Unicode("motionAndRunAligned", help="Name of the composite-corrected image product.")
        outputLabel = Unicode("Motion- and run-aligned images", help="Readable title of the product, shown in the database viewer's history. outputName stays the name session.getProduct() selects it by.")

        # ==============================================================
        def _run(self, session):
            """Resolve both committed inputs before resampling the acquisitions."""
            from .pglMRI import pglMRITransforms

            if self.runAlignment is None:
                raise ValueError("Supply runAlignment, for example pglProductSelector('runAlignment', kind='runAlignment').")

            alignment = self.runAlignment.resolve(session)
            alignmentRecord = alignment.record
            metadata = pglMRITransforms.validateRunAlignmentProduct(alignmentRecord)
            motion = pglProductSelector(productID=metadata["withinRunMotionProductID"], kind="rigidMotion").resolve(session)
            if motion.producerActionID != metadata["withinRunMotionProducerActionID"]:
                raise ValueError("The recorded motion execution does not match the selected alignment. Use the alignment with its original motion product.")

            pglActionsMRI._applyWithinRunMotion(
                self,
                session,
                motion.record,
                outputName=self.outputName,
                outputLabel=self.outputLabel,
                runAlignmentRecord=alignmentRecord,
            )
            return session

    ################################################################
    # Estimate and register explicit run-reference alignments
    ################################################################
    @staticmethod
    def _estimateRunAlignmentProduct(action, session, withinRunMotion, *, scanIndices=None, referenceRun="middle", outputName="runAlignment", afniDirectory=None, timeout=None):
        """Estimate one fixed alignment per run within matching-grid groups.

        Uses each run's reference volume recorded in the explicitly selected
        within-run motion product. Does not choose a new reference volume.

        Prints the complete resolved plan before scientific tool execution,
        then reports each estimated pair.

        Initial source support:
            Original acquisitions with the full original volume sequence.
            Derived source stages are explicitly refused, not substituted.

        Reference scan:
            Identity mapping; no registration fit is performed.

        Other scans:
            Estimate run-reference -> common-reference alignment.
            Stored sampling mappings go in the reverse coordinate direction:
            common-reference location -> run-reference sampling location.

        Publishes a runAlignment product only after all estimates succeed.
        Native files remain unchanged and are attached through derivedFiles.
        Failed execution may retain staging/log files for diagnosis.

        Returns the registered product record, which becomes committed when
        the owning action succeeds.

        This helper does not apply transformations or display figures.
        The action's post-success hook will display its committed product.
        """
        import math
        from copy import deepcopy
        from pathlib import Path

        import numpy as np

        from .pglExternalTools import pglAFNI, pglExternalTool
        from .pglMRI import pglMRITransforms

        if not isinstance(outputName, str) or not outputName.strip():
            raise ValueError("outputName must be a nonblank string.")
        if any(character in outputName for character in ("\x00", "\n", "\r")):
            raise ValueError("outputName must not contain NUL or newlines.")

        if timeout is not None:
            if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("timeout must be positive and finite.")

        # Refuse name collisions before performing expensive work.
        for entry in session.actionHistory:
            if any(
                product.get("name") == outputName
                and product.get("recordStatus") == "committed"
                for product in entry.actionProducts
            ):
                raise ValueError(f"Product {outputName!r} already exists. Choose another outputName.")

        plan = pglActionsMRI._prepareRunAlignmentInputs(
            session,
            withinRunMotion,
            scanIndices,
            referenceRun=referenceRun,
            allowGeometryMismatch=False,
        )

        # Retrieve the same exact recorded product used by preparation, never
        # a new name lookup that could select another product.
        motionProduct = session.getProduct(
            productID=plan["withinRunMotion"]["productID"],
        )
        if motionProduct is None:
            raise ValueError("The prepared within-run motion product is unavailable.")

        motionRecord = motionProduct.record
        if motionRecord["metadata"]["schemaVersion"] < 2:
            raise ValueError("Run alignment requires interpreted within-run motion.")

        motionByScan = pglMRITransforms.validateMotionProduct(motionRecord)
        requirements = {
            item["scanIndex"]: item
            for item in plan["sourceRequirements"]
        }
        scans = list(session.mri.scans)
        sources = {}

        # Resolve every source before launching a fit. The source must be the
        # exact image used for within-run estimation, not an already corrected
        # image or a guessed image with a similar filename.
        for scanIndex in plan["scanIndices"]:
            requirement = requirements[scanIndex]
            scanUUID = requirement["scanUUID"]
            motion = motionByScan[scanUUID]

            if motion["sourceStageID"] != f"acquisition:{scanUUID}":
                raise ValueError(
                    f"MRI scan {scanIndex} uses derived stage "
                    f"{motion['sourceStageID']!r}. This initial run-alignment "
                    "implementation supports acquisition sources only."
                )

            source = pglActionsMRI._resolveImageSource(
                session,
                {
                    "schemaVersion": 1,
                    "kind": "acquisition",
                    "scanUUID": scanUUID,
                },
                expectedMotionSource=motion,
            )

            # Match the actual source geometry to the motion interpretation.
            # Matching source identity is necessary but does not validate
            # arbitrary interpreted metadata stored alongside it.
            frame = motion["interpretation"]["voxelFrame"]
            snapshot = source["nifti"]
            fields = snapshot["fields"]
            if fields["xyzt_units"] & 7 != 2:
                raise ValueError("This AFNI run-alignment adapter requires millimeter spatial units.")

            actualQform = np.asarray(snapshot["transforms"]["qform"], dtype=float)
            if (
                list(fields["dim"][1:4]) != frame["spatialShape"]
                or frame["geometryID"] != motion["sourceStageID"]
                or not np.allclose(
                    actualQform, frame["voxelToPhysicalMM"],
                    rtol=0, atol=0.0001,
                )
            ):
                raise ValueError(f"MRI scan {scanIndex}: interpreted motion geometry differs from its source.")

            sources[scanIndex] = source

        def scanLabel(index):
            # Keep each report on one line even if source labels contain newlines.
            name = scans[index].name.replace("\n", " ").replace("\r", " ")
            return f"scan {index} {name!r}"

        def volumeLabel(index):
            requirement = requirements[index]
            original = requirement["referenceVolumeIndex"]
            row = requirement["referenceRow"]
            text = f"original volume {original}"
            if row != original:
                text += f" (source-file volume {row})"
            return text

        pglMessages.message(
            f"Estimating cross-run alignment from motion product {motionProduct.name!r}.\n"
            "Scan and volume indices below are zero-based.\n"
            "Each run uses its recorded within-run reference volume."
        )

        for group in plan["alignmentGroups"]:
            referenceIndex = group["referenceScanIndex"]
            pglMessages.print(f"\nCross-run alignment — group {group['groupIndex']}")
            pglMessages.print(f"  Selected MRI scans: {group['scanIndices']}")
            pglMessages.print(
                f"  Common reference: {scanLabel(referenceIndex)}, "
                f"{volumeLabel(referenceIndex)}"
            )

            for index in group["scanIndices"]:
                if index == referenceIndex:
                    pglMessages.print(
                        f"  {scanLabel(index)}: common reference; "
                        "using identity, no registration fit"
                    )
                else:
                    pglMessages.print(
                        f"  {scanLabel(index)}, {volumeLabel(index)} "
                        f"→ {scanLabel(referenceIndex)}, {volumeLabel(referenceIndex)}"
                    )

        pglMessages.print(
            "\nNo corrected images are generated during estimation.\n"
            "Saved sampling maps go from the common reference to each run's reference."
        )

        afni = pglAFNI(directory=afniDirectory)
        generated = []
        producingInvocations = []
        executionID = action.actionHistory[-1].actionID

        for group in plan["alignmentGroups"]:
            referenceIndex = group["referenceScanIndex"]
            referenceSource = sources[referenceIndex]
            referenceRequirement = requirements[referenceIndex]

            # This identifies the registration group's coordinate reference.
            # It is established explicitly for these matching acquisition grids,
            # not inferred globally from all scans using RAS coordinates.
            physicalSpaceID = (
                f"runAlignment:{executionID}:group{group['groupIndex']}"
            )

            for index in group["scanIndices"]:
                source = sources[index]
                requirement = requirements[index]
                output = None

                if index == referenceIndex:
                    referenceMotion = motionByScan[source["scanUUID"]]
                    oldFrame = referenceMotion["interpretation"]["voxelFrame"]

                    frame = pglMRITransforms.makeFrame(
                        geometryID=source["sourceStageID"],
                        physicalSpaceID=physicalSpaceID,
                        spatialShape=oldFrame["spatialShape"],
                        voxelToPhysicalMM=oldFrame["voxelToPhysicalMM"],
                        representation="voxelIndices",
                    )
                    voxelTransform = pglMRITransforms.makeTransform(
                        np.eye(4),
                        domainFrame=frame,
                        codomainFrame=frame,
                        purpose="sampling",
                        interpretationStatus="validated",
                        adapter="pgl.runAlignment.referenceIdentity.v1",
                    )
                    alignment = None
                    pglMessages.message(
                        f"Group {group['groupIndex']}: {scanLabel(index)} "
                        "is the reference; no fit needed."
                    )

                else:
                    pglMessages.message(
                        f"Group {group['groupIndex']}: aligning "
                        f"{scanLabel(index)}, {volumeLabel(index)} "
                        f"to {scanLabel(referenceIndex)}, {volumeLabel(referenceIndex)}."
                    )

                    output = afni.alignRunReference(
                        source["localPath"],
                        referenceSource["localPath"],
                        inputVolume=requirement["referenceRow"],
                        referenceVolume=referenceRequirement["referenceRow"],
                        inputStageID=source["sourceStageID"],
                        referenceStageID=referenceSource["sourceStageID"],
                        physicalSpaceID=physicalSpaceID,
                        # in the session's working folder in the cache (pglSession._workingFolder)
                        cacheDirectory=session._workingFolder("runAlignment"),
                        timeout=timeout,
                    )
                    if output is None:
                        raise RuntimeError(f"Run alignment failed for MRI scan {index}.")

                    details = output.provenance["invocation"]["result"]

                    for inputName, expectedSource in (
                        ("moving", source),
                        ("reference", referenceSource),
                    ):
                        actual = details["inputs"][inputName]
                        if (
                            actual["sourceStageID"] != expectedSource["sourceStageID"]
                            or any(
                                actual[key] != expectedSource["sourceIdentity"][key]
                                for key in ("sha256", "size_bytes")
                            )
                        ):
                            raise ValueError("Alignment tool inputs differ from the prepared source identities.")

                    alignment = details["alignment"]
                    voxelTransform = alignment["voxelTransform"]
                    producingInvocations.append(output.invocationID)

                generated.append({
                    "groupIndex": group["groupIndex"],
                    "scanIndex": index,
                    "scanUUID": source["scanUUID"],
                    "sourceStageID": source["sourceStageID"],
                    "sourceIdentity": deepcopy(source["sourceIdentity"]),
                    "volumeCount": source["volumeCount"],
                    "referenceVolumeIndex": requirement["referenceVolumeIndex"],
                    "referenceRow": requirement["referenceRow"],
                    "commonReferenceScanIndex": referenceIndex,
                    "commonReferenceScanUUID": referenceSource["scanUUID"],
                    "commonReferenceSourceStageID": referenceSource["sourceStageID"],
                    "commonReferenceVolumeIndex": referenceRequirement["referenceVolumeIndex"],
                    "isReference": index == referenceIndex,
                    "voxelTransform": voxelTransform,
                    "interpretation": alignment,
                    "_toolResult": output,
                })

            pglMessages.message(f"Finished estimates for geometry group {group['groupIndex']}.")

        # No display-time discovery of invalid transformations: check all
        # group summaries before any product is registered.
        for group in plan["alignmentGroups"]:
            entries = [
                item for item in generated
                if item["groupIndex"] == group["groupIndex"]
            ]
            pglMRITransforms.runAlignmentSummary(
                [item["voxelTransform"] for item in entries],
                scanIndices=[item["scanIndex"] for item in entries],
                referenceScanIndex=group["referenceScanIndex"],
                scanNames=[scans[item["scanIndex"]].name for item in entries],
            )

        # Verify all sources again, including reference-only single-run groups.
        for source in sources.values():
            if pglExternalTool._fileIdentity(source["localPath"]) != source["sourceIdentity"]:
                raise ValueError("An acquisition source changed during cross-run estimation.")

        files = {}
        scanRecords = []

        for item in generated:
            output = item["_toolResult"]
            record = {key: deepcopy(value) for key, value in item.items() if key != "_toolResult"}
            del record["voxelTransform"]["matrix"]
            record["matricesRole"] = None
            record["motionParametersRole"] = None

            if output is not None:
                interpretation = record["interpretation"]
                record["interpretation"] = {key: interpretation[key] for key in (
                    "kind", "adapter", "inputStageID", "referenceStageID", "inputVolume",
                    "referenceVolume", "nativeTransform",
                )}
                del record["interpretation"]["nativeTransform"]["matrix"]
                for toolRole, recordField in (
                    ("matrices", "matricesRole"),
                    ("motionParameters", "motionParametersRole"),
                ):
                    artifact = output.outputs[toolRole]
                    label = "transforms" if toolRole == "matrices" else "motionParameters"
                    role = f"scan{item['scanIndex']:02d}_{label}"

                    extension = Path(artifact["localPath"]).suffix
                    baseName = f"{outputName}_{role}"
                    attachmentName = f"{baseName}{extension}"
                    suffix = 2
                    while attachmentName in session.derivedFiles:
                        attachmentName = f"{baseName}_v{suffix}{extension}"
                        suffix += 1

                    session.addDerivedFile(
                        attachmentName,
                        Path(artifact["localPath"]),
                        mediaType="text/plain",
                    )
                    attachment = session.derivedFiles[attachmentName]
                    if any(
                        attachment[key] != artifact[key]
                        for key in ("sha256", "size_bytes")
                    ):
                        raise ValueError("Run-alignment output changed before registration.")

                    files[role] = attachmentName
                    record[recordField] = role

            # Identity mappings are explicit records, not fabricated AFNI files.
            scanRecords.append(record)

        product = action.registerProduct(
            outputName,
            "runAlignment",
            session=session,
            files=files,
            inputProductIDs=[motionProduct.productID],
            metadata={
                "schemaVersion": 2,
                "operation": "runReferenceAlignment",
                "backend": "AFNI",
                "withinRunMotionProductID": motionProduct.productID,
                "withinRunMotionProducerActionID": motionProduct.producerActionID,
                "plan": {
                    "requiresExplicitOutputGrid": plan["requiresExplicitOutputGrid"],
                    "withinRunMotion": {key: plan["withinRunMotion"][key] for key in ("productID", "producerActionID")},
                    "alignmentGroups": [
                        {key: group[key] for key in ("groupIndex", "scanIndices", "referenceScanIndex", "referenceScanUUID")}
                        for group in plan["alignmentGroups"]
                    ],
                },
                "scans": scanRecords,
                "application": "notPerformedByEstimation",
                "description": (
                    "One fixed alignment per run, estimated using the reference "
                    "volume recorded by that run's within-run motion estimate. "
                    "Each stored sampling mapping starts in the common group "
                    "reference and ends in the corresponding run reference. "
                    "No corrected image was generated by estimation."
                ),
            },
            invocationIDs=producingInvocations,
        )

        pglMessages.message(
            f"Registered run-alignment product {outputName!r}: "
            f"{len(scanRecords)} scans in {len(plan['alignmentGroups'])} groups.\n"
            "Estimation is complete; image application has not been performed by this helper."
        )
        return product
    
    ################################################################
    # Estimate fixed run-to-reference alignment using AFNI
    ################################################################
    class mriEstimateRunAlignmentAFNI(pglDeferredAction):
        """Align each run's recorded motion reference to a group reference.

        Explicitly consumes a within-run motion product.
        Uses each scan's recorded reference volume—not an assumed volume zero.

        When scanIndices is omitted, saved scan/run matches are selected.
        Without correspondence, configuration prompts among scans covered by
        the supplied within-run motion product.

        Matching acquisition grids form independent groups.
        referenceRun selects the common scan independently within each group:
            first, middle, last, explicit session.mri.scans index,
            or a list with one selection per group.

        Estimation registers an alignment product for mriApplyAlignment.
        Existing recipes can retain combined execution with deferApply=False.

        Initial support is original acquisition sources and matching-grid groups.
        Cross-geometry alignment/application is not implemented by this action.

        Automatically displays alignment summaries after successful execution
        unless showAlignment=False.
        """
        EXTERNAL_TOOLS = ("afni",)

        withinRunMotion = Instance(
            pglProductSelector,
            default_value=None,
            allow_none=True,
            help="Required explicit within-run motion product selector.",
        )
        scanIndices = List(
            Int(),
            default_value=None,
            allow_none=True,
            textList=True,
            patternHint="blank: every scan linked to a run",
            help="Zero-based session.mri.scans indices, e.g. 4, 5, 6; None (blank) uses every scan linked to a run (saved scan/run matches) when it runs, or, configured with a session without matches, opens a selection",
        )
        referenceRun = Union(
            [
                Int(),
                Unicode(),
                List(Union([Int(), Unicode()])),
            ],
            default_value="middle",
            help="first/middle/last, explicit MRI scan index, or one choice per geometry group.",
        )
        outputName = Unicode("runAlignment", help="Name of the estimated run-alignment product.")
        outputLabel = Unicode("Run-to-run alignment", help="Readable title of the product, shown in the database viewer's history. outputName stays the name session.getProduct() selects it by.")
        deferApply = Bool(True, help="Estimate alignment for a separate mriApplyAlignment step. False retains combined execution for existing recipes.")
        correctedOutputName = Unicode("motionAndRunAligned", help="Name of the corrected-image product when deferApply=False.")
        correctedOutputLabel = Unicode("Motion- and run-aligned images", help="Readable title of the corrected-image product, shown in the database viewer's history.")
        showAlignment = Bool(True, help="Display between-run alignment summaries after success.")
        afniDirectory = Unicode(default_value=None, allow_none=True, help="AFNI executable directory.")
        timeout = Float(default_value=None, allow_none=True, help="Timeout in seconds for each alignment fit.")

        def configure(self, session=None, **kwargs) -> bool:
            """Configure scan selection from saved matches or a product-aware picker."""
            from .pglPipeline import pglActionStatus
            from .pglSession import pglSession

            self.status = pglActionStatus.INITIALIZED
            self.configureTraits(**kwargs)

            if session is not None and (not isinstance(session, pglSession) or session.mri is None):
                raise ValueError("Run-alignment scan selection requires a session with MRI scans.")

            if self.scanIndices is not None:
                if not self.scanIndices or any(type(index) is not int or index < 0 for index in self.scanIndices):
                    raise ValueError("scanIndices must contain nonnegative MRI scan indices.")
                if len(set(self.scanIndices)) != len(self.scanIndices):
                    raise ValueError("scanIndices must not contain duplicates.")
                if session is not None:
                    pglActionsMRI._selectAcquisitionScans(session.mri, self.scanIndices)

                super().configure(session=session)
                return self.isConfigured()

            if session is None:
                super().configure()
                return True

            matchedIndices = (
                None
                if session.scanRunCorrespondence is None else
                [scanIndex for scanIndex, _ in session.getScanRunMatches()]
            )
            if matchedIndices is not None:
                if not matchedIndices:
                    pglMessages.warning("No MRI scans are matched to behavioral runs.", level=1)
                    return False
                # the scans linked to runs: checked here, found again when it runs (scanIndices stays None, so a pipeline made
                # from this history runs on the scans linked in the session it runs on)
                pglActionsMRI._selectAcquisitionScans(session.mri, matchedIndices)
                super().configure(session=session)
                return self.isConfigured()

            indices = self._selectScansFromMotionProduct(session)
            if indices is None: return False

            pglActionsMRI._selectAcquisitionScans(session.mri, indices)
            self.scanIndices = indices
            super().configure(session=session)
            return self.isConfigured()

        def _selectScansFromMotionProduct(self, session):
            """Prompt from scans covered by this action's explicit motion product."""
            if self.withinRunMotion is None:
                pglMessages.warning(
                    "Supply withinRunMotion to choose scans, or configure explicit scanIndices.",
                    level=1,
                )
                return None

            motionProduct = self.withinRunMotion.resolve(session)
            if motionProduct is None: return None
            if motionProduct.kind != "rigidMotion":
                pglMessages.warning("withinRunMotion must select a rigidMotion product.")
                return None

            motionByScan = pglActionsMRI._validateMotionProduct(motionProduct.record)
            scanLabels = []
            eligibleIndices = []
            for scanIndex, scan in enumerate(session.mri.scans):
                if scan.uuid not in motionByScan: continue
                scanName = scan.name.replace("\n", " ").replace("\r", " ")
                scanLabels.append(f"{scanIndex}: {scanName}")
                eligibleIndices.append(scanIndex)

            if not scanLabels:
                pglMessages.warning("The within-run motion product covers no scans in this session.", level=1)
                return None

            from .pglDialog import pglDialogs

            selectedPositions = pglDialogs.selectItems(
                scanLabels,
                title="Select MRI scans for across-run alignment",
            )
            if selectedPositions is None:
                pglMessages.message("Run-alignment scan selection cancelled; no processing was started.")
                return None

            return [eligibleIndices[position] for position in selectedPositions]

        def _estimate(self, session):
            """Estimate from explicit recorded references and retain exact inputs."""
            from .pglSession import pglSession

            self._runAlignmentRecord = None
            self._inputMotionRecord = None

            if not isinstance(session, pglSession) or session.mri is None:
                raise ValueError("Run alignment requires a session with MRI scans.")
            if self.withinRunMotion is None:
                raise ValueError(
                    "Supply withinRunMotion explicitly, for example "
                    "pglProductSelector('motion', kind='rigidMotion')."
                )
            # the scans chosen, else every scan linked to a run, as the session is now
            scanIndices = self.scanIndices
            if scanIndices is None:
                scanIndices = pglActionsMRI._linkedScanIndices(session, "Run alignment")
                pglMessages.message(f"Aligning the scans linked to runs: {', '.join(map(str, scanIndices))}.")

            # Check the corrected output only for legacy combined execution.
            if not self.deferApply:
                name = self.correctedOutputName
                if self.outputName == name:
                    raise ValueError("Alignment and corrected-image products need different names.")
                if (
                    not name.strip()
                    or any(character in name for character in ("\x00", "\n", "\r"))
                ):
                    raise ValueError("Product names must be nonblank and contain no NUL or newlines.")

                for entry in session.actionHistory:
                    if any(
                        record.get("name") == name
                        and record.get("recordStatus") == "committed"
                        for record in entry.actionProducts
                    ):
                        raise ValueError(f"Product {name!r} already exists.")

            motion = self.withinRunMotion.resolve(session)
            if motion is None or motion.kind != "rigidMotion":
                raise ValueError("withinRunMotion must resolve to a rigidMotion product.")

            self._inputMotionRecord = motion.record
            self._runAlignmentRecord = pglActionsMRI._estimateRunAlignmentProduct(
                self,
                session,
                self.withinRunMotion,
                scanIndices=scanIndices,
                referenceRun=self.referenceRun,
                outputName=self.outputName,
                afniDirectory=self.afniDirectory,
                timeout=self.timeout,
            )

            from .pglMRI import pglMRITransforms

            # Validate the complete recorded product inside scientific
            # execution, not for the first time in the plotting hook.
            pglMRITransforms.validateRunAlignmentProduct(self._runAlignmentRecord)

            if (
                self._runAlignmentRecord["metadata"]["withinRunMotionProductID"]
                != self._inputMotionRecord["productID"]
            ):
                raise ValueError("The resolved motion dependency changed during estimation.")

            return session

        # ==============================================================
        def _apply(self, session):
            """Preserve combined execution for recipes with deferApply=False."""
            if self._runAlignmentRecord is None or self._inputMotionRecord is None:
                raise RuntimeError("Run-alignment inputs were not prepared by this execution.")

            pglActionsMRI._applyWithinRunMotion(
                self,
                session,
                self._inputMotionRecord,
                outputName=self.correctedOutputName,
                outputLabel=self.correctedOutputLabel,
                runAlignmentRecord=self._runAlignmentRecord,
            )
            return session

        def _afterSuccess(self, session):
            """Display the committed alignment product, optionally after application."""
            if not self.showAlignment or self._runAlignmentRecord is None:
                return

            import matplotlib.pyplot as plt

            product = session.getProduct(
                productID=self._runAlignmentRecord["productID"],
            )
            if product is None: return

            figures = product.display()
            if figures: plt.show(block=False)

    _actionHeader_anatomy = "Anatomy, surfaces and alignment"

    ################################################################
    # Choose the scan used for alignments
    ################################################################
    class mriSetAlignmentScan(pglAction):
        """Set the session's alignment scan: the anatomy other scans are aligned and masked through.

        The alignment scan is stored in the session (session.mri.alignmentScan;
        read it with session.mri.getAlignmentScan()) and saved with it. Actions
        that need a reference anatomy use it unless told otherwise:
        pglActionsMRI.mriBrainMaskAFNI computes its mask there, and alignment
        to a FreeSurfer anatomy registers it and carries the result to the
        scans acquired with it.

        With scan=None (default), the scan is chosen when the action runs,
        from the scans' headers: only single-volume images that cover the
        functional scans are considered, not localizers, B1 maps, phase images
        or the MP2RAGE UNI image and T1 map (noisy background). T1-weighted
        images come first (by name, or a 3D inversion recovery with short TE),
        then the highest resolution among those covering the scans about as
        well as the best, then the most coverage. The choice and the reasons
        are printed and kept in the session history. If no scan qualifies,
        the action stops; set scan. For an MP2RAGE, the INV2 image is chosen.

        scanIndices are the scans the alignment scan must cover; None uses the
        scans matched to runs, or every time series when none are matched.

        Configuring with a session prints the choice as a preview; it is made
        again when the action runs, from the session as it is then.

        Usage:
            session.configure(pglActionsMRI.mriSetAlignmentScan)
            session = session.run()
            session.mri.getAlignmentScan()
        """

        scan = Int(default_value=None, min=0, allow_none=True, help="Zero-based scan to use for alignments. None chooses one when it runs (a T1-weighted, high-resolution, single-volume anatomy covering the functional scans).")
        scanIndices = Union([Int(min=0), List(Int(min=0))], default_value=None, allow_none=True, help="Scan or list of scans the alignment scan must cover. None uses the scans matched to runs, or every time series when none are matched.")

        # a candidate must cover at least this fraction of every scan it must cover (voxel centers inside its field of view):
        # an anatomy often has a narrower field of view than an EPI (air beside the head), a slab far less
        minimumCoverage = 0.6

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.version = "1.0"

        ################################################################
        # Configure: a preview of the choice
        ################################################################
        def configure(self, *, session=None, **kwargs) -> None:
            from .pglPipeline import pglActionStatus

            self.status = pglActionStatus.INITIALIZED
            self.configureTraits(**kwargs)
            if session is None:
                super().configure()
                return
            # a preview only: the scan is chosen again when the action runs
            try:
                choice = self._choose(session)
            except (TypeError, ValueError) as error:
                pglMessages.warning(f"mriSetAlignmentScan: {error}")
                return
            self._printChoice(choice)
            super().configure(session=session)

        ################################################################
        # Resolve the scans to cover and choose the alignment scan
        ################################################################
        def _choose(self, session):
            from .pglSession import pglSession

            if not isinstance(session, pglSession) or session.mri is None or not session.mri.scans:
                raise ValueError("An alignment scan needs a session with MRI scans.")
            scans = list(session.mri.scans)
            if self.scanIndices is None:
                matches = session.getScanRunMatches() if session.scanRunCorrespondence is not None else []
                targets = [scanIndex for scanIndex, _ in matches]
                if not targets:
                    targets = [index for index, scan in enumerate(scans) if ((self._safeSummary(scan) or {}).get("scanDims") or [0, 0, 0, 1])[3] > 1]
            else:
                targets = [self.scanIndices] if isinstance(self.scanIndices, int) else list(self.scanIndices)
            for index in targets:
                if not 0 <= index < len(scans): raise ValueError(f"scanIndices contains {index}; valid scans are 0 through {len(scans) - 1}.")

            if self.scan is None:
                selection = self._chooseAlignmentScan(session, targets)
                index = selection["scanIndex"]
            else:
                if not 0 <= self.scan < len(scans): raise ValueError(f"scan {self.scan} is out of range; valid scans are 0 through {len(scans) - 1}.")
                index, selection = self.scan, {"automatic": False}
            name = (scans[index].name or f"Scan {index}").replace("\n", " ").replace("\r", " ").split(": ")[0]
            return {"scanIndex": index, "scanUUID": scans[index].uuid, "name": name, "targets": targets, "selection": selection}

        # ==============================================================
        @staticmethod
        def _safeSummary(scan):
            """The scan's header summary, or None when its header cannot be read."""
            try:
                return scan.getScanSummary(readHeaders=True)
            except Exception:
                return None

        # ==============================================================
        @staticmethod
        def _scanSummary(scan, scanIndex):
            """The scan's header summary (pglMRIScan.getScanSummary), reading the header from its file when the session holds none."""
            summary = scan.getScanSummary(readHeaders=True)
            if summary["scanDims"] is None: raise ValueError(f"The size of scan {scanIndex} is unknown: its NIfTI header could not be read.")
            return summary

        ################################################################
        # Choose the alignment scan, from the scans' headers
        ################################################################
        @classmethod
        def _chooseAlignmentScan(cls, session, targets):
            """Choose the alignment scan for the scans in targets, from headers only.

            Considered: single-volume images, not localizers, B1 maps, phase images or the MP2RAGE UNI image and T1 map (their
            noisy background defeats masks and registration), with a coded qform, covering at least minimumCoverage of every target scan.
            Ranked by contrast (T1-weighted first, then other anatomies, then unknown), then, among the scans covering the targets
            within 0.1 of the best coverage, the smallest voxels, then the most coverage. Returns the selection record kept in the
            product: the scan, why, and the leading candidates. Raises ValueError, with why each scan was not used, when none qualifies.
            """
            import math

            scans = list(session.mri.scans)
            targetGrids = []
            for index in targets:
                try: grid = cls._gridMM(scans[index], cls._scanSummary(scans[index], index))
                except (TypeError, ValueError, OSError): grid = None
                if grid is not None: targetGrids.append(grid)

            candidates, rejected = [], []
            for index, scan in enumerate(scans):
                name = (scan.name or f"Scan {index}").replace("\n", " ").replace("\r", " ").split(": ")[0]
                try:
                    summary = cls._scanSummary(scan, index)
                except Exception as error:
                    rejected.append((index, name, f"its header could not be read ({error})"))
                    continue
                dims = summary["scanDims"]
                if dims[3] > 1 or any(size > 1 for size in summary["extraDims"]):
                    rejected.append((index, name, f"{dims[3]} volumes"))
                    continue
                rank, contrast = cls._scanContrast(scan)
                if rank is None:
                    rejected.append((index, name, contrast))
                    continue
                grid, voxel = cls._gridMM(scan, summary), summary["voxelDims"]
                if grid is None or voxel is None:
                    rejected.append((index, name, "no coded qform or voxel size in millimeters"))
                    continue
                coverage = cls._coverage(grid, targetGrids)
                if coverage is not None and coverage < cls.minimumCoverage:
                    rejected.append((index, name, f"covers only {coverage:.0%} of the scans it must cover"))
                    continue
                candidates.append({"scanIndex": index, "name": name, "contrast": contrast, "rank": rank, "shape": [int(value) for value in dims[:3]], "voxelMM": [round(float(value), 3) for value in voxel], "voxelVolume": math.prod(voxel), "coverage": coverage})

            if not candidates:
                reasons = "; ".join(f"{index} ({name}): {reason}" for index, name, reason in rejected) or "the session has no scans"
                raise ValueError(f"No scan is suitable as the alignment scan. A single-volume anatomy (preferably T1-weighted) covering the scans is needed. Scans: {reasons}. Set scan to the scan to use.")
            best = max((candidate["coverage"] or 0.0) for candidate in candidates)
            candidates.sort(key=lambda candidate: (candidate["rank"], (candidate["coverage"] or 0.0) < best - 0.1, round(candidate["voxelVolume"], 2), -(candidate["coverage"] or 0.0), candidate["scanIndex"]))
            chosen = candidates[0]
            voxel = "×".join(f"{value:g}" for value in chosen["voxelMM"])
            covered = f", covering {chosen['coverage']:.0%} of the scans" if chosen["coverage"] is not None else ""
            others = [{key: candidate[key] for key in ("scanIndex", "name", "contrast", "voxelMM", "coverage")} for candidate in candidates[:5]]
            return {"automatic": True, "scanIndex": chosen["scanIndex"], "reason": f"{chosen['contrast']}, {voxel} mm voxels{covered}", "candidates": others, "notUsed": [{"scanIndex": index, "name": name, "reason": reason} for index, name, reason in rejected]}

        # ==============================================================
        @staticmethod
        def _scanContrast(scan):
            """(rank, description) of a scan's contrast as an alignment scan: 0 T1-weighted (by name, or a 3D inversion recovery
            with short TE and TI), 1 another anatomy, 2 unknown; rank None (description says why) for images not to use."""
            import math
            import re

            sidecar = scan.sidecar or {}
            text = " ".join(str(value) for value in (scan.name, sidecar.get("SeriesDescription"), sidecar.get("ProtocolName")) if value).lower()
            imageType = sidecar.get("ImageType") or []
            if isinstance(imageType, str): imageType = imageType.replace("\\", " ").split()
            imageType = [str(value).upper() for value in imageType]
            if re.search(r"scout|locali[sz]er|aahead|b1_?map", text): return None, "a localizer or B1 map"
            if "P" in imageType or "PHASE" in imageType or re.search(r"phase|(?<![a-z0-9])pha?(?![a-z0-9])", text): return None, "a phase image"
            kind = pglActionsMRI.exportBIDS._anatomyKindFromText(text)
            if kind is not None:
                suffix, entities = kind
                if suffix == "UNIT1": return None, "an MP2RAGE UNI image (noisy background; its INV2 image is better)"
                if suffix == "T1map": return None, "an MP2RAGE T1 map (noisy background; its INV2 image is better)"
                if suffix == "T1w": return 0, "T1-weighted (by name)"
                if suffix == "MP2RAGE": return (0, "T1-weighted (MP2RAGE INV2)") if entities == (("inv", "2"),) else (1, "MP2RAGE INV1")
                return 1, {"T2w": "T2-weighted", "FLAIR": "FLAIR"}.get(suffix, suffix)
            # the sequence, when the name does not say: an MPRAGE-like 3D inversion recovery with short TE
            def number(value): return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            inversion, echo = sidecar.get("InversionTime"), sidecar.get("EchoTime")
            if number(inversion) and 0 < inversion < 1.5 and number(echo) and 0 < echo < 0.01 and str(sidecar.get("MRAcquisitionType", "")).upper() == "3D":
                return 0, "T1-weighted (3D inversion recovery, short TE)"
            return 2, "contrast unknown"

        # ==============================================================
        @staticmethod
        def _gridMM(scan, summary):
            """(shape, qform in millimeters) of a scan: its shape from its summary and its qform from pglMRIScan.getTransforms; None
            without a coded qform in known units."""
            qform = scan.getTransforms()["qform"]
            if qform is None or summary.get("scanDims") is None: return None
            return tuple(int(value) for value in summary["scanDims"][:3]), qform

        # ==============================================================
        @staticmethod
        def _coverage(grid, targetGrids):
            """The smallest fraction, over the target grids, of voxel centers (a sample of up to about 32 per axis) that fall in grid's
            field of view, by qform; None without targets."""
            import numpy as np

            shape, qform = grid
            fractions = []
            for targetShape, targetQform in targetGrids:
                axes = [np.arange(0, size, max(1, size // 32)) for size in targetShape]
                indices = np.stack(np.meshgrid(*axes, indexing="ij")).reshape(3, -1)
                toGrid = np.linalg.inv(qform) @ targetQform
                points = toGrid[:3, :3] @ indices + toGrid[:3, 3:4]
                inside = np.all((points >= -0.5) & (points < np.asarray(shape)[:, None] - 0.5), axis=0)
                fractions.append(float(inside.mean()))
            return min(fractions) if fractions else None

        # ==============================================================
        def _printChoice(self, choice):
            pglMessages.printHeader("alignment scan")
            pglMessages.print(f"Alignment scan {choice['scanIndex']}: {choice['name']}")
            selection = choice["selection"]
            if selection.get("automatic"):
                pglMessages.print(f"  Chosen automatically (scan=None): {selection['reason']}.")
                for candidate in selection["candidates"][1:]:
                    covered = f", covers {candidate['coverage']:.0%}" if candidate["coverage"] is not None else ""
                    pglMessages.print(f"  Also considered {candidate['scanIndex']}: {candidate['name']} ({candidate['contrast']}, {'×'.join(f'{value:g}' for value in candidate['voxelMM'])} mm{covered})")
                reasons = {}
                for record in selection["notUsed"]: reasons.setdefault(record["reason"] if "volumes" not in record["reason"] else "time series", []).append(record["scanIndex"])
                for reason, indices in reasons.items(): pglMessages.print(f"  Not used ({reason}): {', '.join(str(index) for index in indices)}")
            else:
                pglMessages.print("  Set explicitly (scan parameter).")
            if choice["targets"]: pglMessages.print(f"  Covers scans: {', '.join(str(index) for index in choice['targets'])}")

        ################################################################
        # Store the choice in the session
        ################################################################
        def _run(self, session):
            self._executionApplication = {"schemaVersion": 1, "operation": "setAlignmentScan", "applicationStatus": "notStarted"}
            try:
                choice = self._choose(session)
            except (TypeError, ValueError) as error:
                self.setError(f"The alignment scan was not set: {error}")
                return None
            self._printChoice(choice)
            previous = session.mri.getAlignmentScan()
            session.mri.alignmentScan = choice["scanUUID"]
            self._executionApplication.update(applicationStatus="applied", scanIndex=choice["scanIndex"], scanUUID=choice["scanUUID"], name=choice["name"], previousScanIndex=previous, targets=choice["targets"], selection=choice["selection"])
            return session

        # ==============================================================
        def _afterSuccess(self, session):
            record = self._executionApplication
            pglMessages.message(f"The alignment scan is now scan {record['scanIndex']} ({record['name']}). Save it with session.saveSession().")

    ################################################################
    # Compute a brain mask with AFNI and carry it to each scan
    ################################################################
    class mriBrainMaskAFNI(pglAction):
        """Compute a brain mask in one scan and carry it to other scans.

        The mask is computed with AFNI in one scan:
            With maskScan=None (default), the session's alignment scan
            (session.mri.getAlignmentScan(), set by
            pglActionsMRI.mriSetAlignmentScan, which normally chooses a
            T1-weighted anatomy covering the functional scans). The action
            stops if none is set; run mriSetAlignmentScan first or set
            maskScan. The scan used is kept in the product (maskSource).
            A scan given as maskScan is used as is: an EPI uses its current
            data (the latest committed replacement, such as motion-corrected
            data, otherwise raw), averaged over time; an anatomy uses its
            acquisition image. For an MP2RAGE, choose the INV2 image.

        method="automask" (default) uses 3dAutomask, which keeps the scalp
        on a T1 image and so gives a generous mask. method="skullstrip" uses
        3dSkullStrip, which keeps brain only but is slower.

        Each scan in scanIndices gets its own mask on its own voxel grid.
        For every voxel of that scan, its qform gives the position in magnet
        space, and the inverse qform of the mask scan gives the nearest mask
        voxel. Positions outside the mask scan count as outside the mask.
        Qforms record where the scanner placed each image, so head motion
        between the mask scan and a scan is not accounted for.

        The product holds a uint8 NIfTI mask for each scan, the mask on the
        mask scan's grid, and a figure for each: every slice, with voxels
        inside the mask tinted green and outside red. product.display()
        shows the figures with a menu to choose the scan.

        Configuring with a session prints the plan as a preview; the mask
        scan and the scans are resolved again when it runs. Running again with
        the same outputName replaces the earlier mask; history keeps the
        earlier version.

        Usage:
            session.configure(pglActionsMRI.mriSetAlignmentScan)
            session.configure(pglActionsMRI.mriBrainMaskAFNI)
            session = session.run()
            session.getProduct("brainMask").display()
        """
        EXTERNAL_TOOLS = ("afni",)

        maskScan = Int(default_value=None, min=0, allow_none=True, help="Zero-based scan to compute the mask in: an EPI (current data averaged over time) or an anatomy. None uses the session's alignment scan (set by mriSetAlignmentScan).")
        scanIndices = Union([Int(min=0), List(Int(min=0))], default_value=None, allow_none=True, help="Scan or list of scans to make masks for. None uses all scans matched to runs.")
        method = Enum(["automask", "skullstrip"], default_value="automask", help="AFNI method: automask (3dAutomask) or skullstrip (3dSkullStrip).")
        dilate = Int(1, min=0, help="Number of voxels to grow the AFNI mask by.")
        outputName = Unicode("brainMask", help="Name of the brain-mask product.")
        outputLabel = Unicode("Brain mask", help="Readable title of the product, shown in the database viewer's history. outputName stays the name session.getProduct() selects it by.")
        showMask = Bool(True, help="Display the mask figures after success.")
        afniDirectory = Unicode(default_value=None, allow_none=True, help="AFNI executable directory.")
        timeout = Float(default_value=None, allow_none=True, help="Timeout in seconds for each AFNI command.")

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.version = "1.2"
            self._productID = None

        ################################################################
        # Configure: a preview of the plan
        ################################################################
        def configure(self, *, session=None, **kwargs) -> None:
            from .pglPipeline import pglActionStatus

            self.status = pglActionStatus.INITIALIZED
            self.configureTraits(**kwargs)
            if session is None:
                super().configure()
                return

            # a preview only: the mask scan and the scans are resolved again when it runs (an earlier queued action may set the alignment scan)
            try:
                self._printPlan(self._plan(session))
            except _pglNoAlignmentScan:
                _noteNoAlignmentScanYet("mriBrainMaskAFNI")
            except (TypeError, ValueError) as error:
                pglMessages.warning(f"mriBrainMaskAFNI: {error}")
                return
            super().configure(session=session)

        ################################################################
        # Resolve the mask scan and the scans that receive masks
        ################################################################
        def _plan(self, session):
            from .pglSession import pglSession

            if not isinstance(session, pglSession) or session.mri is None or not session.mri.scans:
                raise ValueError("A brain mask needs a session with MRI scans.")
            scans = list(session.mri.scans)
            if self.maskScan is not None and not 0 <= self.maskScan < len(scans):
                raise ValueError(f"maskScan {self.maskScan} is out of range; valid scans are 0 through {len(scans) - 1}.")

            if self.scanIndices is None:
                matches = session.getScanRunMatches() if session.scanRunCorrespondence is not None else []
                if not matches:
                    raise ValueError("No scans are matched to runs. Supply scanIndices, or match them first with pglActionsMRI.matchScansToRuns.")
                indices = [scanIndex for scanIndex, _ in matches]
            elif isinstance(self.scanIndices, int):
                indices = [self.scanIndices]
            else:
                indices = list(self.scanIndices)
            pglActionsMRI._selectAcquisitionScans(session.mri, indices)

            def describe(index):
                dims = self._scanSummary(scans[index], index)["scanDims"]
                return {"scanIndex": index, "scanUUID": scans[index].uuid, "name": scans[index].name.replace("\n", " ").replace("\r", " "), "shape": [int(value) for value in dims[:3]], "nVolumes": int(dims[3])}

            if self.maskScan is None:
                alignmentScan = session.mri.getAlignmentScan()
                if alignmentScan is None:
                    raise _pglNoAlignmentScan("The session has no alignment scan to compute the mask in. Run pglActionsMRI.mriSetAlignmentScan first, or set maskScan.")
                selection = {"automatic": False, "source": "alignmentScan"}
                mask = describe(alignmentScan)
            else:
                selection = {"automatic": False}
                mask = describe(self.maskScan)
            mask["selection"] = selection
            return {"mask": mask, "scans": [describe(index) for index in indices]}

        # ==============================================================
        @staticmethod
        def _scanSummary(scan, scanIndex):
            """The scan's header summary (pglMRIScan.getScanSummary), reading the header from its file when the session holds none."""
            summary = scan.getScanSummary(readHeaders=True)
            if summary["scanDims"] is None: raise ValueError(f"The size of scan {scanIndex} is unknown: its NIfTI header could not be read.")
            return summary

        # ==============================================================
        def _printPlan(self, plan):
            mask = plan["mask"]
            size = lambda record: "×".join(str(value) for value in record["shape"]) + (f", {record['nVolumes']} volumes" if record["nVolumes"] > 1 else "")
            tool = "3dAutomask" if self.method == "automask" else "3dSkullStrip"
            image = "current data averaged over time" if mask["nVolumes"] > 1 else "acquisition image"
            pglMessages.printHeader("brain mask plan")
            # Scan names may end with the source filename after ": ".
            pglMessages.print(f"Compute the mask in scan {mask['scanIndex']}: {mask['name'].split(': ')[0]} ({size(mask)})")
            selection = mask.get("selection") or {}
            if selection.get("source") == "alignmentScan": pglMessages.print("  The session's alignment scan (maskScan=None; set by mriSetAlignmentScan).")
            pglMessages.print(f"  Uses its {image}, {tool}, dilated by {self.dilate} voxel(s).")
            pglMessages.print(f"Carry the mask to {len(plan['scans'])} scan(s) by qform, nearest voxel:")
            for record in plan["scans"]:
                pglMessages.print(f"  {record['scanIndex']:>3}: {record['name'].split(': ')[0]} ({size(record)})")

        ################################################################
        # Read one scan as a 3D image with its qform in millimeters
        ################################################################
        @classmethod
        def _loadScanImage(cls, session, scanIndex):
            """One scan as a 3D image: a time series' current data averaged over time, or an anatomy's acquisition image; with its
            qform in millimeters and its transforms, from pglMRIScan.getTransforms (also used by pglActionsMRI.mriAlignToCanonical)."""
            import nibabel as nib
            import numpy as np

            scan = session.mri.scans[scanIndex]
            dims = cls._scanSummary(scan, scanIndex)["scanDims"]
            if dims[3] > 1:
                # Time series: the current committed stage, averaged over time.
                matrix = session.mri.getDataMatrix(scanIndex)
                if matrix is None: raise ValueError(f"Scan {scanIndex} data could not be read.")
                data = matrix.requireData()
                metadata = data.attrs["pglMRI"]
                shape = tuple(int(value) for value in metadata["spatialShape"])
                pglMessages.message(f"Averaging scan {scanIndex} over {data.shape[1]} volumes")
                volume = np.asarray(data.mean(dim="volume").values, dtype=np.float32).reshape(shape)
                stageID = metadata["sourceStageID"]
                nVolumes = int(data.shape[1])
            else:
                source = pglActionsMRI._resolveImageSource(session, {"schemaVersion": 1, "kind": "acquisition", "scanUUID": scan.uuid})
                volume = np.asarray(nib.load(str(source["localPath"])).dataobj, dtype=np.float32)
                if volume.ndim == 4: volume = volume[..., 0]
                shape = tuple(int(value) for value in volume.shape)
                stageID = source["sourceStageID"]
                nVolumes = 1

            # where the scan is: its current header (pglMRIScan.getTransforms), the same for its every stage (stages keep the acquisition grid)
            transforms = scan.getTransforms()
            if transforms["qform"] is None:
                raise ValueError(f"Scan {scanIndex} has no coded qform in known spatial units, so its position in magnet space is unknown.")
            volume[~np.isfinite(volume)] = 0
            return {"scanIndex": scanIndex, "scanUUID": scan.uuid, "sourceStageID": stageID, "shape": shape, "nVolumes": nVolumes, "qformMM": transforms["qform"], "transforms": transforms, "volume": volume}

        ################################################################
        # Carry a mask to another grid through the two qforms
        ################################################################
        @staticmethod
        def _resampleMask(mask, maskQform, shape, qform):
            """For every voxel of the target grid, take the nearest mask voxel.

            The target qform maps voxel indices to magnet space and the inverse
            mask qform maps back to mask indices, which are rounded. Voxels
            that land outside the mask image are outside the mask.
            """
            import numpy as np

            toMask = np.linalg.inv(maskQform) @ qform
            indices = np.indices(shape).reshape(3, -1)
            nearest = np.rint(toMask[:3, :3] @ indices + toMask[:3, 3:4]).astype(np.int64)
            inside = np.all((nearest >= 0) & (nearest < np.asarray(mask.shape)[:, None]), axis=0)
            result = np.zeros(indices.shape[1], dtype=bool)
            result[inside] = mask[nearest[0, inside], nearest[1, inside], nearest[2, inside]]
            return result.reshape(shape)

        # ==============================================================
        @staticmethod
        def _writeNifti(values, affine, path, *, scan=None):
            """Write a 3D image. On a scan's grid (scan given), with the scan's qform and sform (pglMRIScan.writeTransforms);
            otherwise (an input for an external tool, such as AFNI) with the given millimeter affine as both transforms."""
            import nibabel as nib

            image = nib.Nifti1Image(values, affine)
            if scan is not None:
                scan.writeTransforms(image)
            else:
                image.set_qform(affine, code=1)
                image.set_sform(affine, code=1)
                image.header.set_xyzt_units("mm")
            nib.save(image, str(path))

        ################################################################
        # Draw every slice with the mask tinted green and the rest red
        ################################################################
        @staticmethod
        def _maskFigure(volume, mask, title, path, *, maxSlices=None):
            import math

            import numpy as np
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure

            nx, ny, nz = volume.shape
            slices = list(range(nz))
            if maxSlices is not None and nz > maxSlices: slices = slices[::math.ceil(nz / maxSlices)]
            columns = math.ceil(math.sqrt(len(slices)))
            rows = math.ceil(len(slices) / columns)

            finite = volume[np.isfinite(volume) & (volume != 0)]
            low, high = np.percentile(finite, [1, 99.5]) if finite.size else (0.0, 1.0)
            gray = np.clip((volume - low) / max(high - low, 1e-12), 0, 1)

            canvas = np.zeros((rows * ny, columns * nx, 3), dtype=np.float32)
            alpha = 0.3
            green, red = np.array([0.0, 0.85, 0.0]), np.array([0.9, 0.0, 0.0])
            for position, k in enumerate(slices):
                # x runs across and y up within each tile.
                tileGray = np.flipud(gray[:, :, k].T)[..., None]
                tileMask = np.flipud(mask[:, :, k].T)[..., None]
                tile = (1 - alpha) * tileGray + alpha * np.where(tileMask, green, red)
                row, column = divmod(position, columns)
                canvas[row * ny:(row + 1) * ny, column * nx:(column + 1) * nx] = tile

            width, titleHeight = 12.0, 0.7
            figure = Figure(figsize=(width, width * canvas.shape[0] / canvas.shape[1] + titleHeight))
            FigureCanvasAgg(figure)
            axis = figure.add_axes([0, 0, 1, 1 - titleHeight / figure.get_figheight()])
            axis.imshow(canvas, interpolation="nearest")
            axis.set_axis_off()
            figure.suptitle(title, fontsize=12, y=1 - 0.08 / figure.get_figheight(), va="top")
            figure.savefig(str(path), dpi=150, facecolor="white")

        ################################################################
        # Compute, carry, draw, attach, and register the masks
        ################################################################
        def _run(self, session):
            from pathlib import Path

            import nibabel as nib
            import numpy as np

            from .pglExternalTools import pglAFNI, pglExternalTool
            from .pglPipeline import pglActionStatus

            self._productID = None
            self._executionApplication = {"schemaVersion": 1, "operation": "brainMask", "applicationStatus": "notStarted"}
            if not self.outputName.strip() or any(character in self.outputName for character in ("\x00", "\n", "\r", "/")):
                raise ValueError("outputName must be nonblank and contain no slashes, NULs, or newlines.")
            # chosen from the session as it is now (with maskScan=None, the mask scan too), and printed in the log
            plan = self._plan(session)
            self._printPlan(plan)

            # in the session's working folder in the cache (pglSession._workingFolder)
            workspace = session._workingFolder("brainMask")
            (workspace / "figures").mkdir()

            # Compute the mask in the chosen scan.
            maskRecord = plan["mask"]
            source = self._loadScanImage(session, maskRecord["scanIndex"])
            sourcePath = workspace / "maskSourceImage.nii.gz"
            self._writeNifti(source["volume"], source["qformMM"], sourcePath)
            pglMessages.message(f"Computing the brain mask in scan {source['scanIndex']} with AFNI ({self.method})")
            result = pglAFNI(directory=self.afniDirectory).brainMask(sourcePath, method=self.method, dilate=self.dilate, cacheDirectory=workspace, timeout=self.timeout)
            if result is None: raise RuntimeError("AFNI did not return a brain mask.")
            output = result.provenance["invocation"]["result"]["outputs"]["mask"]
            sourceMask = np.asanyarray(nib.load(output["localPath"]).dataobj)
            if sourceMask.ndim == 4: sourceMask = sourceMask[..., 0]
            sourceMask = sourceMask != 0
            if sourceMask.shape != source["shape"]: raise ValueError("The AFNI mask is not on the mask scan's grid.")

            pending = []
            sourceRecord = {key: source[key] for key in ("scanIndex", "scanUUID", "sourceStageID", "nVolumes")}
            sourceRecord.update({"name": maskRecord["name"], "spatialShape": list(source["shape"]), "qformMM": source["qformMM"].tolist(), "voxelCount": int(sourceMask.sum()), "fraction": float(sourceMask.mean()), "maskRole": "maskSource.nii.gz", "figureRole": "figures/maskSource.png", "selection": maskRecord["selection"]})
            path = workspace / "maskSource.nii.gz"
            self._writeNifti(sourceMask.astype(np.uint8), source["qformMM"], path, scan=session.mri.scans[source["scanIndex"]])
            pending.append(("maskSource.nii.gz", path, "application/gzip"))
            path = workspace / "figures" / "maskSource.png"
            self._maskFigure(source["volume"], sourceMask, f"Mask source, scan {source['scanIndex']}: {maskRecord['name'].split(': ')[0]}\n{sourceRecord['voxelCount']:,} voxels in mask ({sourceRecord['fraction']:.1%})", path, maxSlices=120)
            pending.append(("figures/maskSource.png", path, "image/png"))

            # Carry the mask to each scan on its own grid.
            scanRecords = []
            for record in plan["scans"]:
                target = source if record["scanIndex"] == source["scanIndex"] else self._loadScanImage(session, record["scanIndex"])
                mask = self._resampleMask(sourceMask, source["qformMM"], target["shape"], target["qformMM"])
                stem = f"scan{record['scanIndex']:02d}"
                scanRecord = {key: target[key] for key in ("scanIndex", "scanUUID", "sourceStageID", "nVolumes")}
                scanRecord.update({"name": record["name"], "spatialShape": list(target["shape"]), "qformMM": target["qformMM"].tolist(), "voxelCount": int(mask.sum()), "fraction": float(mask.mean()), "maskRole": f"{stem}_mask.nii.gz", "figureRole": f"figures/{stem}_mask.png"})
                if scanRecord["voxelCount"] == 0:
                    raise ValueError(f"The mask does not overlap scan {record['scanIndex']}. Check that the mask scan and this scan come from the same session.")
                path = workspace / f"{stem}_mask.nii.gz"
                self._writeNifti(mask.astype(np.uint8), target["qformMM"], path, scan=session.mri.scans[record["scanIndex"]])
                pending.append((scanRecord["maskRole"], path, "application/gzip"))
                path = workspace / "figures" / f"{stem}_mask.png"
                self._maskFigure(target["volume"], mask, f"Scan {record['scanIndex']}: {record['name'].split(': ')[0]}\n{scanRecord['voxelCount']:,} voxels in mask ({scanRecord['fraction']:.1%})", path)
                pending.append((scanRecord["figureRole"], path, "image/png"))
                scanRecords.append(scanRecord)
                pglMessages.message(f"Scan {record['scanIndex']}: {scanRecord['voxelCount']:,} of {mask.size:,} voxels in mask ({scanRecord['fraction']:.1%})")

            # Attach the files, keeping extensions at the end of versioned names.
            files = {}
            for role, path, mediaType in pending:
                name = Path(role).name
                extension = ".nii.gz" if name.endswith(".nii.gz") else Path(name).suffix
                baseName = f"{self.outputName}_{name[:-len(extension)]}"
                attachmentName = f"{baseName}{extension}"
                suffix = 2
                while attachmentName in session.derivedFiles:
                    attachmentName = f"{baseName}_v{suffix}{extension}"
                    suffix += 1
                identity = pglExternalTool._fileIdentity(path)
                session.addDerivedFile(attachmentName, path, mediaType=mediaType)
                if any(session.derivedFiles[attachmentName][key] != identity[key] for key in ("sha256", "size_bytes")):
                    raise ValueError("A brain-mask file changed while it was attached.")
                files[role] = attachmentName

            # Running again with the same name replaces the earlier mask.
            previous = next((
                record["productID"] for entry in reversed(session.actionHistory)
                if entry.actionStatus == pglActionStatus.SUCCESS
                for record in entry.actionProducts
                if record.get("name") == self.outputName and record.get("kind") == "brainMask" and record.get("recordStatus") == "committed"
            ), None)
            figureRoles = [sourceRecord["figureRole"]] + [record["figureRole"] for record in scanRecords]
            product = self.registerProduct(
                self.outputName, "brainMask", session=session, files=files, supersedesProductID=previous, invocationIDs=[result.invocationID],
                metadata={
                    "schemaVersion": 1,
                    "operation": "brainMask",
                    "backend": "AFNI",
                    "method": self.method,
                    "dilate": self.dilate,
                    "maskSource": sourceRecord,
                    "scans": scanRecords,
                    "mapping": "For each voxel of a scan, its qform gives the magnet-space position and the inverse mask-scan qform gives the nearest mask voxel. Positions outside the mask scan are outside the mask.",
                    "supportArtifacts": [{"role": role, "relativePath": role} for role in figureRoles],
                },
            )
            self._productID = product["productID"]
            self._executionApplication.update({"applicationStatus": "applied", "productID": self._productID, "maskScanIndex": source["scanIndex"], "voxelCounts": {str(record["scanIndex"]): record["voxelCount"] for record in scanRecords}})
            return session

        # ==============================================================
        def _afterSuccess(self, session):
            if not self.showMask or self._productID is None: return
            product = session.getProduct(productID=self._productID)
            if product is not None: product.display()

        ################################################################
        # Show the saved figures with a menu to choose the scan
        ################################################################
        @classmethod
        def displayProduct(cls, product, *, scan=None, cacheDirectory=None):
            """Show the mask figures, with a menu to choose the scan in a notebook.

            scan selects the scan shown first (default: the first scan).
            Outside a notebook, shows that scan's figure only.
            """
            metadata = product.metadata
            # Scan names may end with the source filename after ": ".
            entries = [(f"Scan {record['scanIndex']}: {record['name'].split(': ')[0]}", record["figureRole"], record["scanIndex"]) for record in metadata["scans"]]
            source = metadata["maskSource"]
            entries.append((f"Mask source, scan {source['scanIndex']}: {source['name'].split(': ')[0]}", source["figureRole"], None))
            first = next((role for _, role, index in entries if index == scan), entries[0][1])

            try:
                from IPython import get_ipython
                shell = get_ipython()
                inNotebook = shell is not None and "IPKernelApp" in shell.config
            except ImportError:
                inNotebook = False
            if not inNotebook: return product.displayArtifacts(role=first, cacheDirectory=cacheDirectory)

            import ipywidgets as widgets
            from IPython.display import Image, display

            menu = widgets.Dropdown(options=[(label, role) for label, role, _ in entries], value=first, description="Scan", layout=widgets.Layout(width="60%"))
            output = widgets.Output()

            def show(role):
                path = product.getFile(role=role, cacheDirectory=cacheDirectory)
                with output:
                    output.clear_output(wait=True)
                    if path is None: pglMessages.warning(f"The mask figure {role} could not be retrieved.", level=1)
                    else: display(Image(filename=str(path)))

            menu.observe(lambda change: show(change["new"]), names="value")
            display(widgets.VBox([menu, output]))
            show(first)
            return None

    ################################################################
    # Gray and white matter surfaces and segmentation with FreeSurfer
    ################################################################
    class mriFreeSurfer(_pglSurfaceReconstruction, pglAction):
        """Reconstruct the cortical surfaces and segment the brain with FreeSurfer's recon-all.

        Runs recon-all -all on one T1-weighted anatomy: inputScan, or with
        inputScan=None (default) the session's alignment scan (set by
        pglActionsMRI.mriSetAlignmentScan). The action stops if neither is
        available. FreeSurfer must be installed and licensed
        (pglFreeSurfer().install(); pglFreeSurfer.validate()). It takes about
        2 hours with FreeSurfer 8 and about 24 GB of memory.

        Products (the same as pglActionsMRI.mriFastSurfer makes):
            anatomy: orig.mgz (the anatomy the surfaces were built on) and
                rawavg, T1, brainmask, norm, with the matrices between voxels,
                scanner RAS and FreeSurfer's tkregister RAS in its metadata.
            segmentation: aseg, aparc+aseg, aparc.a2009s+aseg, wmparc,
                ribbon, wm, filled and the statistics.
            surfaces: lh/rh white, pial, orig, smoothwm, inflated, sphere,
                sphere.reg, thickness, curv, sulc, area and the parcellation
                labels, with a figure of the white and pial outlines.
            freesurferSubject: the whole subject folder as a .tar.gz.
        The session becomes the canonical session (session.mri.
        getCanonicalSession()): the one whose anatomy other sessions align to.
        Running again replaces the products; history keeps the earlier ones.
        The figure of the surfaces is shown after it runs.

        highResolution=None (Automatic) keeps sub-millimeter voxels (-cm) when
        the input voxels are smaller than 0.95 mm, and resamples to 1 mm
        otherwise.

        Usage:
            session.configure(pglActionsMRI.mriSetAlignmentScan)
            session.configure(pglActionsMRI.mriFreeSurfer)
            session = session.run()
            session.getProduct("surfaces")
        """
        EXTERNAL_TOOLS = ("freesurfer",)

        command = Unicode(default_value=None, allow_none=True, help=_pglSurfaceReconstruction._commandHelp("recon-all", "pglFreeSurfer.reconAllCommand")).tag(commandFunction="optionsCommand", commandFrom=_pglSurfaceReconstruction.commandOptions, traitDisplayName="Command")
        inputScan = Int(default_value=None, min=0, allow_none=True, help="Zero-based scan to reconstruct (a T1-weighted anatomy). None uses the session's alignment scan (set by mriSetAlignmentScan), or, when that is an MP2RAGE INV2, its UNI image.")
        threads = Int(default_value=None, min=1, allow_none=True, help="Threads for recon-all (-threads). None uses every CPU thread on the computer it runs on.")
        highResolution = Enum([None, True, False], default_value=None, allow_none=True, itemLabelsFunction="getResolutionLabels", traitDisplayName="Resolution", help="The reconstruction's voxel size: the input's (sub-millimeter, -cm) or 1 mm. Automatic (None): the input's when its voxels are smaller than 0.95 mm.")
        extraArguments = List(Unicode(), default_value=[], help="More recon-all options, appended as given.")
        # settings of earlier versions, dropped when history is rebuilt: the session always becomes the canonical session and the figure is
        # always shown; the subject is the session's subject ID and -3T follows the scan's field strength; the FreeSurfer used is the installed one
        _retiredSettings = ("setCanonical", "showSurfaces", "subjectID", "threeTesla", "freesurferDirectory", "timeout")

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.version = "1.0"
            self._productIDs = None

        ################################################################
        # Configure: a preview of the plan
        ################################################################
        def configure(self, *, session=None, **kwargs) -> None:
            from .pglPipeline import pglActionStatus

            self.status = pglActionStatus.INITIALIZED
            self.configureTraits(**kwargs)
            if session is None:
                super().configure()
                return
            # a preview only: the input scan is resolved again when it runs (an earlier queued action may set the alignment scan)
            try:
                self._printPlan(self._plan(session), "FreeSurfer", self._settingsText())
            except _pglNoAlignmentScan:
                _noteNoAlignmentScanYet("mriFreeSurfer")
            except (TypeError, ValueError) as error:
                pglMessages.warning(f"mriFreeSurfer: {error}")
                return
            super().configure(session=session)

        # ==============================================================
        @staticmethod
        def _toolClass():
            from .pglExternalTools import pglFreeSurfer
            return pglFreeSurfer

        # ==============================================================
        def optionsCommand(self):
            """recon-all's command line for these options (pglFreeSurfer.reconAllCommand), with placeholders for values decided where it runs."""
            return self._toolClass().reconAllCommand(subjectID=None, threads=self.threads, highResolution=self.highResolution, threeTesla=None, extraArguments=self.extraArguments)

        # ==============================================================
        def _settingsText(self):
            return ("Edited command: " if self.command is not None else "Command: ") + self.getCommand()

        ################################################################
        # Run recon-all and register the products
        ################################################################
        def _run(self, session):
            from .pglExternalTools import pglFreeSurfer

            self._productIDs = None
            tool = pglFreeSurfer()
            home, _ = tool._checkReady()
            toolVersion = (home / "build-stamp.txt").read_text(encoding="utf-8", errors="replace").strip()

            def runReconstruction(inputImage, subjects, plan, workspace):
                return tool.reconAll(inputImage, subjectsDirectory=subjects, subjectID=plan["subject"], highResolution=plan["highResolution"], threeTesla=plan["threeTesla"], command=self.getCommand(), cacheDirectory=workspace)

            self._reconstruct(session, "FreeSurfer", runReconstruction, toolVersion, self._settingsText())
            return session

        # ==============================================================
        def _afterSuccess(self, session):
            pglMessages.message("This is now the canonical session: other sessions align to its anatomy. Save it with session.saveSession().")
            self._showSurfaceFigure(session)

    ################################################################
    # Gray and white matter surfaces and segmentation with FastSurfer
    ################################################################
    class mriFastSurfer(_pglSurfaceReconstruction, pglAction):
        """Segment the brain and reconstruct the cortical surfaces with FastSurfer.

        FastSurfer segments with a deep network (minutes, on the Apple-silicon
        GPU) and builds FreeSurfer-compatible surfaces (roughly 20-60 minutes
        in all). pgl runs it on Apple-silicon Macs (pglFastSurfer().install());
        elsewhere use pglActionsMRI.mriFreeSurfer. The surfaces need the
        FreeSurfer license.

        The input is inputScan, or with inputScan=None (default) the session's
        alignment scan (set by pglActionsMRI.mriSetAlignmentScan). The products
        are the same as mriFreeSurfer's (anatomy, segmentation, surfaces,
        freesurferSubject), so later actions use either. With
        freesurferParcellation=True (default) FastSurfer also makes
        FreeSurfer's Desikan aparc and ribbon (--fsaparc), so the files match
        recon-all's; its own DKT parcellation is aparc.DKTatlas+aseg. The
        session becomes the canonical session (session.mri.getCanonicalSession()),
        and the figure of the surfaces is shown after it runs.

        Usage:
            session.configure(pglActionsMRI.mriSetAlignmentScan)
            session.configure(pglActionsMRI.mriFastSurfer)
            session = session.run()
            session.getProduct("surfaces")
        """
        EXTERNAL_TOOLS = ("fastsurfer",)

        command = Unicode(default_value=None, allow_none=True, help=_pglSurfaceReconstruction._commandHelp("run_fastsurfer.sh", "pglFastSurfer.fastSurferCommand")).tag(commandFunction="optionsCommand", commandFrom=_pglSurfaceReconstruction.commandOptions + ["device", "freesurferParcellation"], traitDisplayName="Command")
        inputScan = Int(default_value=None, min=0, allow_none=True, help="Zero-based scan to reconstruct (a T1-weighted anatomy). None uses the session's alignment scan (set by mriSetAlignmentScan), or, when that is an MP2RAGE INV2, its UNI image.")
        threads = Int(default_value=None, min=1, allow_none=True, help="Thread budget (--threads). None uses every CPU thread on the computer it runs on.")
        device = Enum(["auto", "mps", "cpu"], default_value="auto", help="Where the segmentation network runs: auto (the GPU when available), mps or cpu.")
        highResolution = Enum([None, True, False], default_value=None, allow_none=True, itemLabelsFunction="getResolutionLabels", traitDisplayName="Resolution", help="The reconstruction's voxel size: the input's (sub-millimeter, --vox_size min) or 1 mm. Automatic (None): the input's when its voxels are smaller than 0.95 mm.")
        freesurferParcellation = Bool(True, help="Also make FreeSurfer's Desikan aparc and ribbon (--fsaparc), so the files match recon-all's.")
        extraArguments = List(Unicode(), default_value=[], help="More run_fastsurfer.sh options, appended as given.")
        # settings of earlier versions, dropped when history is rebuilt: the session always becomes the canonical session and the figure is
        # always shown; the subject is the session's subject ID and --3T follows the scan's field strength; the FastSurfer used is the installed one
        _retiredSettings = ("setCanonical", "showSurfaces", "subjectID", "threeTesla", "fastsurferDirectory", "timeout")

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.version = "1.0"
            self._productIDs = None

        ################################################################
        # Configure: a preview of the plan
        ################################################################
        def configure(self, *, session=None, **kwargs) -> None:
            from .pglPipeline import pglActionStatus

            self.status = pglActionStatus.INITIALIZED
            self.configureTraits(**kwargs)
            if session is None:
                super().configure()
                return
            # a preview only: the input scan is resolved again when it runs (an earlier queued action may set the alignment scan)
            try:
                self._printPlan(self._plan(session), "FastSurfer", self._settingsText())
            except _pglNoAlignmentScan:
                _noteNoAlignmentScanYet("mriFastSurfer")
            except (TypeError, ValueError) as error:
                pglMessages.warning(f"mriFastSurfer: {error}")
                return
            super().configure(session=session)

        # ==============================================================
        @staticmethod
        def _toolClass():
            from .pglExternalTools import pglFastSurfer
            return pglFastSurfer

        # ==============================================================
        def optionsCommand(self):
            """run_fastsurfer.sh's command line for these options (pglFastSurfer.fastSurferCommand), with placeholders for values decided where it runs."""
            return self._toolClass().fastSurferCommand(subjectID=None, threads=self.threads, device=self.device, highResolution=self.highResolution, threeTesla=None,
                                                       freesurferParcellation=self.freesurferParcellation, extraArguments=self.extraArguments)

        # ==============================================================
        def _settingsText(self):
            return ("Edited command: " if self.command is not None else "Command: ") + self.getCommand()

        ################################################################
        # Run FastSurfer and register the products
        ################################################################
        def _run(self, session):
            from .pglExternalTools import pglFastSurfer

            self._productIDs = None
            tool = pglFastSurfer()
            home, _ = tool._checkReady()
            build = home / "BUILD.info"
            toolVersion = build.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip() if build.is_file() else tool.release

            def runReconstruction(inputImage, subjects, plan, workspace):
                return tool.run(inputImage, subjectsDirectory=subjects, subjectID=plan["subject"], highResolution=plan["highResolution"], threeTesla=plan["threeTesla"], command=self.getCommand(), cacheDirectory=workspace)

            self._reconstruct(session, "FastSurfer", runReconstruction, toolVersion, self._settingsText())
            return session

        # ==============================================================
        def _afterSuccess(self, session):
            pglMessages.message("This is now the canonical session: other sessions align to its anatomy. Save it with session.saveSession().")
            self._showSurfaceFigure(session)

    ################################################################
    # Align a session to a canonical anatomy (AFNI 3dAllineate)
    ################################################################
    class mriAlignToCanonical(_pglCanonicalSession, pglAction):
        """Align the session's scans to a canonical anatomy made by FreeSurfer or FastSurfer.

        The canonical anatomy is that of canonicalSessionID, the checkpoint
        saved after pglActionsMRI.mriFreeSurfer or mriFastSurfer ran (usually
        another session of the same subject, loaded from this session's
        database); with canonicalSessionID=None (default), this session's own.
        Its anatomy, surfaces and segmentation products are the ones its
        canonical anatomy names, or, when it names none, its products named
        anatomy, surfaces and segmentation.

        The session's alignment scan (set by pglActionsMRI.mriSetAlignmentScan,
        or alignmentScan to choose another) is registered to the anatomy's
        brainmask.mgz with AFNI 3dAllineate: a rigid fit (shift and rotate)
        with the cost function cost. That gives scanner2canonical, the
        transform from this session's scanner space to the canonical anatomy's
        (FreeSurfer's orig.mgz vox2ras). When the session has the scan the
        anatomy was made from, with the qform the reconstruction was given
        (checked against its mri/rawavg.mgz; pglMRI._canonicalScannerMatch),
        its scanner space is the anatomy's exactly: scanner2canonical is the
        identity, and AFNI is not run (a registration would only come close).
        Every scan of the session shares the scanner space, so it aligns each
        of them: each scan's sform
        (scan2canonical) is set to scanner2canonical·qform_i (scan2scanner;
        pglMRIScan.setSform, sform_code 2), always from its own qform, in
        its current header, saved with the session. Everything that reads a
        scan's position does so through session.mri.getTransform(i, "sform"), so the
        new sforms reach the viewers, masks and exports. The acquisition files
        are not changed.

        scanner2canonical and the anatomy it names are kept as the alignment's record
        (session.mri.getAnatomyAlignment()). The product holds two figures of the white (yellow) and
        pial (red) surfaces drawn on the alignment scan, placed by its qform
        alone and aligned, and the matrices. The history records how far the
        alignment moved the scans and how well the scan matches the anatomy
        before and after (correlation inside the brain).

        Configuring with a session prints the plan as a preview; the alignment
        scan and the anatomy are resolved again when it runs.

        Usage:
            session.configure(pglActionsMRI.mriSetAlignmentScan)
            session.configure(pglActionsMRI.mriAlignToCanonical, canonicalSessionID=76)
            session = session.run()
            session.mri.getTransform(10, "sform")
            session.getProduct("anatomyAlignment").display()
        """
        EXTERNAL_TOOLS = ("afni",)

        canonicalSessionID = Int(default_value=None, min=0, allow_none=True, help="Checkpoint (session ID) with the canonical anatomy to align to: the one saved after mriFreeSurfer or mriFastSurfer ran. None uses the anatomy this session is already aligned to, else this session's own.")
        alignmentScan = Int(default_value=None, min=0, allow_none=True, help="Zero-based scan to register to the anatomy. None uses the session's alignment scan (set by mriSetAlignmentScan).")
        cost = Enum(["lpa", "nmi", "lpc", "ls", "mi"], default_value="lpa", help="3dAllineate cost function: lpa (default; local Pearson, for anatomies of different contrast such as an MP2RAGE INV2 and a T1), nmi (normalized mutual information), lpc (for an EPI), ls (same contrast) or mi.")
        outputName = Unicode("anatomyAlignment", help="Name of the alignment product (its figures and matrices).")
        outputLabel = Unicode("Alignment to the canonical anatomy", help="Readable title of the product, shown in the database viewer's history. outputName stays the name session.getProduct() selects it by.")
        showAlignment = Bool(True, help="Show the figures of the surfaces on the aligned scan after success.")
        afniDirectory = Unicode(default_value=None, allow_none=True, help="AFNI executable directory.")
        timeout = Float(default_value=None, allow_none=True, help="Timeout in seconds for 3dAllineate. None has no limit.")

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.version = "1.0"
            self._productID = None

        ################################################################
        # Configure: a preview of the plan
        ################################################################
        def configure(self, *, session=None, **kwargs) -> None:
            from .pglPipeline import pglActionStatus

            self.status = pglActionStatus.INITIALIZED
            self.configureTraits(**kwargs)
            if session is None:
                super().configure()
                return
            # a preview only: the alignment scan and the anatomy are resolved again when it runs
            try:
                self._printPlan(session, self._scanIndex(session))
            except _pglNoAlignmentScan:
                _noteNoAlignmentScanYet("mriAlignToCanonical")
            except (TypeError, ValueError) as error:
                pglMessages.warning(f"mriAlignToCanonical: {error}")
                return
            super().configure(session=session)

        # ==============================================================
        def _scanIndex(self, session):
            """The scan to register: alignmentScan, else the session's alignment scan."""
            from .pglSession import pglSession

            if not isinstance(session, pglSession) or session.mri is None or not session.mri.scans:
                raise ValueError("An alignment to an anatomy needs a session with MRI scans.")
            if self.alignmentScan is not None:
                if not 0 <= self.alignmentScan < len(session.mri.scans):
                    raise ValueError(f"alignmentScan {self.alignmentScan} is out of range; valid scans are 0 through {len(session.mri.scans) - 1}.")
                return self.alignmentScan
            index = session.mri.getAlignmentScan()
            if index is None:
                raise _pglNoAlignmentScan("The session has no alignment scan to register. Run pglActionsMRI.mriSetAlignmentScan first, or set alignmentScan.")
            return index

        # ==============================================================
        def _printPlan(self, session, index):
            name = (session.mri.scans[index].name or f"Scan {index}").replace("\n", " ").replace("\r", " ").split(": ")[0]
            source = "alignmentScan" if self.alignmentScan is not None else "the session's alignment scan"
            canonicalSessionID = self._canonicalSessionID(session)
            anatomy = "this session's canonical anatomy" if canonicalSessionID is None else f"the canonical anatomy of checkpoint {canonicalSessionID}"
            pglMessages.printHeader("alignment to the canonical anatomy")
            pglMessages.print(f"Register scan {index}: {name} ({source})")
            pglMessages.print(f"  to {anatomy} (its brainmask.mgz), with AFNI 3dAllineate: rigid, cost {self.cost};")
            pglMessages.print("  or, when the session has the scan the anatomy was made from with its qform unchanged, by the identity (no registration).")
            pglMessages.print(f"  Every scan's sform (scan2canonical) becomes scanner2canonical·qform (pglMRIScan.setSform); {len(session.mri.scans)} scans.")

        ################################################################
        # Resample the scan onto the anatomy's grid
        ################################################################
        @staticmethod
        def _resample(values, scan2scanner, shape, orig2canonical, scanner2canonical):
            """The scan (values, placed in its scanner space by scan2scanner, its qform in mm) on the anatomy's grid (shape, orig2canonical),
            moved by scanner2canonical: trilinear, zero outside the scan. Slice by slice to bound memory."""
            import numpy as np
            from scipy.ndimage import map_coordinates

            toScan = np.linalg.inv(scan2scanner) @ np.linalg.inv(scanner2canonical) @ orig2canonical
            result = np.zeros(shape, dtype=np.float32)
            ij = np.indices(shape[:2]).reshape(2, -1).astype(float)
            for k in range(shape[2]):
                points = toScan[:3, :2] @ ij + toScan[:3, 2:3] * k + toScan[:3, 3:4]
                result[:, :, k] = map_coordinates(values, points, order=1, cval=0.0).reshape(shape[:2])
            return result

        # ==============================================================
        @staticmethod
        def _match(anatomy, scan):
            """Correlation of the anatomy's and the scan's intensities in the brain (the anatomy's nonzero voxels the scan covers), or None."""
            import numpy as np

            inside = (anatomy > 0) & (scan != 0)
            if inside.sum() < 1000: return None
            return float(np.corrcoef(anatomy[inside], scan[inside])[0, 1])

        # ==============================================================
        @staticmethod
        def _movement(matrix):
            """How far a rigid matrix moves the head: its rotation in degrees, and the largest shift (mm) of a point within 80 mm of the anatomy's center."""
            import numpy as np

            rotation = matrix[:3, :3]
            degrees = float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))
            corners = np.array([[x, y, z] for x in (-80, 80) for y in (-80, 80) for z in (-80, 80)], dtype=float).T
            shift = float(np.linalg.norm(rotation @ corners + matrix[:3, 3:4] - corners, axis=0).max())
            return {"rotationDegrees": round(degrees, 3), "translationMM": round(float(np.linalg.norm(matrix[:3, 3])), 3), "maximumShiftMM": round(shift, 3)}

        ################################################################
        # Register, store R, draw, and register the product
        ################################################################
        def _run(self, session):
            from pathlib import Path

            import nibabel as nib
            import numpy as np

            from .pglExternalTools import pglAFNI, pglExternalTool
            from .pglPipeline import pglActionStatus

            self._productID = None
            self._executionApplication = {"schemaVersion": 1, "operation": "anatomyAlignment", "applicationStatus": "notStarted"}
            if not self.outputName.strip() or any(character in self.outputName for character in ("\x00", "\n", "\r", "/")):
                raise ValueError("outputName must be nonblank and contain no slashes, NULs, or newlines.")
            # chosen from the session as it is now, and printed in the log
            index = self._scanIndex(session)
            self._printPlan(session, index)
            scan = session.mri.scans[index]
            name = (scan.name or f"Scan {index}").replace("\n", " ").replace("\r", " ").split(": ")[0]

            anatomySession = self._canonicalSession(session)
            label = "This session" if anatomySession is session else f"Checkpoint {anatomySession.sessionID}"
            products, canonical = self._canonicalProducts(anatomySession, label)
            anatomyProduct = products["anatomy"]
            imageRole = "mri/brainmask.mgz" if "mri/brainmask.mgz" in anatomyProduct.listArtifacts() else "mri/orig.mgz"
            anatomyPath = anatomyProduct.getFile(imageRole)
            if anatomyPath is None: raise ValueError(f"The anatomy's {imageRole} could not be retrieved.")

            # in the session's working folder in the cache (pglSession._workingFolder)
            workspace = session._workingFolder("anatomyAlignment")
            (workspace / "figures").mkdir()
            anatomyImage = nib.load(str(anatomyPath))
            anatomyValues = np.asarray(anatomyImage.dataobj, dtype=np.float32)
            anatomyAffine = np.asarray(anatomyImage.affine, dtype=float)
            basePath = workspace / "anatomy.nii.gz"
            pglActionsMRI.mriBrainMaskAFNI._writeNifti(anatomyValues, anatomyAffine, basePath)
            source = pglActionsMRI.mriBrainMaskAFNI._loadScanImage(session, index)
            sourcePath = workspace / "alignmentScan.nii.gz"
            pglActionsMRI.mriBrainMaskAFNI._writeNifti(source["volume"], source["qformMM"], sourcePath)

            # the same scanner space as the anatomy's (the scan it was made from, unchanged): the identity, exactly; else AFNI registers it
            scannerMatch = session.mri._canonicalScannerMatch(canonical, anatomyProduct)
            result = None
            if scannerMatch["match"]:
                pglMessages.message(f"No registration needed: {scannerMatch['reason']}, so this session's scanner space is the canonical anatomy's (scanner2canonical is the identity).")
                scanner2canonical = np.eye(4)
            else:
                pglMessages.message(f"Registering scan {index} to the anatomy with AFNI 3dAllineate (cost {self.cost}): {scannerMatch['reason']}")
                result = pglAFNI(directory=self.afniDirectory).alignToAnatomy(sourcePath, basePath, cost=self.cost, cacheDirectory=workspace, timeout=self.timeout)
                if result is None: raise RuntimeError("AFNI did not return an alignment.")
                alignment = result.provenance["invocation"]["result"]["outputs"]["alignment"]
                # this session's scanner space to the canonical anatomy's (the source is in scanner space, the base in canonical space)
                scanner2canonical = np.asarray(alignment["source2base"], dtype=float)
            method = "identity" if result is None else "AFNI 3dAllineate"
            movement = self._movement(scanner2canonical)

            # The scan before (placed by its qform alone) and after alignment, on the anatomy's grid.
            pglMessages.message("Drawing the surfaces on the scan before and after alignment")
            before = self._resample(source["volume"], source["qformMM"], anatomyValues.shape, anatomyAffine, np.eye(4))
            after = self._resample(source["volume"], source["qformMM"], anatomyValues.shape, anatomyAffine, scanner2canonical)
            match = {"before": self._match(anatomyValues, before), "after": self._match(anatomyValues, after)}
            subject = self._subjectFolder(products, workspace / "subject")
            pending = []
            afterText = "aligned" if result is not None else "placed by its qform: this session's scanner space is the anatomy's"
            for state, values, text in (("after", after, afterText), ("before", before, "placed by its qform alone (before alignment)")):
                path = workspace / "figures" / f"{state}.png"
                correlation = f", correlation with the anatomy {match[state]:.3f}" if match[state] is not None else ""
                _pglSurfaceReconstruction._surfaceFigure(subject, path, title=f"Scan {index} ({name}), {text}{correlation}\nwhite (yellow) and pial (red) surfaces of {label.lower()}'s canonical anatomy", volume=(values, anatomyAffine))
                pending.append((f"figures/{state}.png", path, "image/png"))
            del before, after

            matrixPath = workspace / "scanner2canonical.txt"
            np.savetxt(matrixPath, scanner2canonical, fmt="%.8f", header=f"scanner2canonical: scanner RAS (mm) of this session -> scanner RAS of the canonical anatomy ({label.lower()}); scan2canonical_i (sform_i) = scanner2canonical @ scan2scanner_i (qform_i)")
            pending.append(("scanner2canonical.txt", matrixPath, "text/plain"))
            if result is not None:
                afniFile = result.provenance["invocation"]["result"]["outputs"]["aff12"]
                pending.append(("alignment.aff12.1D", Path(afniFile["localPath"]), "text/plain"))

            # Attach the files, keeping extensions at the end of versioned names.
            files = {}
            for role, path, mediaType in pending:
                attachmentName = _pglSurfaceReconstruction._attachmentName(session, self.outputName, role)
                identity = pglExternalTool._fileIdentity(path)
                session.addDerivedFile(attachmentName, path, mediaType=mediaType)
                if any(session.derivedFiles[attachmentName][key] != identity[key] for key in ("sha256", "size_bytes")):
                    raise ValueError("An alignment file changed while it was attached.")
                files[role] = attachmentName

            reference = None
            if anatomySession is not session:
                from .pglDatabase import pglDatabase
                reference = pglDatabase._getBoundCheckpointReference(anatomySession)
            metadata = anatomyProduct.metadata
            anatomyRecord = {
                "sessionID": anatomySession.sessionID if anatomySession is not session else None,
                "databaseName": reference["databaseName"] if reference else None,
                "databaseID": reference["databaseID"] if reference else None,
                "tool": metadata.get("tool"), "subjectID": metadata.get("subjectID"),
                "productIDs": {productName: product.productID for productName, product in products.items()},
                "canonical": canonical is not None, "image": imageRole,
            }
            record = {"schemaVersion": 1, "scanner2canonical": scanner2canonical.tolist(), "scanUUID": scan.uuid, "anatomy": anatomyRecord, "method": method,
                      "scannerMatch": {key: scannerMatch[key] for key in ("match", "differenceMM", "reason")}, "cost": None if result is None else self.cost,
                      "afniVersion": None if result is None else result.provenance["invocation"]["result"].get("reportedVersion")}
            type(session.mri)._checkAnatomyAlignment(record)

            # Running again with the same name replaces the earlier alignment product.
            previous = next((
                productRecord["productID"] for entry in reversed(session.actionHistory)
                if entry.actionStatus == pglActionStatus.SUCCESS
                for productRecord in entry.actionProducts
                if productRecord.get("name") == self.outputName and productRecord.get("kind") == "anatomyAlignment" and productRecord.get("recordStatus") == "committed"
            ), None)
            product = self.registerProduct(
                self.outputName, "anatomyAlignment", session=session, files=files, supersedesProductID=previous, invocationIDs=[] if result is None else [result.invocationID], label=self.outputLabel,
                metadata={
                    "schemaVersion": 1, "operation": "anatomyAlignment", "backend": method, "scannerMatch": record["scannerMatch"],
                    "scan": {"scanIndex": index, "scanUUID": scan.uuid, "name": name, "sourceStageID": source["sourceStageID"], "qformMM": source["qformMM"].tolist()},
                    "anatomy": anatomyRecord, "scanner2canonical": scanner2canonical.tolist(), "cost": record["cost"], "movement": movement, "match": match,
                    "mapping": "scan2canonical_i (sform_i) = scanner2canonical · scan2scanner_i (qform_i, in millimeters) for every scan i of the session.",
                    "supportArtifacts": [{"role": role, "relativePath": role} for role in ("figures/after.png", "figures/before.png")],
                },
            )
            self._productID = product["productID"]
            # Each scan's sform: R·its qform, in its current header (the one place a scan's position is read from), with the canonical
            # anatomy it places the scan in (pglMRIScan.getCanonical), so ROIs on that anatomy are placed in it
            placedIn = {"anatomyProductID": products["anatomy"].productID, "sessionID": anatomyRecord["sessionID"], "databaseName": anatomyRecord["databaseName"],
                        "databaseID": anatomyRecord["databaseID"]}
            applied, unplaced = [], []
            for scanIndex, eachScan in enumerate(session.mri.scans):
                qform = eachScan.getTransforms()["qform"]
                if qform is None:
                    unplaced.append(scanIndex)
                    continue
                eachScan.setSform(scanner2canonical @ qform, code=2, canonical=placedIn)
                applied.append(scanIndex)
            if unplaced: pglMessages.warning(f"Scans {', '.join(str(value) for value in unplaced)} have no coded qform in known units, so their sforms were not set.", level=1)
            previousAlignment = session.mri.getAnatomyAlignment()
            session.mri.anatomyAlignment = record
            self._executionApplication.update({"applicationStatus": "applied", "productID": self._productID, "scanIndex": index, "scanUUID": scan.uuid, "anatomy": anatomyRecord, "method": method,
                                               "scanner2canonical": scanner2canonical.tolist(), "movement": movement, "match": match, "sformsSet": applied, "replacedAlignment": previousAlignment is not None})

            correlation = f" Correlation with the anatomy: {match['before']:.3f} before, {match['after']:.3f} after." if None not in match.values() else ""
            pglMessages.message(f"The alignment moves the scans {movement['rotationDegrees']:.2f}° and {movement['translationMM']:.2f} mm (up to {movement['maximumShiftMM']:.2f} mm within 80 mm of the center).{correlation}")
            return session

        # ==============================================================
        def _afterSuccess(self, session):
            pglMessages.message("The session is aligned to the canonical anatomy: each scan's sform now maps it to the anatomy (session.mri.getTransform(scanNum, 'sform')). Save it with session.saveSession().")
            if not self.showAlignment or self._productID is None: return
            product = session.getProduct(productID=self._productID)
            if product is not None: product.display()

        ################################################################
        # Show the figures, with a menu to choose before or after
        ################################################################
        @classmethod
        def displayProduct(cls, product, *, state="after", cacheDirectory=None):
            """Show the surfaces on the aligned scan, with a menu to show the scan before alignment, in a notebook.

            state selects the figure shown first: "after" (default) or "before". Outside a notebook, shows that figure only.
            """
            entries = [("Aligned", "figures/after.png"), ("Before alignment (qform alone)", "figures/before.png")]
            first = "figures/before.png" if state == "before" else "figures/after.png"
            try:
                from IPython import get_ipython
                shell = get_ipython()
                inNotebook = shell is not None and "IPKernelApp" in shell.config
            except ImportError:
                inNotebook = False
            if not inNotebook: return product.displayArtifacts(role=first, cacheDirectory=cacheDirectory)

            import ipywidgets as widgets
            from IPython.display import Image, display

            menu = widgets.Dropdown(options=entries, value=first, description="Show", layout=widgets.Layout(width="60%"))
            output = widgets.Output()

            def show(role):
                path = product.getFile(role=role, cacheDirectory=cacheDirectory)
                with output:
                    output.clear_output(wait=True)
                    if path is None: pglMessages.warning(f"The alignment figure {role} could not be retrieved.", level=1)
                    else: display(Image(filename=str(path)))

            menu.observe(lambda change: show(change["new"]), names="value")
            display(widgets.VBox([menu, output]))
            show(first)
            return None

    ################################################################
    # Visual areas from the Benson atlas (neuropythy), as ROIs
    ################################################################
    class mriBensonAtlas(_pglCanonicalSession, pglAction):
        """Put the Benson retinotopy atlas on the canonical anatomy and make an ROI of each visual area.

        Neuropythy (pglNeuropythy) carries the Benson atlas (benson14, version
        4.0; Benson & Winawer 2018) from fsaverage onto the canonical
        anatomy's surfaces through their sphere.reg: each vertex of visual
        cortex gets its visual area, eccentricity, polar angle and pRF size.
        Each area of each hemisphere becomes a vertex ROI (pglMRIROI): the
        vertices of the canonical anatomy's white and pial surfaces that
        neuropythy labels that area (lV1, rV1, ...), and each area of both
        hemispheres an ROI made of those two (V1 of lV1 and rV1; V2, V3,
        hV4, VO1, VO2, LO1, LO2, TO1, TO2, V3b, V3a), in group group of the
        session's ROIs: session.mri.rois.benson.V1 (or
        session.mri.getROI("benson", "V1")). Their voxels in a scan are
        computed when asked for (roi.getScanCoords(scan, depth=...,
        minCortexShare=...)), at the cortical depth and shares an analysis
        chooses, through the scan's alignment, so a session aligned to the
        canonical anatomy (pglActionsMRI.mriAlignToCanonical) shows them in
        its scans.

        The anatomy is that of the canonical session: canonicalSessionID,
        or with None the session this one is aligned to, else this session
        (the checkpoint saved after mriFreeSurfer or mriFastSurfer ran). ROIs
        usually belong in the canonical session; made in another session, they
        are still on the canonical anatomy's grid. The ROI product
        (kind "rois") also keeps neuropythy's maps (surf/<hemi>.benson14_*.mgz
        and, with volumeExport, mri/benson14_*.mgz) and a figure of the ROIs
        on slices. Neuropythy and FreeSurfer (for fsaverage) must be installed
        (pglNeuropythy().install(); pglFreeSurfer().install()).

        Usage:
            session.configure(pglActionsMRI.mriBensonAtlas)
            session = session.run()
            session.mri.rois.benson.lV1.getScanCoords(10)
            session.mri.rois.benson.V1.getVertices()
        """
        # neuropythy, and FreeSurfer's fsaverage subject, which it maps the atlas from
        EXTERNAL_TOOLS = ("neuropythy", "freesurfer")

        command = Unicode(default_value=None, allow_none=True, help="The neuropythy command line that runs. It follows the options below as they change; check Free edit to edit it as text instead (the options are then not used), and uncheck it to drop the edits. {subject} is the canonical anatomy's subject folder, filled in where it runs. None: the command the options make (pglNeuropythy.atlasCommand).").tag(commandFunction="optionsCommand", commandFrom=["volumeExport"], traitDisplayName="Command")
        canonicalSessionID = Int(default_value=None, min=0, allow_none=True, help="Checkpoint (session ID) with the canonical anatomy: the one saved after mriFreeSurfer or mriFastSurfer ran. None uses the anatomy this session is aligned to, else this session's own.")
        group = Unicode("benson", help="The ROI group the visual areas go in: session.mri.rois.<group>. An earlier group of this name is replaced.")
        volumeExport = Bool(True, help="Also keep neuropythy's maps as volumes on the anatomy's grid (mri/benson14_*.mgz; --volume-export), e.g. for Freeview.")
        outputName = Unicode("bensonAtlas", help="Name of the ROI product.")
        outputLabel = Unicode("Benson atlas visual areas", help="Readable title of the product, shown in the database viewer's history.")

        # the visual areas by their number in the atlas (pglNeuropythy.bensonAreas), each with its hue (as mrTools: hsv over the areas)
        hemispheres = {"lh": ("l", "left"), "rh": ("r", "right")}

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.version = "1.0"
            self._productID = None

        ################################################################
        # Configure: a preview of the plan
        ################################################################
        def configure(self, *, session=None, **kwargs) -> None:
            from .pglPipeline import pglActionStatus

            self.status = pglActionStatus.INITIALIZED
            self.configureTraits(**kwargs)
            if session is None:
                super().configure()
                return
            # a preview only: the anatomy is resolved again when it runs
            try:
                self._printPlan(session)
            except (TypeError, ValueError) as error:
                pglMessages.warning(f"mriBensonAtlas: {error}")
                return
            super().configure(session=session)

        # ==============================================================
        def optionsCommand(self):
            """neuropythy's atlas command line for these options (pglNeuropythy.atlasCommand)."""
            from .pglExternalTools import pglNeuropythy
            return pglNeuropythy.atlasCommand(atlases=("benson14",), volumeExport=self.volumeExport)

        # ==============================================================
        def getCommand(self):
            """The command line that runs: command when edited freely, else the one the options make."""
            return self.command if self.command is not None else self.optionsCommand()

        # ==============================================================
        def _printPlan(self, session):
            import re

            if session.mri is None: raise ValueError("The Benson atlas needs a session with MRI data.")
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", self.group): raise ValueError(f"group must be an identifier (letters, digits, _), not {self.group!r}.")
            sessionID = self._canonicalSessionID(session)
            pglMessages.printHeader("Benson atlas")
            pglMessages.print(f"Put the Benson atlas on {'this session' if sessionID is None else f'checkpoint {sessionID}'}'s canonical anatomy with neuropythy.")
            pglMessages.print(f"  Command: {self.getCommand()}")
            pglMessages.print(f"  ROIs V1, lV1, rV1, V2, ... (36) in session.mri.rois.{self.group}: the surface vertices of each area (V1 is lV1 and rV1).")
            if sessionID is None and not session.mri._holdsCanonical():
                pglMessages.print("  This session holds no canonical anatomy and is not aligned to one: set canonicalSessionID, or run mriAlignToCanonical first.")

        ################################################################
        # Run neuropythy, make the ROIs, and register the product
        ################################################################
        def _run(self, session):
            from pathlib import Path

            import nibabel as nib
            import numpy as np

            from .pglExternalTools import pglExternalTool, pglNeuropythy
            from .pglPipeline import pglActionStatus

            self._productID = None
            self._printPlan(session)
            anatomySession = self._canonicalSession(session)
            label = "This session" if anatomySession is session else f"Checkpoint {anatomySession.sessionID}"
            products, canonical = self._canonicalProducts(anatomySession, label)
            if "segmentation" not in products: raise ValueError(f"{label} has no segmentation product, which neuropythy needs (ribbon.mgz).")
            tool = pglNeuropythy()

            # A subject folder of links to the products' files: neuropythy writes its maps beside them
            workspace = session._workingFolder("bensonAtlas")
            subject = workspace / "subject"
            roles = {"anatomy": ["mri/orig.mgz", "mri/T1.mgz", "mri/brainmask.mgz"], "segmentation": ["mri/ribbon.mgz", "mri/aseg.mgz"],
                     "surfaces": [f"surf/{hemi}.{name}" for name in ("white", "pial", "sphere", "sphere.reg", "inflated", "curv", "thickness", "sulc") for hemi in ("lh", "rh")]}
            roles = {name: [role for role in names if role in products[name].listArtifacts()] for name, names in roles.items()}
            self._subjectFolder(products, subject, roles)
            (subject / "label").mkdir(exist_ok=True)

            pglMessages.message("Putting the Benson atlas on the anatomy with neuropythy")
            result = tool.atlas(subject, command=self.getCommand(), cacheDirectory=workspace)
            if result is None: raise RuntimeError("neuropythy did not finish.")

            # Each area of each hemisphere: the vertices of the canonical anatomy's surfaces neuropythy gives that area. They are kept as
            # vertices; their voxels in a scan are computed when asked for (pglMRIROI.getScanCoords), at the depth and shares asked for
            from .pglMRI import pglMRI, pglMRIROI, pglMRISurface
            # each area in its family's colors (the early visual areas, VO, LO, TO: pglMRIROI.COLOR_GROUPS)
            def areaColor(area): return [round(float(value), 4) for value in pglMRIROI.schemeColor(area, pglMRIROI.groupOf(area))]
            arrays, records, surfaces = {}, {}, {}
            transforms = pglMRI._anatomyTransforms(products["anatomy"])
            for hemi, (prefix, side) in self.hemispheres.items():
                varea = np.asarray(nib.load(str(subject / "surf" / f"{hemi}.benson14_varea.mgz")).get_fdata()).reshape(-1).round().astype(int)
                white, pial = (pglMRISurface.load(subject / "surf" / f"{hemi}.{name}", transforms["tkr"]) for name in ("white", "pial"))
                if not len(varea) == len(white.vertices) == len(pial.vertices): raise ValueError(f"neuropythy's {hemi} map has {len(varea)} values for {len(white.vertices)} vertices.")
                surfaces[hemi] = {"white": white.vertices, "pial": pial.vertices, "faces": white.faces}
                for number, area in pglNeuropythy.bensonAreas.items():
                    vertices = np.flatnonzero(varea == number).astype(np.int32)
                    if not len(vertices): continue
                    name = f"{prefix}{area}"
                    arrays[f"{name}.{hemi}"] = vertices
                    records[name] = {"type": "vertices", "label": f"{area} ({side})", "area": area, "hemisphere": side, "colorGroup": pglMRIROI.groupOf(area), "color": areaColor(area),
                                     "vertexCount": {hemi: int(len(vertices))}, "file": "rois.npz"}
            if not records: raise ValueError("neuropythy labeled no visual areas on the anatomy.")
            hemisphereRecords = dict(records)

            # Each area of both hemispheres (V1 is lV1 and rV1 together: it names them, combines), listed before its hemispheres
            ordered = {}
            for number, area in pglNeuropythy.bensonAreas.items():
                sides = [f"{prefix}{area}" for prefix, _ in self.hemispheres.values() if f"{prefix}{area}" in records]
                if not sides: continue
                if len(sides) == 2:
                    ordered[area] = {"type": "vertices", "label": f"{area} (both hemispheres)", "area": area, "hemisphere": "both", "colorGroup": records[sides[0]]["colorGroup"],
                                     "color": records[sides[0]]["color"], "combines": sides,
                                     "vertexCount": {hemi: count for name in sides for hemi, count in records[name]["vertexCount"].items()}}
                for name in sides: ordered[name] = records[name]
            records = ordered
            roiPath = workspace / "rois.npz"
            np.savez_compressed(roiPath, **arrays)

            pglMessages.message("Drawing the ROIs on slices")
            # each hemisphere's areas as voxels of orig.mgz's grid, halfway through the cortex (as getScanCoords gives them by default)
            orig = nib.load(str(subject / "mri" / "orig.mgz"))
            sampling = pglMRIROI.sampleCortex(surfaces, np.linalg.inv(transforms["orig"]), orig.shape[:3], depth=0.5)
            hemisphereCoords = {}
            for name, record in hemisphereRecords.items():
                hemi = next(iter(record["vertexCount"]))
                coords, cortexShare, _ = pglMRIROI.vertexShares(sampling, {hemi: arrays[f"{name}.{hemi}"]})
                hemisphereCoords[name] = pglMRIROI.selectVoxels({"coords": coords, "cortexShare": cortexShare, "volumeShare": None})
            figure = workspace / "rois.png"
            backdrop = subject / "mri" / ("T1.mgz" if (subject / "mri" / "T1.mgz").exists() else "orig.mgz")
            self._roiFigure(backdrop, hemisphereCoords, hemisphereRecords, figure, title=f"Benson atlas visual areas on {label.lower()}'s canonical anatomy")

            # Attach the ROIs, the figure and neuropythy's maps
            pending = [("rois.npz", roiPath, "application/octet-stream"), ("figures/rois.png", figure, "image/png")]
            pending += [(f"surf/{path.name}", path, "application/octet-stream") for path in sorted((subject / "surf").glob("?h.benson14_*.mgz"))]
            pending += [(f"mri/{path.name}", path, "application/octet-stream") for path in sorted((subject / "mri").glob("benson14_*.mgz"))]
            files = {}
            for role, path, mediaType in pending:
                attachmentName = _pglSurfaceReconstruction._attachmentName(session, self.outputName, role)
                identity = pglExternalTool._fileIdentity(path)
                session.addDerivedFile(attachmentName, path, mediaType=mediaType)
                if any(session.derivedFiles[attachmentName][key] != identity[key] for key in ("sha256", "size_bytes")): raise ValueError(f"{role} changed while it was attached.")
                files[role] = attachmentName

            reference = None
            if anatomySession is not session:
                from .pglDatabase import pglDatabase
                reference = pglDatabase._getBoundCheckpointReference(anatomySession)
            anatomyRecord = {"sessionID": anatomySession.sessionID if anatomySession is not session else None, "databaseName": reference["databaseName"] if reference else None,
                             "databaseID": reference["databaseID"] if reference else None, "subjectID": products["anatomy"].metadata.get("subjectID"),
                             "productIDs": {name: product.productID for name, product in products.items()}, "canonical": canonical is not None}
            previous = next((record["productID"] for entry in reversed(session.actionHistory) if entry.actionStatus == pglActionStatus.SUCCESS for record in entry.actionProducts
                             if record.get("name") == self.outputName and record.get("kind") == "rois" and record.get("recordStatus") == "committed"), None)
            version = result.provenance["invocation"]["result"].get("reportedVersion") if isinstance(result.provenance, dict) else None
            # neuropythy's volume maps, as overlays on orig.mgz's voxels; values below each cutoff (the cortex it leaves unlabeled, 0) hidden
            for role, (name, label, colormap, limits, cutoff) in self.OVERLAY_MAPS.items():
                if role in files: self.registerOverlay(role, session=session, space="orig", anatomyProductID=products["anatomy"].productID, name=name, label=label, colormap=colormap, range=limits, cutoff=cutoff)
            product = self.registerProduct(
                self.outputName, "rois", session=session, files=files, supersedesProductID=previous, invocationIDs=[result.invocationID], label=self.outputLabel,
                metadata={"schemaVersion": 1, "operation": "roiAtlas", "atlas": "benson14", "atlasVersion": "4.0", "tool": "neuropythy", "toolVersion": version or pglNeuropythy.release,
                          "command": self.getCommand(), "group": self.group, "anatomy": anatomyRecord, "rois": records,
                          "areas": {str(number): area for number, area in pglNeuropythy.bensonAreas.items()},
                          "supportArtifacts": [{"role": "figures/rois.png", "relativePath": "figures/rois.png"}]},
            )
            self._productID = product["productID"]
            session.mri.setROIs(self.group, self._productID, list(records))
            vertexCounts = {name: sum(record["vertexCount"].values()) for name, record in records.items()}
            self._executionApplication = {"schemaVersion": 1, "operation": "roiAtlas", "applicationStatus": "applied", "productID": self._productID, "group": self.group,
                                          "rois": vertexCounts, "anatomy": anatomyRecord}
            pglMessages.message(f"{len(records)} ROIs in session.mri.rois.{self.group} (surface vertices): " + ", ".join(f"{name} ({count:,})" for name, count in vertexCounts.items()))
            if anatomySession is not session and not session.mri.getAnatomyAlignment():
                pglMessages.warning("This session is not aligned to that canonical anatomy, so its scans cannot show these ROIs yet: run pglActionsMRI.mriAlignToCanonical.", level=1)
            return session

        # ==============================================================
        @staticmethod
        def _roiFigure(backdrop, coords, records, path, *, title):
            """The ROIs as colored, half-transparent voxels on sagittal (each hemisphere), coronal and axial slices of the anatomy."""
            import nibabel as nib
            import numpy as np
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
            from matplotlib.patches import Patch

            image = nib.as_closest_canonical(nib.load(str(backdrop)))
            volume = np.asarray(image.dataobj, dtype=np.float32)
            # the ROI voxels on the backdrop's RAS-ordered grid (as_closest_canonical only flips and swaps axes)
            toRAS = np.linalg.inv(image.affine) @ nib.load(str(backdrop)).affine
            labels = np.zeros(volume.shape, dtype=np.int16)
            names = list(coords)
            for index, name in enumerate(names, start=1):
                voxels = np.rint(coords[name] @ toRAS[:3, :3].T + toRAS[:3, 3]).astype(int)
                labels[tuple(voxels.T)] = index
            colors = np.vstack([[0, 0, 0]] + [records[name]["color"] for name in names])
            inside = np.argwhere(labels > 0)
            center = inside.mean(axis=0).round().astype(int)
            vmax = float(np.percentile(volume[volume > 0], 99.5)) if (volume > 0).any() else 1.0
            figure = Figure(figsize=(12, 8.6))
            FigureCanvasAgg(figure)
            # the slices go through V1 of each hemisphere (the calcarine, with V2 and V3 beside it), else through all the ROIs
            def middle(name):
                return np.argwhere(labels == names.index(name) + 1).mean(axis=0).round().astype(int) if name in names else center
            leftCenter, rightCenter = middle("lV1"), middle("rV1")
            both = ((leftCenter + rightCenter) / 2).round().astype(int)
            views = [("Sagittal, left", 0, int(leftCenter[0])), ("Sagittal, right", 0, int(rightCenter[0])), ("Coronal", 1, int(both[1])), ("Axial", 2, int(both[2]))]
            for index, (viewName, axis, position) in enumerate(views):
                position = int(np.clip(position, 0, volume.shape[axis] - 1))
                plane, planeLabels = np.take(volume, position, axis=axis).T, np.take(labels, position, axis=axis).T
                ax = figure.add_axes([(index % 2) * 0.5, 0.52 - (index // 2) * 0.47 + 0.02, 0.49, 0.42])
                ax.imshow(plane, cmap="gray", vmin=0, vmax=vmax, origin="lower", interpolation="nearest")
                overlay = np.zeros(planeLabels.shape + (4,))
                overlay[..., :3] = colors[planeLabels]
                overlay[..., 3] = (planeLabels > 0) * 0.55
                ax.imshow(overlay, origin="lower", interpolation="nearest")
                ax.set_axis_off()
                ax.text(0.01, 0.98, f"{viewName} (slice {position})", transform=ax.transAxes, color="white", fontsize=9, va="top", bbox={"facecolor": "black", "alpha": 0.6, "edgecolor": "none", "pad": 1.5})
            areas = {}
            for name in names: areas.setdefault(records[name]["area"], records[name]["color"])
            figure.legend(handles=[Patch(facecolor=color, label=area) for area, color in areas.items()], loc="lower center", ncol=len(areas), frameon=False, labelcolor="white", fontsize=9)
            figure.suptitle(title, fontsize=11, color="white", y=0.995)
            figure.savefig(str(path), dpi=130, facecolor="black")

        # ==============================================================
        def _afterSuccess(self, session):
            pglMessages.message(f"The ROIs are in session.mri.rois.{self.group}. Save the session with session.saveSession().")
            if self._productID is None: return
            product = session.getProduct(productID=self._productID)
            if product is not None: product.display()

        ################################################################
        # Its volume maps as overlays
        ################################################################
        # the volume maps neuropythy keeps (volumeExport) that viewers draw over scans: file: (name, colorbar label, colormap, range, cutoff)
        OVERLAY_MAPS = {
            "mri/benson14_angle.mgz": ("polar angle", "Polar angle\n(degrees from upper vertical)", "jet", [0, 180], 0.001),
            "mri/benson14_eccen.mgz": ("eccentricity", "Eccentricity\n(degrees of visual angle)", "jet", [0, 20], 0.001),
            "mri/benson14_sigma.mgz": ("pRF size", "pRF size\n(degrees of visual angle)", "viridis", None, 0.001),
            "mri/benson14_varea.mgz": ("visual area", "Visual area (atlas number)", "tab20", [0, 20], 0.5),
        }

        # ==============================================================
        @classmethod
        def overlays(cls, record):
            """The overlays of a Benson atlas product registered before it declared them (pglDerivedProduct.declareOverlays):
            neuropythy's volume maps it kept, on the voxels of the canonical anatomy's orig.mgz (overlay2orig, the identity), as
            the action now registers them (registerOverlay)."""
            import numpy as np

            metadata = record.get("metadata") or {}
            anatomy = ((metadata.get("anatomy") or {}).get("productIDs") or {}).get("anatomy")
            if metadata.get("operation") != "roiAtlas" or anatomy is None: return []
            transform = {"name": "overlay2orig", "matrix": np.eye(4).tolist(), "anatomyProductID": anatomy}
            return [{"role": role, "name": name, "label": label, "colormap": colormap, "range": limits, "cutoff": cutoff, "transform": transform}
                    for role, (name, label, colormap, limits, cutoff) in cls.OVERLAY_MAPS.items() if role in (record.get("artifacts") or {})]

        ################################################################
        # Open the ROIs in Freeview
        ################################################################
        @classmethod
        def productViewers(cls, product):
            """Benson atlas products open in Freeview (pglDerivedProduct.viewers) when they kept the volume maps."""
            return ["Freeview"] if product.kind == "rois" and "mri/benson14_varea.mgz" in product.listArtifacts() else []

        # ==============================================================
        @classmethod
        def openProduct(cls, product, viewer, *, session, cacheDirectory=None):
            """Open the visual areas (mri/benson14_varea.mgz, colored as the ROIs) over the canonical anatomy's T1 in Freeview."""
            from .pglExternalTools import pglFreeSurfer, pglNeuropythy

            if viewer != "Freeview": raise ValueError(f"{viewer!r} is not a viewer of ROI products.")
            metadata = product.metadata
            anatomyRecord = metadata["anatomy"]
            anatomySession = session
            if anatomyRecord.get("sessionID") is not None:
                from .pglMRI import pglMRI
                anatomySession = pglMRI._loadReferencedSession(anatomyRecord, "with the canonical anatomy")
            anatomy = anatomySession.getProduct(productID=anatomyRecord["productIDs"]["anatomy"])
            backdrop = anatomy.getFile("mri/T1.mgz" if "mri/T1.mgz" in anatomy.listArtifacts() else "mri/orig.mgz", cacheDirectory=cacheDirectory)
            areas = product.getFile("mri/benson14_varea.mgz", cacheDirectory=cacheDirectory)
            if backdrop is None or areas is None: raise ValueError("the anatomy or the visual area map could not be retrieved.")
            # a lookup table of the areas in the ROIs' colors, beside the map
            colors = {}
            for record in metadata["rois"].values(): colors.setdefault(record["area"], record["color"])
            lut = areas.parent / "benson14_varea_lut.txt"
            lut.write_text("0 Unknown 0 0 0 0\n" + "".join(f"{number} {area} {' '.join(str(int(round(255 * value))) for value in colors.get(area, (1, 1, 1)))} 0\n"
                                                           for number, area in pglNeuropythy.bensonAreas.items()))
            pglMessages.message(f"Opening {product.name} in Freeview")
            return pglFreeSurfer().freeview([backdrop, (areas, f"colormap=lut:lut={lut}:opacity=0.55")], viewport="sagittal")

    _actionHeader_models = "Models"

    ############################
    # GLMsingle
    ############################
    class GLMsingle(pglAction):
        """Fit GLMsingle models and publish beta weights and diagnostics.

        The default Type D fit uses the HRF library, GLMdenoise, and fractional
        ridge. Stimulus duration is read from the selected task segment when it
        is fixed; otherwise, supply stimDur explicitly.

        By default, retain beta weights and fit measures for all models through
        the selected model, plus GLMsingle support files and diagnostic figures.

        With brainMask=True (default), only voxels inside the brain mask are
        fit, which is much faster. Each run's scan uses its mask from the most
        recent brain-mask product covering that scan (pglActionsMRI.mriBrainMaskAFNI);
        voxels inside any run's mask are fit. Results keep the full voxel grid,
        with NaN (or -1 for HRF indices) outside the mask. Without a mask for
        every run, the full volume is fit and a warning recommends the mask action.

        Running again with the same outputName replaces the earlier analysis
        (replaceExisting=True, default). History keeps the earlier record, but
        its matrices and support files are released after the new fit
        succeeds, so they are left out of later saves and can no longer be
        loaded. product.print(verbose=True) shows which product supersedes
        which. replaceExisting=False refuses to run when the name is taken.

        R² figures show every slice of the on-off R² and of each computed
        model's R² in a hot colormap over the mean image. The on-off cutoff is
        GLMsingle's own brain R² threshold; other cutoffs are the tail threshold
        of each map's distribution (GLMsingle's findtailthreshold).
        """
        EXTERNAL_TOOLS = ("glmsingle",)

        scanIndices = List(Int(min=0), default_value=None, allow_none=True, textList=True, help="Ordered matched MRI scan indices; None uses all saved matches.")
        taskName = Unicode(default_value=None, allow_none=True, help="Task selection; None uses the run's main task.")
        segmentNum = Int(default_value=0, min=0, allow_none=True, help="Zero-based onset segment; None selects trial START.")
        stimDur = Float(default_value=None, allow_none=True, help="Stimulus duration in seconds; None uses the selected task segment's fixed length.")
        model = Enum(["A", "B", "C", "D"], default_value="D", help="Highest GLMsingle model to run; Type D is the default.")
        glmOptions = Dict(default_value={}, help="Additional GLMsingle options; model flags and output routing are action-managed.")
        brainMask = Bool(True, help="Fit only voxels inside each scan's brain mask from mriBrainMaskAFNI. Without a mask, the full volume is fit.")
        retainIntermediateModels = Bool(True, help="Retain earlier models, including the on-off fit, and GLMsingle support files.")
        retainFigures = Bool(True, help="Store GLMsingle diagnostic figures with the analysis product.")
        outputName = Unicode("GLMsingle", help="Name of the GLMsingle analysis product.")
        outputLabel = Unicode("GLMsingle response estimates", help="Readable title of the product, shown in the database viewer's history. outputName stays the name session.getProduct() selects it by.")
        replaceExisting = Bool(True, help="Replace an existing analysis with the same outputName and release its matrices after success. False refuses to run.")
        showFigures = Bool(True, help="Display diagnostic figures after a successful fit.")

        def configure(self, session=None, confirm=True, **kwargs):
            """Configure the analysis and confirm its plan when a session is supplied.

            Pass confirm=False for scripted runs. Confirmation requires session
            data so the displayed run count and stimulus duration are accurate.
            """
            from .pglPipeline import pglActionStatus

            self.status = pglActionStatus.INITIALIZED
            if type(confirm) is not bool:
                raise TypeError("confirm must be Boolean.")
            self.configureTraits(**kwargs)

            # Check an existing product name now rather than after earlier queued steps run.
            if session is not None:
                existing = self._existingProduct(session)
                if existing is not None and (not self.replaceExisting or existing.get("kind") != "GLMsingleAnalysis"):
                    reason = " that is not a GLMsingle analysis" if existing.get("kind") != "GLMsingleAnalysis" else ", and replaceExisting=False"
                    pglMessages.warning(f"This session already has a product named {self.outputName!r}{reason}. Configure GLMsingle with a different outputName, for example outputName=\"{self.outputName}2\".")
                    return False
                if existing is not None:
                    pglMessages.message(f"This fit will replace the existing GLMsingle analysis {self.outputName!r}. Its matrices are released after the new fit succeeds.")

            if not confirm:
                # Scripted recipes may depend on products from earlier steps.
                # The runner prepares inputs from the session at execution time.
                super().configure(session=session)
                return self.isConfigured()

            # Without a session there is no plan to confirm, for example when
            # the action is constructed with arguments. Configure settings only;
            # the plan is confirmed when configured with session=....
            if session is None:
                super().configure()
                return self.isConfigured()

            prepared = self._prepareInputs(
                session,
                scanIndices=self.scanIndices,
                taskName=self.taskName,
                segmentNum=self.segmentNum,
                stimDur=self.stimDur,
            )
            try:
                # A brain-mask step queued before this one makes the mask at run time.
                pipeline = getattr(session, "_configuredPipeline", None)
                prepared["voxelMaskQueued"] = self.brainMask and any(isinstance(action, pglActionsMRI.mriBrainMaskAFNI) for action in (pipeline.actions if pipeline is not None else []))
                prepared["voxelMask"] = None if prepared["voxelMaskQueued"] else self._resolveBrainMask(session, prepared)
                prepared["replacesExisting"] = self._existingProduct(session) is not None
                from .pglDialog import pglDialogs

                if not pglDialogs.confirm(
                    "Run GLMsingle with these inputs?",
                    title="Confirm GLMsingle analysis",
                    details=self._planText(prepared),
                    confirmButtonText="Run analysis",
                ):
                    pglMessages.message("GLMsingle configuration cancelled; no analysis was started.")
                    return False
            finally:
                for matrix in prepared["matrices"]:
                    matrix.close()

            super().configure(session=session)
            return self.isConfigured()

        def _planText(self, prepared):
            """Describe the fit in concise, user-facing language."""
            modelDescriptions = {
                "A": "Estimate the overall response to stimulus onsets.",
                "B": "Estimate a response for each presentation and select an HRF.",
                "C": "Estimate presentation responses while reducing shared noise.",
                "D": "Estimate presentation responses while reducing shared noise and adjusting beta weights.",
            }
            taskName = prepared["runs"][0]["taskName"]
            durationDescription = (
                f"{prepared['stimDur']:.3g} seconds from segment "
                f"{self.segmentNum} of the {taskName} task"
                if prepared["stimDurSource"] == "task"
                else f"{prepared['stimDur']:.3g} seconds, supplied explicitly"
            )
            voxelMask = prepared.get("voxelMask")
            if prepared.get("voxelMaskQueued"):
                maskDescription = "voxels inside the brain mask from the queued mriBrainMaskAFNI step"
            elif voxelMask is not None:
                maskDescription = f"{voxelMask['record']['nFitVoxels']:,} of {prepared['nVoxels']:,} voxels inside the brain mask"
            else:
                maskDescription = f"all {prepared['nVoxels']:,} voxels (no brain mask)"
            return (
                "Inputs\n"
                f"  MRI runs: {len(prepared['runs'])}\n"
                f"  Task: {taskName}\n"
                f"  Stimulus length: {durationDescription}\n"
                f"  Voxels fit: {maskDescription}\n\n"
                "What GLMsingle will do\n"
                f"  Model {self.model}: {modelDescriptions[self.model]}\n"
                "  Fitting may take a long time.\n\n"
                "Outputs\n"
                "  Beta weights and fit measures\n"
                + (f"  Replaces the existing {self.outputName!r} analysis; its matrices are released after success\n" if prepared.get("replacesExisting") else "")
                + f"  Retain intermediate models and support files: {self.retainIntermediateModels}\n"
                f"  Retain diagnostic figures: {self.retainFigures}\n"
                "  The source MRI images are not changed"
            )
        
        @operationProgress("GLMsingle analysis")
        def _run(self, session):
            """Prepare inputs, fit the selected model, then publish its results."""
            progress = currentProgress()
            prepared = None
            fitted = None
            self._validateExecution(session)
            params = self._modelParams()
            try:
                pglMessages.printHeader("GLMsingle analysis")
                pglMessages.print(f"Model        : {self.model}")
                pglMessages.print(f"Output       : {self.outputName}")
                pglMessages.print(f"Intermediates: {'retained' if self.retainIntermediateModels else 'not retained'}")
                pglMessages.printHeader(fillChar="-")

                prepared = progressCall(
                    progress, 0.0, 0.1,
                    "Preparing GLMsingle designs and input provenance",
                    self._prepareInputs,
                    session,
                    scanIndices=self.scanIndices,
                    taskName=self.taskName,
                    segmentNum=self.segmentNum,
                    stimDur=self.stimDur,
                )
                prepared["voxelMask"] = self._resolveBrainMask(session, prepared)

                fitted = progressCall(
                    progress, 0.1, 0.8,
                    "Loading and fitting GLMsingle",
                    self._fitPreparedInputs,
                    prepared,
                    params=params,
                    session=session,
                    modelType=self.model,
                    retainIntermediateModels=self.retainIntermediateModels,
                )

                retainRoles = self._defaultRetainRoles(fitted["matrices"])
                if self.retainIntermediateModels:
                    retainRoles = list(fitted["matrices"])

                progressCall(
                    progress, 0.8, 1.0,
                    "Storing and registering GLMsingle analysis",
                    self._publishResults,
                    session,
                    prepared,
                    fitted,
                    outputName=self.outputName,
                    retainRoles=retainRoles,
                    retainIntermediateModels=self.retainIntermediateModels,
                )

                pglMessages.printHeader(fillChar="-")
                pglMessages.print("GLMsingle analysis complete")
                pglMessages.printHeader("GLMsingle analysis", fillChar="=")
                return session

            finally:
                # Published outputs were independently reopened from Zarr.
                # Close only the temporary conversion wrappers and input views.
                if fitted is not None:
                    for matrix in fitted["matrices"].values():
                        matrix.close()
                if prepared is not None:
                    for matrix in prepared["matrices"]:
                        matrix.close()

        def _validateExecution(self, session):
            """Check session ownership, action execution, options, and output names."""
            import inspect

            from .pglExternalTools import getExecutionRecorder
            from .pglSession import pglSession

            if not isinstance(session, pglSession) or session.mri is None:
                raise ValueError("GLMsingle requires a session with MRI data.")
            if session.mri._getSession() is not session:
                raise ValueError("MRI collection is not bound to this session.")
            if session._failedActionIDs or session.mri._failedActionIDs:
                raise ValueError("Cannot fit a working object with unresolved action failures.")

            recorder = getExecutionRecorder()
            if (
                not getattr(self, "_executionInProgress", False)
                or recorder is None
                or not self.actionHistory
                or recorder.actionID != self.actionHistory[-1].actionID
            ):
                raise RuntimeError("Run GLMsingle through the ordinary action runner, not by calling _run() directly.")
            if not self.outputName.strip() or any(character in self.outputName for character in ("\x00", "\n", "\r")):
                raise ValueError("outputName must be nonblank without NUL or newlines.")
            # An existing analysis of this name is replaced unless replaceExisting=False.
            existing = self._existingProduct(session)
            self._replacedProductID = None
            if existing is not None:
                if existing.get("kind") != "GLMsingleAnalysis":
                    raise ValueError(f"Product {self.outputName!r} already exists and is not a GLMsingle analysis. Choose a different outputName.")
                if not self.replaceExisting:
                    raise ValueError(f"Product {self.outputName!r} already exists. Choose a different outputName, or set replaceExisting=True.")
                self._replacedProductID = existing["productID"]
            if any(record["name"] == self.outputName for record in recorder.exportProducts()):
                raise ValueError("This execution already registered the requested outputName.")

            reservedOptions = {
                "wantlibrary", "wantglmdenoise", "wantfracridge", "wantlss",
                "wantfileoutputs", "wantmemoryoutputs", "wanthdf5",
            }
            conflicts = reservedOptions.intersection(self.glmOptions)
            if conflicts:
                raise ValueError(f"These GLMsingle options are managed by the action: {sorted(conflicts)}.")
            if any(not isinstance(name, str) for name in self.glmOptions):
                raise TypeError("GLMsingle option names must be strings.")

            from .pglExternalTools import pglGLMsingle

            try:
                from glmsingle.glmsingle import GLM_single
                inspect.signature(GLM_single).bind(params={})
                inspect.signature(GLM_single.fit).bind(
                    None, [], [], stimdur=1.0, tr=1.0, outputdir=None, figuredir=None,
                )
            except Exception as error:
                status = "Not installed" if isinstance(error, ModuleNotFoundError) and error.name == "glmsingle" else "Not verified"
                raise pglGLMsingle._setupError(
                    status, f"{error}. After a successful repair, restart the notebook kernel.",
                    commands=("pglGLMsingle.validate(timeout=120, repair=True)",),
                ) from error

        # ================================================================
        def _existingProduct(self, session):
            """Return the current committed product named outputName, or None."""
            from .pglPipeline import pglActionStatus

            return next((
                record for entry in reversed(session.actionHistory)
                if entry.actionStatus == pglActionStatus.SUCCESS
                for record in entry.actionProducts
                if record.get("name") == self.outputName and record.get("recordStatus") == "committed"
            ), None)

        # ================================================================
        @staticmethod
        def _memoryOutputs(model, retainIntermediateModels):
            modelIndex = "ABCD".index(model)
            return [int(index == modelIndex or (retainIntermediateModels and index < modelIndex)) for index in range(4)]

        # ================================================================
        def _modelParams(self):
            """Build explicit model and output settings for GLMsingle."""
            from copy import deepcopy

            modelFlags = {
                "A": {"wantlibrary": 0, "wantglmdenoise": 0, "wantfracridge": 0},
                "B": {"wantlibrary": 1, "wantglmdenoise": 0, "wantfracridge": 0},
                "C": {"wantlibrary": 1, "wantglmdenoise": 1, "wantfracridge": 0},
                "D": {"wantlibrary": 1, "wantglmdenoise": 1, "wantfracridge": 1},
            }
            params = deepcopy(self.glmOptions)
            params.update(modelFlags[self.model])
            params.update({
                "wantlss": 0,
                "wantfileoutputs": [0, 0, 0, 0],
                "wantmemoryoutputs": self._memoryOutputs(self.model, self.retainIntermediateModels),
                "wanthdf5": 0,
            })
            params.setdefault("seed", 1)
            return params

        # the maps of each model it can keep that viewers draw over scans: field: (name, colorbar label, colormap, range)
        OVERLAY_FIELDS = {
            "R2": ("R²", "Variance explained\n(R², %)", "hot", [0, 100]),
            "onoffR2": ("on-off R²", "On-off variance explained\n(R², %)", "hot", [0, 100]),
            "R2run": ("R² by run", "Variance explained\n(R², %)", "hot", [0, 100]),
            "HRFindex": ("HRF index", "HRF library index (number)", "jet", None),
            "HRFindexrun": ("HRF index by run", "HRF library index (number)", "jet", None),
            "meanvol": ("mean volume", "Mean signal (scanner units)", "gray", None),
            "FRACvalue": ("ridge fraction", "Ridge regression fraction\n(0-1)", "viridis", [0, 1]),
        }

        # ==============================================================
        @classmethod
        def _overlayFields(cls, declarations):
            """(role, name, label, colormap, range) of each kept map (matrix declarations) that is an overlay (OVERLAY_FIELDS)."""
            for item in declarations:
                model, _, field = str(item.get("role", "")).partition(".")
                if field in cls.OVERLAY_FIELDS and model.startswith("type") and list(item.get("dimensions", []))[:1] == ["voxel"]:
                    name, label, colormap, limits = cls.OVERLAY_FIELDS[field]
                    yield item["role"], f"Type {model[4:].upper()} {name}", label, colormap, limits

        # ==============================================================
        def _registerOverlays(self, session, prepared, declarations):
            """Declare the fit's maps as overlays (registerOverlay), on the voxels of the scan of its first run. GLMsingle fits voxel
            by voxel across its runs, so they are on one grid (run alignment puts the runs of one prescription on their reference's
            voxels); the other runs' scans are its inputs (metadata's inputs). When the runs' scans are not on one grid (qforms that
            differ), the maps are not offered, as which grid the voxels are on is not recorded."""
            import numpy as np

            runs = prepared["runs"]
            qforms = [run.get("qformMM") for run in runs]
            if all(qform is not None for qform in qforms) and any(not np.allclose(qform, qforms[0], atol=1e-3, rtol=0) for qform in qforms):
                pglMessages.warning("The fitted runs' scans have different voxel grids (qforms), so the fit's maps are not offered as overlays. Align the runs onto one grid and fit again to see them.", level=1)
                return
            for role, name, label, colormap, limits in self._overlayFields(declarations):
                self.registerOverlay(role, session=session, scan=runs[0]["scanIndex"], shape=runs[0]["spatialShape"], name=name, label=label, colormap=colormap, range=limits)

        # ==============================================================
        @classmethod
        def overlays(cls, record):
            """The overlays of a GLMsingle fit registered before fits declared them (pglDerivedProduct.declareOverlays): each kept map
            of each model (OVERLAY_FIELDS), on the voxels of the scan of its first run (_registerOverlays), the first of its inputs."""
            import numpy as np

            metadata = record.get("metadata") or {}
            inputs = metadata.get("inputs") or []
            if not inputs or not isinstance(inputs[0], dict) or not inputs[0].get("scanUUID"): return []
            transform = {"name": "overlay2scan", "matrix": np.eye(4).tolist(), "scanIndex": None, "scanUUID": inputs[0]["scanUUID"]}
            return [{"role": role, "name": name, "label": label, "colormap": colormap, "range": limits, "transform": transform}
                    for role, name, label, colormap, limits in cls._overlayFields(metadata.get("matrices", []))]

        # ==============================================================
        def _defaultRetainRoles(self, matrices):
            """Return beta weights and compact fit measures for the selected model."""
            roleSets = {
                "A": ["typea.betasmd", "typea.onoffR2", "typea.meanvol"],
                "B": ["typeb.betasmd", "typeb.R2", "typeb.R2run", "typeb.meanvol", "typeb.HRFindex", "typeb.HRFindexrun"],
                "C": ["typec.betasmd", "typec.R2", "typec.R2run", "typec.meanvol", "typec.HRFindex", "typec.HRFindexrun"],
                "D": ["typed.betasmd", "typed.R2", "typed.R2run", "typed.meanvol", "typed.HRFindex", "typed.HRFindexrun", "typed.FRACvalue"],
            }
            roles = roleSets[self.model]
            missing = set(roles) - set(matrices)
            if missing:
                raise ValueError(f"GLMsingle did not return required {self.model} outputs: {sorted(missing)}.")
            return roles

        def _resolveStimDuration(self, run, info, segmentNum, stimDur):
            """Use an explicit duration or the selected task's fixed segment length."""
            import math
            from numbers import Real

            import numpy as np

            def validDuration(value):
                return (
                    not isinstance(value, (bool, np.bool_))
                    and isinstance(value, Real)
                    and math.isfinite(float(value))
                    and value > 0
                )

            if stimDur is not None:
                if not validDuration(stimDur):
                    raise ValueError("stimDur must be positive and finite.")
                return float(stimDur), "explicit"
            if segmentNum is None:
                raise ValueError("Set stimDur when segmentNum=None selects trial START.")

            from .pglExperiment import pglTask

            taskMatches = [
                task for task in run.tasks
                if task.settings.taskName == info.taskName
                and task.settings.taskSaveName == info.taskSaveName
            ]
            if len(taskMatches) != 1:
                raise ValueError("Could not uniquely identify the task settings for stimulus duration.")

            task = taskMatches[0]
            modifyTrialSegments = getattr(task, "modifyTrialSegments", None)
            if (
                modifyTrialSegments is not None
                and getattr(modifyTrialSegments, "__func__", modifyTrialSegments) is not pglTask.modifyTrialSegments
            ):
                raise ValueError(
                    f"Task {info.taskName!r} changes segment lengths per trial; "
                    "supply stimDur explicitly."
                )

            settings = task.settings
            if (
                segmentNum >= settings.nSegments
                or segmentNum >= len(settings.seglen)
                or segmentNum >= len(settings.segmin)
                or segmentNum >= len(settings.segmax)
            ):
                raise ValueError(f"Task {info.taskName!r} has no configured segment {segmentNum}.")

            duration = settings.seglen[segmentNum]
            minimum = settings.segmin[segmentNum]
            maximum = settings.segmax[segmentNum]
            if not validDuration(duration) or not validDuration(minimum) or not validDuration(maximum):
                raise ValueError(
                    f"Task segment {segmentNum} does not have a finite positive duration; "
                    "supply stimDur explicitly."
                )
            if not np.isclose(minimum, maximum, rtol=0, atol=1e-9):
                raise ValueError(
                    f"Task segment {segmentNum} has a variable duration; supply stimDur explicitly."
                )
            if not np.isclose(duration, minimum, rtol=0, atol=1e-9):
                raise ValueError(f"Task segment {segmentNum} has inconsistent configured durations.")
            return float(duration), "task"

        def _prepareInputs(self, session, *, scanIndices=None, taskName=None, segmentNum=0, stimDur=None):
            """Prepare shared-condition designs and lazy MRI input matrices.

            Uses existing scan/run matches and established volume correspondence.
            Does not infer alignment, fit models, compute MRI arrays, or write files.

            scanIndices:
                Optional ordered list/tuple of matched MRI scan indices.
                None preserves saved correspondence order.

            segmentNum:
                Zero-based onset segment. None selects trial START.

            stimDur:
                Positive duration in seconds, or None to use the selected task
                segment's fixed duration. It need not be a multiple of TR.

            Conditions:
                Exact recorded source-image identity defines shared columns:
                filesystemPrefix, filename, datasetPath, imageAxis, imageIndex.
                Requires complete source-image provenance; no name/ID fallback.
                Assumes the referenced source dataset was unchanged between runs.
                Conditions absent from a run retain zero columns.

            Beta ordering:
                Selected run order, then onset-volume order within each run.
                Every presentation receives an explicit betaIndex.

            Missing presentations, unmapped volumes, duplicate trial indices,
            inconsistent identities, and onset collisions raise rather than
            silently changing the design.

            Returns a runtime dictionary containing:
                design, matrices, conditions, trials, runs,
                stimDur, tr, nVoxels, nTrials, conditionIdentityMethod.

            Returned matrices are lazy analysis views. The caller must keep
            their source session available and close the views when finished.
            """
            from copy import deepcopy
            from numbers import Integral, Real

            import numpy as np

            if session.mri is None:
                raise ValueError("GLMsingle requires an MRI collection.")

            def validIndex(value):
                return not isinstance(value, (bool, np.bool_)) and isinstance(value, Integral) and value >= 0

            def finiteNumber(value):
                return not isinstance(value, (bool, np.bool_)) and isinstance(value, Real) and np.isfinite(value)

            matches = list(session.getScanRunMatches())
            if not matches:
                raise ValueError("No scan/run matches are configured.")

            byScan = {}
            usedRuns = set()

            for scanIndex, runIndex in matches:
                if (
                    not validIndex(scanIndex) or scanIndex >= len(session.mri.scans)
                    or not validIndex(runIndex) or runIndex >= len(session.runs)
                ):
                    raise ValueError("Invalid scan/run correspondence indices.")

                scanIndex, runIndex = int(scanIndex), int(runIndex)
                if scanIndex in byScan or runIndex in usedRuns:
                    raise ValueError("Scan/run correspondence contains repeated endpoints.")

                byScan[scanIndex] = runIndex
                usedRuns.add(runIndex)

            if scanIndices is None:
                selectedScans = list(byScan)
            else:
                if not isinstance(scanIndices, (list, tuple)) or not scanIndices:
                    raise ValueError("scanIndices must be a nonempty list/tuple or None.")
                if any(not validIndex(index) for index in scanIndices):
                    raise ValueError("scanIndices must contain nonnegative integer indices.")

                selectedScans = [int(index) for index in scanIndices]
                if len(set(selectedScans)) != len(selectedScans):
                    raise ValueError("scanIndices must not contain duplicates.")
                if any(index not in byScan for index in selectedScans):
                    raise ValueError("Every selected scan must have a saved behavioral match.")

            matrices, runRecords, conditions, allTrials = [], [], [], []
            conditionColumns, stimulusSources = {}, {}
            trialsByRun = []
            commonTR, commonShape, nVoxels = None, None, None
            resolvedStimDur, stimDurSource = None, None
            identityFields = ("filesystemPrefix", "filename", "datasetPath", "imageAxis", "imageIndex")

            try:
                for fitRunIndex, scanIndex in enumerate(selectedScans):
                    runIndex = byScan[scanIndex]
                    scan = session.mri.scans[scanIndex]
                    run = session.runs[runIndex]

                    info = run.getTrialsInfo(
                        taskName=taskName,
                        segmentNum=segmentNum,
                        includeBlank=False,
                    )
                    if info is None:
                        raise ValueError(f"Run {runIndex}: trial information could not be selected.")
                    if info.groupBy != "stimulus":
                        raise ValueError("GLMsingle preparation currently requires stimulus grouping.")
                    runStimDur, runStimDurSource = self._resolveStimDuration(
                        run, info, segmentNum, stimDur,
                    )
                    if resolvedStimDur is None:
                        resolvedStimDur = runStimDur
                        stimDurSource = runStimDurSource
                    elif not np.isclose(runStimDur, resolvedStimDur, rtol=0, atol=1e-9):
                        raise ValueError("Selected runs have different stimulus durations.")

                    # Blank exclusion is intentional. Other omissions must not
                    # silently turn missing presentations into baseline periods.
                    for reason, indices in info.omittedTrialNums.items():
                        if reason != "blankStimulus" and len(indices):
                            raise ValueError(f"Run {runIndex}: omitted presentations ({reason}): {indices}")

                    groupedFieldNames = (
                        "stimulusIds",
                        "groupNames",
                        "trialNums",
                        "volumes",
                        "onsetTimestamps",
                        "startTimes",
                        "sourceInfo",
                        "imageIndices",
                    )
                    for fieldName in groupedFieldNames:
                        values = getattr(info, fieldName, None)
                        if values is None or not hasattr(values, "__len__") or len(values) != info.nGroups:
                            raise ValueError(f"Run {runIndex}: inconsistent grouped field {fieldName}.")

                    matrix = session.mri.getDataMatrix(scanNum=scanIndex)
                    if matrix is None:
                        raise ValueError(f"Scan {scanIndex}: current MRI data is unavailable.")
                    matrices.append(matrix)

                    data = matrix.requireData()
                    if tuple(data.dims) != ("voxel", "volume"):
                        raise ValueError("MRI data must have dimensions (voxel, volume).")
                    if data.shape[0] <= 0 or data.shape[1] <= 0:
                        raise ValueError("MRI data must have nonempty voxel and volume axes.")

                    mriMetadata = data.attrs["pglMRI"]
                    if mriMetadata["scanUUID"] != scan.uuid:
                        raise ValueError("Selected matrix identifies another acquisition.")

                    tr = mriMetadata["trSeconds"]
                    if not finiteNumber(tr) or tr <= 0:
                        raise ValueError(f"Scan {scanIndex}: a positive header-derived TR is required.")

                    shape = list(mriMetadata["spatialShape"])
                    if (
                        len(shape) != 3
                        or any(not validIndex(size) or size == 0 for size in shape)
                        or int(np.prod(shape)) != data.shape[0]
                    ):
                        raise ValueError("MRI spatial shape disagrees with the voxel dimension.")

                    # Structural checks only; anatomical correspondence is an
                    # upstream processing responsibility.
                    if commonTR is None:
                        commonTR = float(tr)
                        commonShape = shape
                        nVoxels = int(data.shape[0])
                    elif (
                        not np.isclose(tr, commonTR, rtol=0, atol=1e-6)
                        or shape != commonShape
                        or data.shape[0] != nVoxels
                    ):
                        raise ValueError("Selected runs require matching TR, voxel count, and spatial shape.")

                    volumeIndices = list(mriMetadata["volumeIndices"])
                    if (
                        len(volumeIndices) != data.shape[1]
                        or any(not validIndex(index) for index in volumeIndices)
                        or len(set(volumeIndices)) != len(volumeIndices)
                    ):
                        raise ValueError("Selected MRI data has invalid original-volume indices.")

                    volumeIndices = [int(index) for index in volumeIndices]
                    if any(right != left + 1 for left, right in zip(volumeIndices, volumeIndices[1:])):
                        raise ValueError("GLMsingle requires consecutive, ordered MRI volumes.")

                    # Behavioral trigger index k is acquisition volume k + the
                    # number of leading volumes removed with their triggers
                    # (mriRemoveSteadyStateVolumes). Map them to data rows.
                    volumeRows = {original: row for row, original in enumerate(volumeIndices)}
                    triggerOffset = run.getDiscardedVolumeCount()
                    firstTrigger = next((event.timestamp for event in run.data.events if event.type == "volumeTrigger"), None) if triggerOffset else None
                    rows = []
                    seenTrials, seenStimulusIDs = set(), set()

                    for groupIndex in range(info.nGroups):
                        trialNums = info.trialNums[groupIndex]
                        volumes = info.volumes[groupIndex]
                        timestamps = info.onsetTimestamps[groupIndex]
                        startTimes = info.startTimes[groupIndex]

                        if any(len(values) != len(trialNums) for values in (volumes, timestamps, startTimes)):
                            raise ValueError("Grouped onset/trial fields have inconsistent lengths.")
                        if len(trialNums) == 0: continue

                        label = f"Run {runIndex}, group {groupIndex}"
                        stimulusID = info.stimulusIds[groupIndex]
                        if not isinstance(stimulusID, str) or not stimulusID.strip():
                            raise ValueError(f"{label}: every presented stimulus needs a stimulusId.")
                        if stimulusID in seenStimulusIDs:
                            raise ValueError(f"Run {runIndex}: multiple groups share stimulusId {stimulusID!r}.")
                        seenStimulusIDs.add(stimulusID)

                        sourceInfo = info.sourceInfo[groupIndex]
                        if not isinstance(sourceInfo, dict):
                            raise ValueError(f"{label}: sourceInfo must be a dictionary.")

                        missingFields = [field for field in identityFields if field not in sourceInfo]
                        if missingFields:
                            raise ValueError(f"{label}: missing source-image identity fields {missingFields}.")

                        prefix = sourceInfo["filesystemPrefix"]
                        filename = sourceInfo["filename"]
                        datasetPath = sourceInfo["datasetPath"]
                        imageAxis = sourceInfo["imageAxis"]
                        imageIndex = sourceInfo["imageIndex"]
                        reportedIndex = info.imageIndices[groupIndex]

                        if not isinstance(prefix, str):
                            raise ValueError(f"{label}: filesystemPrefix must be a string.")
                        if not isinstance(filename, str) or not filename.strip():
                            raise ValueError(f"{label}: a source filename is required.")
                        if not isinstance(datasetPath, str) or not datasetPath.strip():
                            raise ValueError(f"{label}: a source datasetPath is required.")
                        if not validIndex(imageAxis) or not validIndex(imageIndex):
                            raise ValueError(f"{label}: imageAxis and imageIndex must be nonnegative integers.")
                        if not validIndex(reportedIndex) or int(reportedIndex) != int(imageIndex):
                            raise ValueError(f"{label}: imageIndices disagrees with sourceInfo.imageIndex.")

                        # Match exact recorded source references, not names or local IDs.
                        # No path normalization, source-file reads, or content hashing.
                        sourceKey = (prefix, filename, datasetPath, int(imageAxis), int(imageIndex))
                        identity = dict(zip(identityFields, sourceKey))

                        if stimulusID in stimulusSources and stimulusSources[stimulusID] != sourceKey:
                            raise ValueError(f"{label}: stimulusId {stimulusID!r} identifies multiple source images.")
                        stimulusSources[stimulusID] = sourceKey

                        name = str(info.groupNames[groupIndex])
                        if sourceKey not in conditionColumns:
                            column = len(conditions)
                            conditionColumns[sourceKey] = column
                            conditions.append({
                                "conditionIndex": column,
                                "identity": identity,
                                "name": name,
                                "names": [],
                                "stimulusIDs": [],
                            })
                        column = conditionColumns[sourceKey]
                        condition = conditions[column]

                        # Preserve aliases without treating either names or IDs as keys.
                        if name not in condition["names"]: condition["names"].append(name)
                        if stimulusID not in condition["stimulusIDs"]: condition["stimulusIDs"].append(stimulusID)

                        for trialNum, volume, timestamp, startTime in zip(trialNums, volumes, timestamps, startTimes):
                            if not validIndex(trialNum) or int(trialNum) in seenTrials:
                                raise ValueError("Trial indices must be unique nonnegative integers within a run.")
                            trialNum = int(trialNum)
                            seenTrials.add(trialNum)

                            if not validIndex(volume) or int(volume) + triggerOffset not in volumeRows:
                                raise ValueError(
                                    f"Run {runIndex}, trial {trialNum}: onset volume "
                                    f"{volume!r} is unavailable in the selected MRI data."
                                )
                            if not finiteNumber(timestamp) or not finiteNumber(startTime):
                                raise ValueError("Trial onset times must be finite.")
                            # The nearest kept trigger would misplace an onset inside removed volumes.
                            if firstTrigger is not None and timestamp < firstTrigger - tr / 2:
                                raise ValueError(
                                    f"Run {runIndex}, trial {trialNum}: the onset is {firstTrigger - timestamp:.2f} s before "
                                    f"the first kept volume, inside the {triggerOffset} volume(s) removed by "
                                    "mriRemoveSteadyStateVolumes. Remove fewer volumes, or leave this run out with scanIndices."
                                )

                            originalVolume = int(volume) + triggerOffset
                            rows.append({
                                "fitRunIndex": fitRunIndex,
                                "scanIndex": scanIndex,
                                "runIndex": runIndex,
                                "scanUUID": scan.uuid,
                                "trialNum": trialNum,
                                "groupIndex": groupIndex,
                                "conditionIndex": column,
                                "stimulusID": stimulusID,
                                "stimulusName": name,
                                "sourceInfo": deepcopy(sourceInfo),
                                "imageIndex": int(imageIndex),
                                "volumeRow": volumeRows[originalVolume],
                                "originalVolumeIndex": originalVolume,
                                "onsetTimestamp": float(timestamp),
                                "taskRelativeOnsetSeconds": float(startTime),
                            })

                    if not rows:
                        raise ValueError(f"Run {runIndex}: no nonblank presentations are available.")
                    if len(rows) != info.nTrialsTotal:
                        raise ValueError("Included trial count disagrees with grouped presentations.")

                    # GLMsingle reports trials chronologically, not in the
                    # stimulus inventory/group order returned by getTrialsInfo().
                    rows.sort(key=lambda row: row["volumeRow"])
                    if len({row["volumeRow"] for row in rows}) != len(rows):
                        raise ValueError(f"Run {runIndex}: multiple presentations map to the same volume row.")
                    if any(
                        right["onsetTimestamp"] < left["onsetTimestamp"]
                        for left, right in zip(rows, rows[1:])
                    ):
                        raise ValueError("Recorded onset order disagrees with design-volume order.")

                    for row in rows:
                        row["betaIndex"] = len(allTrials)
                        allTrials.append(row)
                    trialsByRun.append(rows)

                    runRecords.append({
                        "fitRunIndex": fitRunIndex,
                        "scanIndex": scanIndex,
                        "runIndex": runIndex,
                        "scanUUID": scan.uuid,
                        "taskName": info.taskName,
                        "taskSaveName": info.taskSaveName,
                        "segmentNum": info.segmentNum,
                        "direction": info.direction,
                        "nVolumes": int(data.shape[1]),
                        "nTrials": len(rows),
                        "trSeconds": float(tr),
                        "volumeIndices": volumeIndices,
                        "spatialShape": shape,
                        "affine": deepcopy(mriMetadata["affine"]),
                        "spatialUnits": deepcopy(mriMetadata["spatialUnits"]),
                        # the scan's grid in the scanner (pglMRIScan.getTransforms), which an alignment does not change
                        "qformMM": None if scan.getTransforms()["qform"] is None else scan.getTransforms()["qform"].tolist(),
                        "input": deepcopy(matrix.provenance),
                        "omittedTrialNums": deepcopy(info.omittedTrialNums),
                    })

                # Use the union of observed conditions. Conditions absent from
                # an individual run retain all-zero columns in that run.
                designs = []
                for record, rows in zip(runRecords, trialsByRun):
                    design = np.zeros((record["nVolumes"], len(conditions)), dtype=np.float32)
                    for row in rows:
                        design[row["volumeRow"], row["conditionIndex"]] = 1.0
                    designs.append(design)

                # Report the actual prepared inputs, without reading MRI voxel data.
                presentationsByRun = np.stack([
                    design.sum(axis=0).astype(np.int64)
                    for design in designs
                ])
                totalPresentations = presentationsByRun.sum(axis=0)
                runsPerCondition = (presentationsByRun > 0).sum(axis=0)
                repeatCounts, stimulusCounts = np.unique(totalPresentations, return_counts=True)
                repeatSummary = ", ".join(
                    f"{nStimuli} stimuli {nRepeats}x"
                    for nRepeats, nStimuli in zip(repeatCounts, stimulusCounts)
                )
                volumeCounts = [record["nVolumes"] for record in runRecords]
                presentationCounts = [record["nTrials"] for record in runRecords]
                onsetLabel = "trial START" if segmentNum is None else f"segment {segmentNum} (zero-based)"

                pglMessages.message(
                    f"GLMsingle inputs: {len(runRecords)} runs; "
                    f"{len(conditions)} stimuli; {len(allTrials)} presentations "
                    f"({repeatSummary})"
                )
                pglMessages.message(
                    f"Conditions shared across runs: {int((runsPerCondition > 1).sum())}; "
                    f"identity: recorded source image"
                )
                pglMessages.message(
                    f"TR: {commonTR:.6g} s; stimulus duration: {resolvedStimDur:.6g} s; "
                    f"onsets: {onsetLabel}"
                )
                pglMessages.message(
                    f"Voxels per run: {nVoxels}; spatial shape: {tuple(commonShape)}; "
                    f"volumes per run: {volumeCounts}"
                )
                pglMessages.message(f"Presentations per run: {presentationCounts}")

                return {
                    "design": designs,
                    "matrices": matrices,
                    "conditions": conditions,
                    "trials": allTrials,
                    "runs": runRecords,
                    "stimDur": resolvedStimDur,
                    "stimDurSource": stimDurSource,
                    "tr": commonTR,
                    "nVoxels": nVoxels,
                    "nTrials": len(allTrials),
                    "conditionIdentityMethod": "recordedSourceImage",
                }

            except BaseException:
                for matrix in matrices:
                    matrix.close()
                raise
        
        ################################################################
        # Find each run's brain mask and combine them into the voxels to fit
        ################################################################
        def _resolveBrainMask(self, session, prepared):
            """Return the voxels to fit, or None to fit the full volume.

            For each run's scan, uses the most recent committed brain-mask
            product that covers the scan. Voxels inside any run's mask are fit,
            because GLMsingle fits every run on one shared set of voxels.
            Without a mask for every run, warns and returns None.
            """
            import nibabel as nib
            import numpy as np

            from .pglPipeline import pglActionStatus

            if not self.brainMask: return None

            # Most recent first, so a scan takes its newest mask.
            candidates = [
                record for entry in reversed(session.actionHistory)
                if entry.actionStatus == pglActionStatus.SUCCESS
                for record in entry.actionProducts
                if record.get("kind") == "brainMask" and record.get("recordStatus") == "committed"
            ]
            found, missing = [], []
            for run in prepared["runs"]:
                match = next((
                    (record, scanRecord) for record in candidates
                    for scanRecord in record.get("metadata", {}).get("scans", [])
                    if scanRecord.get("scanUUID") == run["scanUUID"]
                ), None)
                if match is None: missing.append(run["scanIndex"])
                else: found.append((run, *match))

            if missing:
                pglMessages.warning(
                    f"No brain mask was found for scan(s) {missing}, so GLMsingle will fit the full volume "
                    f"({prepared['nVoxels']:,} voxels). To fit faster, run pglActionsMRI.mriBrainMaskAFNI first.",
                    level=1,
                )
                return None

            combined = np.zeros(prepared["nVoxels"], dtype=bool)
            scans = []
            for run, record, scanRecord in found:
                # Resolving by exact ID records the dependency inside an action.
                product = pglProductSelector(productID=record["productID"], kind="brainMask").resolve(session)
                if product is None: raise ValueError(f"Brain-mask product {record['name']!r} could not be resolved.")
                if list(scanRecord["spatialShape"]) != list(run["spatialShape"]):
                    raise ValueError(f"Scan {run['scanIndex']}: the brain mask grid {scanRecord['spatialShape']} differs from the data grid {run['spatialShape']}. Run mriBrainMaskAFNI again.")
                path = product.getFile(role=scanRecord["maskRole"])
                if path is None: raise ValueError(f"Scan {run['scanIndex']}: the brain mask file could not be retrieved.")
                values = np.asanyarray(nib.load(str(path)).dataobj)
                if tuple(values.shape) != tuple(run["spatialShape"]):
                    raise ValueError(f"Scan {run['scanIndex']}: the brain mask file has shape {values.shape}, not {tuple(run['spatialShape'])}.")
                mask = values.reshape(-1, order="C") != 0
                combined |= mask
                scans.append({"scanIndex": run["scanIndex"], "scanUUID": run["scanUUID"], "productID": record["productID"], "productName": record["name"], "maskRole": scanRecord["maskRole"], "voxelCount": int(mask.sum())})

            nFit = int(combined.sum())
            if nFit == 0: raise ValueError("The brain masks contain no voxels. Check the mriBrainMaskAFNI product.")
            names = sorted({scan["productName"] for scan in scans})
            pglMessages.message(f"Brain mask {', '.join(names)}: fitting {nFit:,} of {prepared['nVoxels']:,} voxels ({nFit / prepared['nVoxels']:.1%})")
            return {
                "mask": combined,
                "record": {
                    "productIDs": sorted({scan["productID"] for scan in scans}),
                    "scans": scans,
                    "combination": "union across runs",
                    "nFitVoxels": nFit,
                    "nVoxels": prepared["nVoxels"],
                    "outsideMaskValues": {"float": "NaN", "integer": -1},
                },
            }

        def _matrixLabel(self, role):
            """Return a readable label without changing native result keys."""
            labels = {
                "typea.betasmd": "typeA_onoffBetas",
                "typea.onoffR2": "typeA_onoffR2",
                "typea.meanvol": "typeA_meanVolume",
                "typeb.betasmd": "typeB_betas",
                "typeb.R2": "typeB_R2",
                "typeb.R2run": "typeB_R2ByRun",
                "typeb.meanvol": "typeB_meanVolume",
                "typeb.FitHRFR2": "typeB_hrfCandidateR2",
                "typeb.FitHRFR2run": "typeB_hrfCandidateR2ByRun",
                "typeb.HRFindex": "typeB_hrfIndex",
                "typeb.HRFindexrun": "typeB_hrfIndexByRun",
                "typec.betasmd": "typeC_betas",
                "typec.R2": "typeC_R2",
                "typec.R2run": "typeC_R2ByRun",
                "typec.meanvol": "typeC_meanVolume",
                "typec.HRFindex": "typeC_hrfIndex",
                "typec.HRFindexrun": "typeC_hrfIndexByRun",
                "typed.betasmd": "typeD_betas",
                "typed.R2": "typeD_R2",
                "typed.R2run": "typeD_R2ByRun",
                "typed.meanvol": "typeD_meanVolume",
                "typed.HRFindex": "typeD_hrfIndex",
                "typed.HRFindexrun": "typeD_hrfIndexByRun",
                "typed.FRACvalue": "typeD_fraction",
            }
            return labels.get(role, role.replace(".", "_"))

        def _convertResults(self, prepared, results, designInfo, *, model, retainIntermediateModels=False, artifactDirectory=None):
            """Validate result associations and construct unattached analysis matrices.

            Converts standard numeric outputs for any requested model and
            preserves native numerical outputs, including NaN and infinity.

            Validates explicit dimensions and chronological trial/design associations.
            Does not impose numerical fit-quality thresholds or recompute HRF selection.

            Additional fields are preserved in a native file artifact only when
            intermediate model retention is requested.
            They are not silently discarded or passed to Zarr as object arrays.

            Native HRF indices are preserved. The inspected multi-HRF branch of the
            installed implementation uses zero-based indices.

            Does not attach matrices, register products, or replace MRI images.
            The caller owns the returned wrappers and closes them after use.
            """
            from copy import deepcopy
            from pathlib import Path

            import numpy as np
            import xarray as xr

            from .pglData import pglDataMatrix

            nVoxels = prepared["nVoxels"]
            nTrials = prepared["nTrials"]
            nRuns = len(prepared["runs"])
            nConditions = len(prepared["conditions"])
            params = designInfo["params"]

            expectedFlags = {
                "A": (0, 0, 0),
                "B": (1, 0, 0),
                "C": (1, 1, 0),
                "D": (1, 1, 1),
            }[model]
            if (
                params["wantlibrary"] != expectedFlags[0]
                or params["wantglmdenoise"] != expectedFlags[1]
                or params["wantfracridge"] != expectedFlags[2]
                or params.get("wantlss", 0) != 0
            ):
                raise ValueError(f"Saved GLMsingle model flags do not match requested Type {model}.")

            hrfLibrary = np.asarray(params["hrflibrary"])
            if hrfLibrary.ndim != 2 or hrfLibrary.shape[1] < 1:
                raise ValueError("GLMsingle saved an invalid HRF library.")
            nHRFs = hrfLibrary.shape[1]

            if not np.isclose(designInfo["tr"], prepared["tr"], rtol=0, atol=1e-8):
                raise ValueError("Saved GLMsingle TR differs from the prepared TR.")
            if not np.isclose(designInfo["stimdur"], prepared["stimDur"], rtol=0, atol=1e-8):
                raise ValueError("Saved stimulus duration differs from preparation.")

            trials = prepared["trials"]
            if len(trials) != nTrials:
                raise ValueError("Prepared trial count is inconsistent.")
            if [trial["betaIndex"] for trial in trials] != list(range(nTrials)):
                raise ValueError("Prepared beta indices must be contiguous and zero-based.")

            trialOrder = [(trial["fitRunIndex"], trial["volumeRow"]) for trial in trials]
            if trialOrder != sorted(trialOrder) or len(set(trialOrder)) != nTrials:
                raise ValueError("Prepared trial mapping is not uniquely chronological.")
            if any(
                not 0 <= trial["fitRunIndex"] < nRuns
                or not 0 <= trial["conditionIndex"] < nConditions
                for trial in trials
            ):
                raise ValueError("Prepared trial mapping contains invalid run/condition indices.")

            savedDesigns = designInfo["design"]
            singleDesigns = designInfo["designSINGLE"]
            if not (
                len(prepared["runs"]) == len(prepared["design"])
                == len(savedDesigns) == len(singleDesigns) == nRuns
            ):
                raise ValueError("Design/run counts differ from preparation.")

            expectedOrder = np.asarray([trial["conditionIndex"] for trial in trials])
            if not np.array_equal(np.asarray(designInfo["stimorder"]), expectedOrder):
                raise ValueError("GLMsingle stimorder differs from the prepared condition ordering.")

            trialCounts = []
            for fitRunIndex, (record, design, savedDesign, singleDesign) in enumerate(zip(
                prepared["runs"], prepared["design"], savedDesigns, singleDesigns,
            )):
                if record["fitRunIndex"] != fitRunIndex:
                    raise ValueError("Prepared run ordering is inconsistent.")
                if design.shape != (record["nVolumes"], nConditions):
                    raise ValueError("Prepared design shape differs from run metadata.")
                if not np.array_equal(design, savedDesign):
                    raise ValueError(f"Fit run {fitRunIndex}: saved design differs from preparation.")

                runTrials = [trial for trial in trials if trial["fitRunIndex"] == fitRunIndex]
                trialCounts.append(len(runTrials))
                if len(runTrials) != record["nTrials"]:
                    raise ValueError("Prepared run trial count is inconsistent.")

                singleDesign = np.asarray(singleDesign)
                if singleDesign.shape != (record["nVolumes"], nTrials):
                    raise ValueError("Unexpected GLMsingle single-trial design shape.")

                # Verify exact onset/column locations without allocating a second design.
                actualRows, actualColumns = np.nonzero(singleDesign)
                expectedRows = np.asarray([trial["volumeRow"] for trial in runTrials], dtype=int)
                expectedColumns = np.asarray([trial["betaIndex"] for trial in runTrials], dtype=int)

                if (
                    not np.array_equal(actualRows, expectedRows)
                    or not np.array_equal(actualColumns, expectedColumns)
                    or not np.all(singleDesign[actualRows, actualColumns] == 1)
                ):
                    raise ValueError("GLMsingle single-trial columns differ from the prepared beta mapping.")

                for trial in runTrials:
                    if not 0 <= trial["volumeRow"] < design.shape[0]:
                        raise ValueError("Prepared onset row is outside its run.")
                    if design[trial["volumeRow"], trial["conditionIndex"]] != 1:
                        raise ValueError("Prepared trial mapping differs from its onset design.")

            presentationsByRun = np.stack([design.sum(axis=0).astype(np.int64) for design in prepared["design"]])
            for field, expected in (
                ("numtrialrun", trialCounts),
                ("condcounts", presentationsByRun.sum(axis=0)),
                ("condinruns", (presentationsByRun > 0).sum(axis=0)),
            ):
                if not np.array_equal(np.asarray(designInfo[field]), np.asarray(expected)):
                    raise ValueError(f"Saved GLMsingle {field} differs from preparation.")

            modelKey = f"type{model.lower()}"
            if not isinstance(results, dict) or modelKey not in results:
                raise ValueError(f"GLMsingle did not return the requested Type {model} results.")
            if not isinstance(results[modelKey], dict):
                raise TypeError(f"GLMsingle Type {model} results must be a dictionary.")

            # Keep the spatial shape through GLMsingle so it can produce volume
            # figures, then restore the same C-order voxel axis as the input.
            # Masked fits pass voxels by time, which GLMsingle returns as (voxels, 1, 1).
            voxelMask = prepared.get("voxelMask")
            if voxelMask is None:
                spatialShape = tuple(prepared["runs"][0]["spatialShape"])
                nFitVoxels = nVoxels
            else:
                nFitVoxels = voxelMask["record"]["nFitVoxels"]
                spatialShape = (nFitVoxels, 1, 1)
                fitVoxels = np.flatnonzero(voxelMask["mask"])
            specifications = {
                "typea": {
                    "betasmd": ((*spatialShape, 1), ("voxel", "onoff")),
                    "onoffR2": (spatialShape, ("voxel",)),
                    "meanvol": (spatialShape, ("voxel",)),
                },
                "typeb": {
                    "betasmd": ((*spatialShape, nTrials), ("voxel", "trial")),
                    "R2": (spatialShape, ("voxel",)),
                    "R2run": ((*spatialShape, nRuns), ("voxel", "fitRun")),
                    "meanvol": (spatialShape, ("voxel",)),
                    "FitHRFR2": ((*spatialShape, nHRFs), ("voxel", "hrf")),
                    "FitHRFR2run": ((*spatialShape, nRuns, nHRFs), ("voxel", "fitRun", "hrf")),
                    "HRFindex": (spatialShape, ("voxel",)),
                    "HRFindexrun": ((*spatialShape, nRuns), ("voxel", "fitRun")),
                },
                "typec": {
                    "betasmd": ((*spatialShape, nTrials), ("voxel", "trial")),
                    "R2": (spatialShape, ("voxel",)),
                    "R2run": ((*spatialShape, nRuns), ("voxel", "fitRun")),
                    "meanvol": (spatialShape, ("voxel",)),
                    "HRFindex": (spatialShape, ("voxel",)),
                    "HRFindexrun": ((*spatialShape, nRuns), ("voxel", "fitRun")),
                },
                "typed": {
                    "betasmd": ((*spatialShape, nTrials), ("voxel", "trial")),
                    "R2": (spatialShape, ("voxel",)),
                    "R2run": ((*spatialShape, nRuns), ("voxel", "fitRun")),
                    "meanvol": (spatialShape, ("voxel",)),
                    "HRFindex": (spatialShape, ("voxel",)),
                    "HRFindexrun": ((*spatialShape, nRuns), ("voxel", "fitRun")),
                    "FRACvalue": (spatialShape, ("voxel",)),
                },
            }

            additionalOutputs = {}
            for modelName, modelResults in results.items():
                if modelName not in specifications or not isinstance(modelResults, dict):
                    additionalOutputs[modelName] = modelResults
                    continue

                missingFields = set(specifications[modelName]) - set(modelResults)
                if missingFields:
                    raise ValueError(f"{modelName}: missing required fields {sorted(missingFields)}.")

                for field, (expectedShape, dimensions) in specifications[modelName].items():
                    values = np.asarray(modelResults[field])
                    if values.shape != expectedShape or values.dtype.kind not in "fiu":
                        raise ValueError(f"{modelName}.{field}: unexpected shape or numerical dtype.")

                extras = {field: value for field, value in modelResults.items() if field not in specifications[modelName]}
                if extras:
                    additionalOutputs[modelName] = extras

            # Native extras of a masked fit are in fit-voxel order; keep the mapping.
            if additionalOutputs and voxelMask is not None: additionalOutputs["pglFitVoxelIndices"] = fitVoxels
            if additionalOutputs and retainIntermediateModels:
                if artifactDirectory is None:
                    raise ValueError("Additional GLMsingle outputs require artifactDirectory for preservation.")

                artifactPath = Path(artifactDirectory) / "PGL_ADDITIONAL_OUTPUTS.npy"
                # Exclusive creation prevents replacing an existing artifact.
                with artifactPath.open("xb") as stream:
                    np.save(stream, additionalOutputs, allow_pickle=True)

                pglMessages.message(f"Additional GLMsingle outputs preserved as a native artifact: {artifactPath}")

            sharedProvenance = {
                "operation": "GLMsingleAnalysis",
                "conditionIdentityMethod": prepared["conditionIdentityMethod"],
                "voxelOrder": "C",
                "voxelMapping": "voxel = ((x * ny) + y) * nz + z",
                "runs": deepcopy(prepared["runs"]),
                "trialOrder": "inputRunThenOnsetVolume",
                "hrfIndexBase": 0,
                "hrfIndexConvention": "zeroBasedIndexIntoSavedHRFLibrary",
                "stimDur": float(prepared["stimDur"]),
                "stimDurSource": prepared["stimDurSource"],
                "tr": float(prepared["tr"]),
                "nonfiniteOutputPolicy": "preserveNativeValues",
                "voxelMask": None if voxelMask is None else deepcopy(voxelMask["record"]),
            }

            matrices = {}
            try:
                for modelName, modelResults in results.items():
                    if modelName not in specifications: continue

                    for field, (expectedShape, dimensions) in specifications[modelName].items():
                        native = np.asarray(modelResults[field])

                        # Collapse the validated spatial axes into PGL voxel order.
                        # No filtering, replacement, or fit-quality threshold is applied.
                        values = native.reshape((nFitVoxels, *native.shape[3:]), order="C")
                        role = f"{modelName}.{field}"
                        nonfiniteCount = int(np.count_nonzero(~np.isfinite(values)))
                        if voxelMask is not None:
                            # Restore the full grid; outside the mask is NaN, or -1 for integers.
                            full = np.full((nVoxels, *values.shape[1:]), np.nan if values.dtype.kind == "f" else -1, dtype=values.dtype)
                            full[fitVoxels] = values
                            values = full
                            modelResults[field] = None
                        del native

                        data = xr.DataArray(
                            values,
                            dims=dimensions,
                            coords={dimension: np.arange(size, dtype=np.int64) for dimension, size in zip(dimensions, values.shape)},
                            attrs={
                                "analysis": "GLMsingle",
                                "model": modelName,
                                "field": field,
                                "nativeShape": list(expectedShape),
                                "nonfiniteCount": nonfiniteCount,
                                "nonfiniteOutputPolicy": "preserveNativeValues",
                                "voxelMask": voxelMask is not None,
                            },
                        )

                        matrix = pglDataMatrix(data, name=f"{self.outputName}_{self._matrixLabel(role)}")
                        matrices[role] = matrix
                        matrix.provenance = {
                            **deepcopy(sharedProvenance),
                            "model": modelName,
                            "field": field,
                            "nativeShape": list(expectedShape),
                            "dimensions": list(dimensions),
                            "nonfiniteCount": nonfiniteCount,
                        }

                        if nonfiniteCount:
                            pglMessages.message(f"GLMsingle {role}: retaining {nonfiniteCount} nonfinite output values without replacement.")

                pglMessages.message(
                    f"Validated GLMsingle Type {model} dimensions and mappings: {nVoxels} voxels ({nFitVoxels} fit); "
                    f"{nTrials} chronological trial betas; {nRuns} runs; {nHRFs} HRF candidates."
                )
                return matrices

            except BaseException:
                for matrix in matrices.values(): matrix.close()
                raise

        ################################################################
        # Draw R² maps for every slice in a hot colormap
        ################################################################
        def _writeR2Figures(self, matrices, prepared, directory, *, brainR2=None):
            """Write one R² figure per computed map: on-off, then models B-D.

            The on-off cutoff is GLMsingle's brain R² threshold. Other maps use
            the tail threshold of their own distribution. Values below the
            cutoff show the mean image in gray.
            """
            import numpy as np

            spatialShape = tuple(prepared["runs"][0]["spatialShape"])
            underlayRole = next((role for role in ("typea.meanvol", "typeb.meanvol", "typec.meanvol", "typed.meanvol") if role in matrices), None)
            underlay = None if underlayRole is None else np.asarray(matrices[underlayRole].requireData().values, dtype=np.float32).reshape(spatialShape)
            maps = [("typea.onoffR2", "R2_typeA_onoff.png", "On-off R²"), ("typeb.R2", "R2_typeB.png", "Type B R²"), ("typec.R2", "R2_typeC.png", "Type C R²"), ("typed.R2", "R2_typeD.png", "Type D R²")]
            for role, filename, label in maps:
                if role not in matrices: continue
                values = np.asarray(matrices[role].requireData().values, dtype=np.float32).reshape(spatialShape)
                if role == "typea.onoffR2" and brainR2 is not None and np.isfinite(brainR2):
                    cutoff, source = float(brainR2), "GLMsingle brain R² threshold"
                else:
                    cutoff, source = self._r2TailThreshold(values), "tail threshold"
                if cutoff is None: source = "no cutoff found"
                self._r2Figure(values, underlay, f"{label} (%), {self.outputName}", directory / filename, cutoff=cutoff, cutoffSource=source)

        # ================================================================
        @staticmethod
        def _r2TailThreshold(values):
            """GLMsingle's two-Gaussian tail threshold, or None if it fails."""
            import numpy as np

            from glmsingle.gmm.findtailthreshold import findtailthreshold

            finite = values[np.isfinite(values)].ravel()
            if finite.size < 100: return None
            try:
                cutoff = float(findtailthreshold(finite)[0])
            except Exception:
                return None
            # A cutoff outside the data range separates nothing.
            return cutoff if np.isfinite(cutoff) and finite.min() < cutoff < finite.max() else None

        # ================================================================
        @staticmethod
        def _r2Figure(values, underlay, title, path, *, cutoff=None, cutoffSource=""):
            """Draw every slice: values above the cutoff in hot, the rest as gray underlay."""
            import math

            import matplotlib
            import numpy as np
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.colors import Normalize
            from matplotlib.figure import Figure

            nx, ny, nz = values.shape
            columns = math.ceil(math.sqrt(nz))
            rows = math.ceil(nz / columns)
            finite = values[np.isfinite(values)]
            low = cutoff if cutoff is not None else max(0.0, float(np.min(finite))) if finite.size else 0.0
            shown = finite[finite > low]
            high = float(np.percentile(shown, 99)) if shown.size else low + 1.0
            if high <= low: high = low + 1.0
            norm = Normalize(vmin=low, vmax=high, clip=True)
            colormap = matplotlib.colormaps["hot"]

            if underlay is not None and np.isfinite(underlay).any():
                base = underlay[np.isfinite(underlay) & (underlay != 0)]
                floor, ceiling = np.percentile(base, [1, 99.5]) if base.size else (0.0, 1.0)
                gray = np.clip((np.nan_to_num(underlay) - floor) / max(ceiling - floor, 1e-12), 0, 1) * 0.6
            else:
                gray = np.zeros(values.shape, dtype=np.float32)

            canvas = np.zeros((rows * ny, columns * nx, 3), dtype=np.float32)
            for k in range(nz):
                # x runs across and y up within each tile.
                tileValues = np.flipud(values[:, :, k].T)
                tile = np.repeat(np.flipud(gray[:, :, k].T)[..., None], 3, axis=2)
                above = np.isfinite(tileValues) & (tileValues > low)
                tile[above] = colormap(norm(tileValues[above]))[:, :3]
                row, column = divmod(k, columns)
                canvas[row * ny:(row + 1) * ny, column * nx:(column + 1) * nx] = tile

            width, titleHeight, barHeight = 12.0, 0.7, 0.9
            imageHeight = width * canvas.shape[0] / canvas.shape[1]
            figure = Figure(figsize=(width, imageHeight + titleHeight + barHeight))
            FigureCanvasAgg(figure)
            total = figure.get_figheight()
            axis = figure.add_axes([0, barHeight / total, 1, imageHeight / total])
            axis.imshow(canvas, interpolation="nearest")
            axis.set_axis_off()
            # Leave room below the bar for its tick labels.
            barAxis = figure.add_axes([0.3, 0.5 * barHeight / total, 0.4, 0.2 * barHeight / total])
            figure.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=colormap), cax=barAxis, orientation="horizontal")
            nAbove = int(np.count_nonzero(finite > low))
            detail = f"shown above {low:.3g}% ({cutoffSource}); {nAbove:,} voxels" if cutoff is not None else f"{cutoffSource}; all values above {low:.3g}% shown"
            figure.suptitle(f"{title}\n{detail}", fontsize=12, y=1 - 0.08 / total, va="top")
            figure.savefig(str(path), dpi=150, facecolor="white")

        def _modelSummary(self, results):
            """Keep small model-selection diagnostics in the analysis manifest."""
            summary = {}
            for modelName, modelResults in results.items():
                fields = {
                    name: modelResults[name]
                    for name in ("pcnum", "xvaltrend")
                    if isinstance(modelResults, dict) and modelResults.get(name) is not None
                }
                if fields:
                    summary[modelName] = fields
            return summary
        
        def _materializeFitData(self, prepared):
            """Load independent writable float32 arrays for GLMsingle.

            Preserves the prepared voxel/volume order.
            Does not normalize, detrend, resample, or replace nonfinite values.

            GLMsingle may modify its input arrays or list entries. These allocations
            must therefore not share storage with the session's MRI arrays.

            The caller retains ownership of prepared lazy views and closes them.
            """
            import dask
            import numpy as np

            progress = currentProgress()
            matrices = prepared["matrices"]
            runs = prepared["runs"]

            if not matrices or len(matrices) != len(runs):
                raise ValueError("Prepared MRI matrix/run counts are inconsistent.")

            voxelMask = prepared.get("voxelMask")
            nFitVoxels = prepared["nVoxels"] if voxelMask is None else voxelMask["record"]["nFitVoxels"]
            inputBytes = sum(
                nFitVoxels * record["nVolumes"] * np.dtype(np.float32).itemsize
                for record in runs
            )
            betaBytes = prepared["nVoxels"] * prepared["nTrials"] * np.dtype(np.float32).itemsize

            pglMessages.message(
                f"GLMsingle memory: owned float32 inputs require {inputBytes / 2**30:.3f} GiB; "
                f"one single-trial beta array requires {betaBytes / 2**30:.3f} GiB.\n"
                "These are array sizes, not a peak-memory estimate. Source materialization, "
                "HRF fitting, diagnostics, and library workspaces require additional memory."
            )
            pglMessages.message(
                "Loading current MRI inputs into independent writable float32 arrays. "
                "No normalization, detrending, resampling, or nonfinite replacement is performed."
            )

            fitData = []

            for fitRunIndex, (matrix, record) in enumerate(zip(matrices, runs)):
                progress(
                    fitRunIndex / len(runs),
                    f"Loading GLMsingle input — scan {record['scanIndex']}",
                )

                source = matrix.requireData()
                expectedShape = (prepared["nVoxels"], record["nVolumes"])

                if tuple(source.dims) != ("voxel", "volume") or source.shape != expectedShape:
                    raise ValueError("Prepared MRI matrix dimensions changed before loading.")
                if source.dtype.kind not in "fiu":
                    raise ValueError("GLMsingle requires real numerical MRI data.")

                # Compute without changing the source DataArray or installing its result
                # back into the lazy matrix. Do not introduce another progress display.
                with dask.config.set(scheduler="synchronous"):
                    with noProgressBar():
                        loaded = source.compute()

                # copy=True is essential even when the source is already float32.
                # NumPy conversion alone does not guarantee independent storage.
                with np.errstate(over="ignore", invalid="ignore"):
                    values = np.array(loaded.data, dtype=np.float32, order="C", copy=True)
                del loaded

                if values.shape != expectedShape:
                    raise ValueError("Materialized MRI dimensions differ from preparation.")
                if not values.flags.owndata or not values.flags.writeable:
                    raise ValueError("Fit input allocation is not independently owned and writable.")
                if not np.isfinite(values).all():
                    raise ValueError(
                        f"Scan {record['scanIndex']}: nonfinite MRI values or float32 overflow. "
                        "Values will not be silently replaced."
                    )

                if voxelMask is None:
                    spatialData = values.reshape((*record["spatialShape"], record["nVolumes"]), order="C")
                else:
                    # Masked fits pass voxels by time; indexing makes an owned copy.
                    spatialData = values[voxelMask["mask"]]
                del values
                fitData.append(spatialData)
                pglMessages.message(
                    f"Loaded GLMsingle input {fitRunIndex + 1}/{len(runs)}: "
                    f"scan {record['scanIndex']}; shape={spatialData.shape}; "
                    f"source={record['input']['sourceStageID']}"
                )

            progress(1, "GLMsingle input loading complete")
            return fitData
        
        @operationProgress("Fitting GLMsingle")
        def _fitPreparedInputs(self, prepared, *, params, modelType, retainIntermediateModels=False, session):
            """Fit the selected GLMsingle model and validate returned results.

            Native model files are disabled; matrices return in memory and figures
            and requested support files remain in a dedicated workspace, a folder
            in the session's working folder in the cache (pglSession._workingFolder).
            """
            import inspect
            from copy import deepcopy
            from importlib.metadata import version
            from pathlib import Path

            import numpy as np

            from glmsingle.glmsingle import GLM_single

            progress = currentProgress()

            # Validate the installed callable interface before loading MRI arrays.
            inspect.signature(GLM_single).bind(params={})
            inspect.signature(GLM_single.fit).bind(
                None,
                [],
                [],
                stimdur=prepared["stimDur"],
                tr=prepared["tr"],
                outputdir=None,
                figuredir=None,
            )
            toolInfo = {
                "name": "GLMsingle",
                "version": version("glmsingle"),
                "implementation": str(Path(inspect.getfile(GLM_single)).resolve()),
            }

            if not isinstance(params, dict):
                raise TypeError("params must be an explicit GLMsingle options dictionary.")

            requiredOptions = {
                "A": {"wantlibrary": 0, "wantglmdenoise": 0, "wantfracridge": 0},
                "B": {"wantlibrary": 1, "wantglmdenoise": 0, "wantfracridge": 0},
                "C": {"wantlibrary": 1, "wantglmdenoise": 1, "wantfracridge": 0},
                "D": {"wantlibrary": 1, "wantglmdenoise": 1, "wantfracridge": 1},
            }[modelType]
            for name, expected in requiredOptions.items():
                value = params.get(name)
                if not isinstance(value, (int, np.integer)) or value != expected:
                    raise ValueError(f"Type {modelType} requires explicit {name}={expected}.")

            wantLSS = params.get("wantlss", 0)
            if not isinstance(wantLSS, (int, np.integer)) or wantLSS != 0:
                raise ValueError("GLMsingle's LSS option is not supported by this action.")

            # These are storage choices, not scientific modeling choices.
            # Reject conflicting requests instead of silently overriding them.
            outputOptions = {
                "wantfileoutputs": [0, 0, 0, 0],
                "wantmemoryoutputs": self._memoryOutputs(modelType, retainIntermediateModels),
                "wanthdf5": 0,
            }
            for name, expected in outputOptions.items():
                if name in params and not np.array_equal(np.asarray(params[name]), np.asarray(expected)):
                    raise ValueError(
                        f"{name} is managed by this action and must be {expected!r}. "
                        "Native-model retention will be handled explicitly during publication."
                    )

            requestedParams = deepcopy(params)
            fitParams = deepcopy(params)
            fitParams.update(deepcopy(outputOptions))

            glmSingle = GLM_single(params=deepcopy(fitParams))
            resolvedParams = glmSingle.params
            conditionsInRuns = np.sum(
                np.stack([np.asarray(design).sum(axis=0) > 0 for design in prepared["design"]]),
                axis=0,
            )
            hasCrossRunRepeats = bool(np.any(conditionsInRuns > 1))
            if resolvedParams["wantglmdenoise"] and not hasCrossRunRepeats and resolvedParams["pcstop"] > 0:
                raise ValueError(
                    "GLMdenoise cross-validation needs conditions repeated across runs. "
                    "Supply a fixed pcstop value (for example -1) to use a chosen PC count without cross-validation."
                )
            if resolvedParams["wantfracridge"] and not hasCrossRunRepeats and np.asarray(resolvedParams["fracs"]).size > 1:
                raise ValueError(
                    "Fractional-ridge cross-validation needs conditions repeated across runs. "
                    "Supply one fixed fracs value to use ridge without cross-validation."
                )

            workspace = session._workingFolder("glmsingle")

            # Leave these dedicated children nonexistent until GLMsingle creates them.
            outputDirectory = workspace / "outputs"
            figureDirectory = workspace / "figures"

            pglMessages.message(
                f"GLMsingle {toolInfo['version']}: {toolInfo['implementation']}\n"
                f"Workspace: {workspace}\n"
                f"Model: Type {modelType}; GLMdenoise and fractional ridge use the selected model settings.\n"
                "Type A ON/OFF results are separate from single-trial betas."
            )
            pglMessages.message(f"GLMsingle submitted options: {fitParams}")

            fitData = None
            fitDesigns = None
            converted = None

            try:
                # Give the library disposable design copies as well as owned MRI arrays.
                fitDesigns = [
                    np.array(design, dtype=np.float32, order="C", copy=True)
                    for design in prepared["design"]
                ]
                fitData = progressCall(
                    progress, 0.02, 0.25,
                    "Loading GLMsingle MRI inputs",
                    self._materializeFitData,
                    prepared,
                )

                # No artificial within-fit percentages: library output remains live
                # under the action infrastructure's stdout/stderr capture.
                results = progressCall(
                    progress, 0.25, 0.85,
                    "Fitting GLMsingle — may take a long time; progress is approximate",
                    glmSingle.fit,
                    fitDesigns,
                    fitData,
                    stimdur=prepared["stimDur"],
                    tr=prepared["tr"],
                    outputdir=str(outputDirectory),
                    figuredir=str(figureDirectory),
                )

                # Release our input references before converting/storing large outputs.
                # The external model may retain its own references until this method exits.
                fitData = None
                fitDesigns = None
                expectedModels = {f"type{letter}" for letter, retain in zip("abcd", fitParams["wantmemoryoutputs"]) if retain}
                if not isinstance(results, dict) or not expectedModels.issubset(results):
                    raise ValueError(f"GLMsingle did not return all requested models: {sorted(expectedModels)}.")

                designInfoPath = outputDirectory / "DESIGNINFO.npy"
                if not designInfoPath.is_file():
                    raise ValueError("GLMsingle did not produce the required DESIGNINFO.npy.")

                # Trusted artifact generated by this invocation, not an arbitrary file.
                saved = np.load(designInfoPath, allow_pickle=True)
                if saved.shape != () or saved.dtype != object:
                    raise ValueError("Unexpected DESIGNINFO.npy representation.")
                designInfo = saved.item()
                if not isinstance(designInfo, dict) or not isinstance(designInfo.get("params"), dict):
                    raise ValueError("GLMsingle design information lacks its parameter snapshot.")

                converted = progressCall(
                    progress, 0.85, 0.98,
                    "Validating GLMsingle results and trial mapping",
                    self._convertResults,
                    prepared, results, designInfo,
                    model=modelType,
                    retainIntermediateModels=retainIntermediateModels,
                    artifactDirectory=outputDirectory,
                )
                
                # R² figures for every slice, written beside GLMsingle's own figures.
                figureDirectory.mkdir(exist_ok=True)
                self._writeR2Figures(converted, prepared, figureDirectory, brainR2=glmSingle.params.get("brainR2"))

                # Report resolved values, not presumed defaults. DESIGNINFO records the
                # library's parameter snapshot when it writes that support artifact.
                savedParams = designInfo["params"]
                pglMessages.message(
                    "GLMsingle saved parameter snapshot:\n"
                    f"  Percent-BOLD output: {savedParams.get('wantpercentbold')}\n"
                    f"  Polynomial degrees per run: {savedParams.get('maxpolydeg')}\n"
                    f"  HRF library shape: {np.asarray(savedParams['hrflibrary']).shape}\n"
                    f"  Seed: {savedParams.get('seed')}\n"
                    f"  Session labels (external one-based convention): "
                    f"{np.asarray(savedParams.get('sessionindicator')).tolist()}\n"
                    f"  Type {self.model} flags: "
                    f"library={savedParams.get('wantlibrary')}, "
                    f"denoising={savedParams.get('wantglmdenoise')}, "
                    f"fractional ridge={savedParams.get('wantfracridge')}"
                )

                artifacts = [
                    {
                        "relativePath": path.relative_to(workspace).as_posix(),
                        "localPath": str(path),
                        "sizeBytes": path.stat().st_size,
                    }
                    for path in sorted(workspace.rglob("*"))
                    if path.is_file()
                    and (
                        (path.is_relative_to(figureDirectory) and self.retainFigures)
                        or (path.is_relative_to(outputDirectory) and retainIntermediateModels)
                    )
                ]
                modelSummary = self._modelSummary(results)
                pglMessages.message(
                    f"GLMsingle fit validated: {len(converted)} analysis matrices; "
                    f"{len(artifacts)} support/figure files. Nothing has been published yet."
                )

                return {
                    "matrices": converted,
                    "designInfo": designInfo,
                    "requestedParams": requestedParams,
                    "submittedParams": fitParams,
                    "modelSummary": modelSummary,
                    "tool": toolInfo,
                    "workspace": str(workspace),
                    "artifacts": artifacts,
                    "computedModels": sorted(results),
                }

            except BaseException:
                if converted is not None:
                    for matrix in converted.values():
                        matrix.close()
                pglMessages.message(f"GLMsingle failed; diagnostic workspace retained at {workspace}")
                raise

            finally:
                fitData = None
                fitDesigns = None

        @operationProgress("Storing GLMsingle analysis")
        def _publishResults(
            self, session, prepared, fitted, *, outputName, retainRoles,
            retainIntermediateModels=False,
        ):
            """Persist validated GLMsingle analysis matrices and register their product.

            retainRoles:
                Explicit nonempty list of converted matrix roles to retain.

            Always retains:
                Trial, condition, run, geometry, and input provenance mappings.
                Requested/submitted options and the saved library parameter snapshot.
                Figures when retainFigures is true. Intermediate support files and
                designs when retainIntermediateModels is true.

            Large model matrices omitted by retainRoles are explicitly recorded.
            Native support files may contain nested structures and remain file artifacts.

            All matrices are written and reopened before attachment. Scientific
            commitment remains the action runner's responsibility.

            Failure may leave cache files or diagnostic attachments. No filesystem or
            observer rollback is claimed. Failed actions are not safe to checkpoint.

            Never publishes image replacements or changes current-image selection.
            """
            import json
            from copy import deepcopy
            from pathlib import Path
            from uuid import uuid4

            import numpy as np
            import xarray as xr

            from .pglData import pglDataMatrix
            from .pglExternalTools import getExecutionRecorder, pglExternalTool
            from .pglStorage import pglStorage

            progress = currentProgress()
            recorder = getExecutionRecorder()

            if (
                not getattr(self, "_executionInProgress", False)
                or recorder is None
                or not self.actionHistory
                or recorder.actionID != self.actionHistory[-1].actionID
            ):
                raise RuntimeError("GLMsingle publication requires its producing action's active execution.")
            if session.mri is None or session.mri._getSession() is not session:
                raise ValueError("GLMsingle publication requires MRI ownership by this session.")
            if session._failedActionIDs or session.mri._failedActionIDs:
                raise ValueError("Cannot publish on a working object with unresolved failures.")

            if (
                not isinstance(outputName, str) or not outputName.strip()
                or any(character in outputName for character in ("\x00", "\n", "\r"))
            ):
                raise ValueError("outputName must be nonblank without NUL or newlines.")

            if any(
                record.get("name") == outputName and record.get("recordStatus") == "committed"
                for entry in session.actionHistory
                for record in entry.actionProducts
            ):
                raise ValueError(f"Product {outputName!r} already exists.")
            if any(record["name"] == outputName for record in recorder.exportProducts()):
                raise ValueError("This execution already registered the requested outputName.")

            available = fitted["matrices"]
            if (
                not isinstance(retainRoles, (list, tuple)) or not retainRoles
                or any(not isinstance(role, str) for role in retainRoles)
                or len(set(retainRoles)) != len(retainRoles)
            ):
                raise ValueError("retainRoles must be a nonempty sequence of unique matrix-role strings.")
            if set(retainRoles) - set(available):
                raise ValueError(f"Unknown retained matrix roles: {sorted(set(retainRoles) - set(available))}")
            betaRole = f"type{self.model.lower()}.betasmd"
            if betaRole not in retainRoles:
                raise ValueError(f"The final Type {self.model} beta weights must be retained.")

            omittedRoles = sorted(set(available) - set(retainRoles))
            workspace = Path(fitted["workspace"]).resolve()
            if not workspace.is_dir():
                raise ValueError("The GLMsingle workspace is unavailable.")

            # A separate publication directory must not already contain another attempt.
            publicationDirectory = workspace / f"publication-{uuid4()}"
            publicationDirectory.mkdir()
            matrixRoot = publicationDirectory / "matrices"

            productID = str(uuid4())
            executionID = recorder.actionID
            mri = session.mri
            attachments = dict(mri.dataMatrices)

            def jsonValue(value):
                """Encode supported metadata explicitly; never stringify unknown objects."""
                if isinstance(value, np.ndarray): return jsonValue(value.tolist())
                if isinstance(value, np.generic): return jsonValue(value.item())
                if value is None or isinstance(value, (str, bool, int)): return value
                if isinstance(value, float):
                    if not np.isfinite(value):
                        raise ValueError("Nonfinite metadata requires an explicit encoding.")
                    return value
                if isinstance(value, (list, tuple)):
                    return [jsonValue(item) for item in value]
                if isinstance(value, dict):
                    if any(not isinstance(key, str) for key in value):
                        raise TypeError("Metadata dictionary keys must be strings.")
                    return {key: jsonValue(item) for key, item in value.items()}
                raise TypeError(f"Unsupported metadata type: {type(value).__name__}")

            # Snapshot metadata before writing. No scientific mapping is deferred to QC.
            manifest = jsonValue({
                "schemaVersion": 1,
                "operation": "GLMsingleAnalysis",
                "productID": productID,
                "producerActionID": executionID,
                "tool": fitted["tool"],
                "conditionIdentityMethod": prepared["conditionIdentityMethod"],
                "runs": prepared["runs"],
                "conditions": prepared["conditions"],
                "trials": prepared["trials"],
                "stimDur": prepared["stimDur"],
                "stimDurSource": prepared["stimDurSource"],
                "tr": prepared["tr"],
                "nVoxels": prepared["nVoxels"],
                "voxelMask": None if prepared.get("voxelMask") is None else prepared["voxelMask"]["record"],
                "nTrials": prepared["nTrials"],
                "voxelOrder": "C",
                "voxelMapping": "voxel = ((x * ny) + y) * nz + z",
                "geometryPolicy": "Per-run recorded geometry; anatomical alignment is an upstream responsibility.",
                "requestedParams": fitted["requestedParams"],
                "submittedParams": fitted["submittedParams"],
                "savedLibraryParams": fitted["designInfo"]["params"],
                "parameterSnapshotSource": "GLMsingle DESIGNINFO.npy",
                "computedModels": fitted["computedModels"],
                "modelSummary": fitted["modelSummary"],
                "retainedModelMatrixRoles": list(retainRoles),
                "omittedModelMatrixRoles": omittedRoles,
                "retainIntermediateModels": retainIntermediateModels,
                "retainFigures": self.retainFigures,
                "designMatricesRetained": retainIntermediateModels,
                "hrfIndexBase": 0,
                "hrfIndexConvention": "zeroBasedIndexIntoSavedHRFLibrary",
            })

            dependencies = list(dict.fromkeys(
                record["input"]["productID"]
                for record in prepared["runs"]
                if record["input"]["productID"] is not None
            ))

            # Derived inputs were consumed by getDataMatrix during preparation.
            # Raw inputs remain explicit acquisition-stage records in the manifest.
            for identifier in dependencies:
                product = pglProductSelector(productID=identifier, kind="image").resolve(session)
                if product is None:
                    raise ValueError("A consumed image product is no longer available.")

            # The brain masks that selected the fit voxels are dependencies too.
            if prepared.get("voxelMask") is not None:
                for identifier in prepared["voxelMask"]["record"]["productIDs"]:
                    if pglProductSelector(productID=identifier, kind="brainMask").resolve(session) is None:
                        raise ValueError("A consumed brain-mask product is no longer available.")
                    dependencies.append(identifier)

            # Account for and verify every generated support/figure artifact.
            supportFiles = []
            for artifact in fitted["artifacts"]:
                path = Path(artifact["localPath"]).resolve()
                if not path.is_relative_to(workspace) or not path.is_file():
                    raise ValueError("A generated artifact is missing or outside the action workspace.")
                if path.relative_to(workspace).as_posix() != artifact["relativePath"]:
                    raise ValueError("Artifact relative path differs from its recorded path.")
                identity = pglExternalTool._fileIdentity(path)
                if identity["size_bytes"] != artifact["sizeBytes"]:
                    raise ValueError("A generated artifact changed size before publication.")
                supportFiles.append((artifact["relativePath"], path, identity))

            # Meaningful filenames, not support.0/support.1.
            supportArtifacts = []
            usedRoles = {"analysis.json"}
            for relativePath, path, identity in supportFiles:
                extension = path.suffix
                baseName = path.stem
                role = path.name
                suffix = 2
                while role in usedRoles:
                    role = f"{baseName}_v{suffix}{extension}"
                    suffix += 1
                usedRoles.add(role)
                supportArtifacts.append({"role": role, "relativePath": relativePath})

            def requireUnchanged():
                """Check ownership, attachments, and exact current input selections."""
                if session.mri is not mri or mri._getSession() is not session:
                    raise ValueError("MRI ownership changed during publication.")
                if session._failedActionIDs or mri._failedActionIDs:
                    raise ValueError("The working object acquired an unresolved failure.")
                if (
                    set(mri.dataMatrices) != set(attachments)
                    or any(mri.dataMatrices[name] is not matrix for name, matrix in attachments.items())
                ):
                    raise ValueError("MRI matrix attachments changed during publication.")

                for record in prepared["runs"]:
                    view = mri.getDataMatrix(scanNum=record["scanIndex"])
                    if view is None:
                        raise ValueError("A prepared MRI input is no longer available.")
                    try:
                        if jsonValue(view.provenance) != jsonValue(record["input"]):
                            raise ValueError("Current MRI input selection changed during the analysis.")
                    finally:
                        view.close()

            opened = {}
            temporaryMatrices = []
            declarations = []
            attachmentAttempted = False

            try:
                outputs = [(role, available[role]) for role in retainRoles]

                if retainIntermediateModels:
                    for record, design in zip(prepared["runs"], prepared["design"]):
                        role = f"design_scan{record['scanIndex']:02d}_run{record['runIndex']:02d}"
                        data = xr.DataArray(
                            design,
                            dims=("volume", "condition"),
                            coords={
                                "volume": np.arange(design.shape[0], dtype=np.int64),
                                "condition": np.arange(design.shape[1], dtype=np.int64),
                                "originalVolumeIndex": (
                                    "volume", np.asarray(record["volumeIndices"], dtype=np.int64),
                                ),
                            },
                            attrs={
                                "analysis": "GLMsingle",
                                "fitRunIndex": record["fitRunIndex"],
                                "scanIndex": record["scanIndex"],
                                "runIndex": record["runIndex"],
                                "trSeconds": prepared["tr"],
                                "stimDurSeconds": prepared["stimDur"],
                            },
                        )
                        matrix = pglDataMatrix(data, name=role)
                        temporaryMatrices.append(matrix)
                        matrix.provenance = {
                            "operation": "GLMsingleDesign",
                            "input": deepcopy(record["input"]),
                            "conditionIdentityMethod": prepared["conditionIdentityMethod"],
                        }
                        outputs.append((role, matrix))

                requireUnchanged()

                for position, (role, matrix) in enumerate(outputs):
                    baseName = f"{outputName}_{self._matrixLabel(role)}"
                    matrixName = baseName
                    suffix = 2
                    while matrixName in attachments or matrixName in opened:
                        matrixName = f"{baseName}_v{suffix}"
                        suffix += 1
                    source = matrix.requireData()

                    # Create an independent wrapper without copying the large array.
                    data = source.copy(deep=False)
                    data.attrs = deepcopy(source.attrs)
                    output = pglDataMatrix(data, name=matrixName)
                    temporaryMatrices.append(output)
                    output.provenance = jsonValue({
                        **deepcopy(matrix.provenance),
                        "productID": productID,
                        "producerActionID": executionID,
                        "outputRole": role,
                    })
                    pglStorage.requireSafeSave(output)

                    start = 0.85 * position / len(outputs)
                    stop = 0.85 * (position + 1) / len(outputs)
                    with noProgressBar():
                        savedPath = progressCall(
                            progress, start, stop,
                            f"Writing GLMsingle {role}",
                            pglStorage.saveDataMatrix,
                            output,
                            matrixRoot,
                        )

                    restored = pglStorage.loadDataMatrix(savedPath)
                    opened[matrixName] = restored
                    stored = restored.requireData()

                    if restored.uuid != output.uuid:
                        raise ValueError("Zarr restoration changed an analysis matrix UUID.")
                    if (
                        stored.shape != data.shape
                        or stored.dtype != data.dtype
                        or tuple(stored.dims) != tuple(data.dims)
                        or jsonValue(stored.attrs) != jsonValue(data.attrs)
                    ):
                        raise ValueError("Zarr restoration changed analysis dimensions, dtype, or metadata.")

                    if set(stored.coords) != set(data.coords):
                        raise ValueError("Zarr restoration changed analysis coordinate names.")
                    for name in data.coords:
                        if (
                            stored.coords[name].dims != data.coords[name].dims
                            or not np.array_equal(stored.coords[name].values, data.coords[name].values)
                        ):
                            raise ValueError(f"Zarr restoration changed coordinate {name!r}.")

                    declarations.append({
                        "role": role,
                        "matrixName": matrixName,
                        "matrixUUID": restored.uuid,
                        # Publication provenance, not a promise that checkpoint storage
                        # will preserve the same storage revision.
                        "publishedMatrixRevisionID": restored.matrixRevisionID,
                        "dimensions": list(stored.dims),
                        "shape": list(stored.shape),
                        "dtype": str(stored.dtype),
                    })

                manifest["matrices"] = jsonValue(declarations)
                manifest["supportFiles"] = [
                    {"relativePath": relativePath, **identity}
                    for relativePath, path, identity in supportFiles
                ]
                manifestPath = publicationDirectory / "analysis.json"
                manifestPath.write_text(
                    json.dumps(manifest, indent=2, allow_nan=False),
                    encoding="utf-8",
                )
                manifestIdentity = pglExternalTool._fileIdentity(manifestPath)

                requireUnchanged()
                if set(opened).intersection(attachments):
                    raise ValueError("A GLMsingle matrix attachment name already exists.")

                files = {}
                filesToAttach = [
                    ("analysis.json", manifestPath, manifestIdentity),
                    *[(artifact["role"], path, identity) for artifact, (_, path, identity) in zip(supportArtifacts, supportFiles)],
                ]

                progress(0.9, "Attaching GLMsingle manifest, support files, and figures")
                for role, path, identity in filesToAttach:
                    if pglExternalTool._fileIdentity(path) != identity:
                        raise ValueError("A GLMsingle artifact changed during publication.")

                    # Extensions stay at the end, including versioned names.
                    rolePath = Path(role)
                    baseName = f"{outputName}_{rolePath.stem}"
                    extension = rolePath.suffix
                    attachmentName = f"{baseName}{extension}"
                    suffix = 2
                    while attachmentName in session.derivedFiles:
                        attachmentName = f"{baseName}_v{suffix}{extension}"
                        suffix += 1
                    mediaType = {
                        ".json": "application/json",
                        ".png": "image/png",
                        ".pdf": "application/pdf",
                    }.get(path.suffix.lower(), "application/octet-stream")

                    session.addDerivedFile(attachmentName, path, mediaType=mediaType)
                    attachment = session.derivedFiles[attachmentName]
                    if any(attachment[key] != identity[key] for key in ("sha256", "size_bytes")):
                        raise ValueError("Attached GLMsingle artifact has a different identity.")
                    files[role] = attachmentName

                requireUnchanged()

                # One assignment attaches the complete matrix batch. If an observer
                # raises after assignment, do not close potentially attached readers.
                attachmentAttempted = True
                mri.dataMatrices = {**attachments, **opened}

                # its maps, as overlays of the product
                self._registerOverlays(session, prepared, declarations)
                product = self.registerProduct(
                    outputName,
                    "GLMsingleAnalysis",
                    supersedesProductID=getattr(self, "_replacedProductID", None),
                    session=session,
                    productID=productID,
                    files=files,
                    inputProductIDs=dependencies,
                    metadata=jsonValue({
                        "schemaVersion": 1,
                        "operation": "GLMsingleAnalysis",
                        "tool": fitted["tool"],
                        "matrices": declarations,
                        "manifestRole": "analysis.json",
                        "supportArtifacts": supportArtifacts,
                        "inputs": [record["input"] for record in prepared["runs"]],
                        "computedModels": fitted["computedModels"],
                        "retainedModelMatrixRoles": list(retainRoles),
                        "omittedModelMatrixRoles": omittedRoles,
                        "retainIntermediateModels": retainIntermediateModels,
                        "retainFigures": self.retainFigures,
                        "designMatricesRetained": retainIntermediateModels,
                        "nRuns": len(prepared["runs"]),
                        "nConditions": len(prepared["conditions"]),
                        "nTrials": prepared["nTrials"],
                        "voxelMask": None if prepared.get("voxelMask") is None else prepared["voxelMask"]["record"],
                        "conditionIdentityMethod": prepared["conditionIdentityMethod"],
                        "outputStorage": "pgl.matrix.zarr.v1",
                    }),
                )

                progress(1, "GLMsingle analysis registered; awaiting action commitment")
                pglMessages.message(
                    f"Registered GLMsingle analysis {outputName!r}: "
                    f"{len(opened)} matrices and {len(files)} file artifacts.\n"
                    "Current MRI images are unchanged. Product commitment occurs only "
                    "when the owning action succeeds."
                )
                if omittedRoles:
                    pglMessages.message(f"Model matrices intentionally not retained: {omittedRoles}")

                return product

            finally:
                for matrix in temporaryMatrices:
                    matrix.close()
                if not attachmentAttempted:
                    for matrix in opened.values():
                        matrix.close()

        ################################################################
        # Release the matrices and files of the analysis this fit replaced
        ################################################################
        def _releaseReplaced(self, session, productID):
            """Detach the replaced analysis's matrices and support files.

            Runs after the new fit has committed, outside action execution.
            History keeps the replaced product's record, so loading its
            outputs later fails explicitly with the reason. Detached outputs
            are left out of later saves. Saved checkpoints and cache files are
            not changed. Only attachments whose UUID or hash matches the
            replaced product's records are removed; action logs are kept.
            """
            from .pglData import pglDataMatrix

            record = next((
                product for entry in session.actionHistory for product in entry.actionProducts
                if product.get("productID") == productID
            ), None)
            if record is None: raise ValueError("The replaced GLMsingle analysis is not in this session's history.")

            mri = session.mri
            attachments = dict(mri.dataMatrices)
            release = [
                declaration["matrixName"] for declaration in record.get("metadata", {}).get("matrices", [])
                if isinstance(attachments.get(declaration["matrixName"]), pglDataMatrix)
                and attachments[declaration["matrixName"]].uuid == declaration["matrixUUID"]
            ]
            files = dict(session.derivedFiles)
            releaseFiles = [
                artifact["attachmentName"] for artifact in record.get("artifacts", {}).values()
                if artifact.get("attachmentName") in files
                and files[artifact["attachmentName"]].get("sha256") == artifact.get("sha256")
            ]
            if not release and not releaseFiles:
                pglMessages.message("The replaced GLMsingle analysis has no attached outputs to release.")
                return
            # One assignment each detaches the complete set.
            if release: mri.dataMatrices = {name: matrix for name, matrix in attachments.items() if name not in release}
            if releaseFiles: session.derivedFiles = {name: attachment for name, attachment in files.items() if name not in releaseFiles}
            pglMessages.message(
                f"Released {len(release)} matrices and {len(releaseFiles)} support files of the replaced GLMsingle analysis "
                f"{record.get('name')!r} (product {productID}). History keeps its record; the next saveSession() leaves them out."
            )

        # ================================================================
        def _afterSuccess(self, session):
            """Release a replaced analysis's matrices, then display the new results."""
            if getattr(self, "_replacedProductID", None) is not None:
                try:
                    self._releaseReplaced(session, self._replacedProductID)
                except Exception as error:
                    pglMessages.warning(f"The new GLMsingle fit succeeded, but the replaced analysis's outputs were not released: {type(error).__name__}: {error}. They remain attached.", level=1)
                finally:
                    self._replacedProductID = None
            if not self.showFigures or not self.retainFigures or not self.actionHistory: return

            records = [
                record for record in self.actionHistory[-1].actionProducts
                if record.get("kind") == "GLMsingleAnalysis"
            ]
            if len(records) != 1:
                pglMessages.warning("Could not identify this execution's GLMsingle analysis product.", level=1)
                return

            product = session.getProduct(productID=records[0]["productID"])
            if product is None: return
            product.display()

    _actionHeader_export = "Export to mrTools and BIDS"

    ################################################################
    # Export a new mrTools session
    ################################################################
    class exportToMLR(pglAction):
        """Export scans, anatomies, and matched stimulus timing to mrTools.

        When the session folder already exists, configuring with a session
        opens a dialog comparing its time series with what this export would
        write (size, volumes, voxel size, TR, and, for PGL exports, the same
        acquisitions). Connect records the existing folder as this session's
        mrTools export without writing anything; Create new exports to the
        next free numbered folder, such as session_2026-12-01_2.
        existingFolder="connect", "new", or "stop" chooses without a dialog.

        Each matched scan gets Etc/stimvols-scan-NNNN.mat, linked in
        mrSession.mat so getStimvol and the event-related and GLM GUIs use it.
        Its default condition pools every stimulus onset. Its variables, chosen
        by varname (a popup in the GUIs; needs an mrTools with stimvol
        variables), are:
            stimulusVsBlank: conditions "stimulus" (every stimulus onset) and
                "blank" (every blank trial between the first and last stimulus,
                so leading and trailing blanks are left out); blank is omitted
                for runs with no such blanks.
            allStimuli: one condition "stimulus" with every stimulus onset.
        Onsets are the start of segmentNum (or trial START), on volumes
        counted from the first exported volume.

        Usage:
            session.configure(pglActionsMRI.exportToMLR, destination="~/proj/mlr")
            session = session.run()
        """
        EXTERNAL_TOOLS = ("matlab",)

        destination = Unicode("", isPath=True, pathType="directory", help="Local parent directory for the session-named mrTools folder. Missing directories are created.")
        scanIndices = List(Int(min=0), default_value=None, allow_none=True, textList=True, help="Ordered zero-based MRI scan indices. None uses the saved scan/run matches.")
        anatomyScanIndex = Int(default_value=None, min=0, allow_none=True, help="Zero-based index of the anatomical acquisition. None exports all labeled anatomies.")
        anatomyFile = Unicode("", isPath=True, pathType="file", help="Optional local anatomical NIfTI in place of a scan from the session.")
        exportStimVolumes = Bool(True, help="Export stimulus timing (stimvols) for each scan with usable matched behavioral timing: one pooled stimulus condition, plus the variables stimulusVsBlank and allStimuli for mrTools analyses.")
        taskName = Unicode(default_value=None, allow_none=True, help="Task for stimulus timing. None uses the matched run's main task.")
        segmentNum = Int(default_value=0, min=0, allow_none=True, help="Zero-based onset segment for stimulus timing. None uses trial START.")
        sessionName = Unicode(default_value=None, allow_none=True, help="Name of the exported mrTools session folder. None uses the session name recorded in the pglRuns.")
        outputLabel = Unicode("mrTools session export", help="Readable title of the product, shown in the database viewer's history. outputName stays the name session.getProduct() selects it by.")
        existingFolder = Enum(["ask", "connect", "new", "stop"], default_value="ask", help="When the session folder exists: ask (dialog when configured with a session), connect to it, create a new numbered folder, or stop.")

        ################################################################
        # Configure, asking what to do when the session folder exists
        ################################################################
        def configure(self, *, session=None, **kwargs) -> None:
            import os

            from .pglPipeline import pglActionStatus

            self.status = pglActionStatus.INITIALIZED
            self.configureTraits(**kwargs)
            if session is not None and self.existingFolder == "ask" and self.destination.strip():
                try:
                    group, scans, _ = self._plan(session)
                    directory = self._folderPath(session, [record["runIndex"] for record in scans])
                except (TypeError, ValueError) as error:
                    pglMessages.warning(f"exportToMLR: {error}")
                    return
                if os.path.lexists(directory):
                    choice = self._askExisting(session, directory, group, scans)
                    if choice is None:
                        pglMessages.message("mrTools export cancelled; the action was not configured.")
                        return
                    self.existingFolder = choice
            super().configure(session=session)

        # ==============================================================
        def _askExisting(self, session, directory, group, scans):
            """Show the comparison and return "connect", "new", or None."""
            from .pglDialog import pglDialogs

            newFolder = self._nextFreeFolder(directory)
            details = self._describeExisting(session, directory, group, scans)
            pglMessages.message(details, format=False, wrapText=False)
            createLabel = f"Create {newFolder.name}"
            result = pglDialogs.confirm(
                f"An mrTools session folder already exists at {directory}. Connect uses that folder as this session's mrTools session and writes nothing to it. "
                f"Create {newFolder.name} exports this session to a new folder instead.",
                title="mrTools session already exists",
                details=details,
                confirmButtonText="Connect",
                additionalButtons=[createLabel],
            )
            if result is True: return "connect"
            return "new" if result == createLabel else None

        # ==============================================================
        @staticmethod
        def _nextFreeFolder(directory):
            import os

            suffix = 2
            while os.path.lexists(directory.with_name(f"{directory.name}_{suffix}")): suffix += 1
            return directory.with_name(f"{directory.name}_{suffix}")

        ################################################################
        # Compare an existing mrTools folder with the planned export
        ################################################################
        def _describeExisting(self, session, directory, group, scans):
            """Return readable text comparing folder time series with the export.

            Reads NIfTI headers and Etc/pglExport.json only, never voxel data.
            """
            import json

            import nibabel as nib
            import numpy as np

            def describe(shape, volumes, voxelSize, tr):
                size = "×".join(str(value) for value in shape) if shape else "?"
                voxels = "×".join(f"{value:.2f}" for value in voxelSize) + " mm" if voxelSize else "? mm"
                return f"{size}, {volumes if volumes is not None else '?'} volumes, {voxels}, TR {f'{tr:.3f} s' if tr else '?'}"

            lines = [f"Existing folder: {directory}"]
            hasSession = (directory / "mrSession.mat").is_file()
            lines.append(f"  mrSession.mat: {'present' if hasSession else 'missing — this is not an mrTools session, so Connect will fail'}")
            manifest = None
            manifestPath = directory / "Etc" / "pglExport.json"
            if manifestPath.is_file():
                try:
                    manifest = json.loads(manifestPath.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    manifest = None
            if manifest is not None:
                lines.append(f"  Made by exportToMLR: yes ({manifest.get('group', '?')} group, {len(manifest.get('scans', []))} scans)")
            else:
                lines.append("  Made by exportToMLR: no Etc/pglExport.json, so exportGLMsingleToMLR cannot add fits to it")
            groups = sorted(path.parent.name for path in directory.glob("*/TSeries") if path.is_dir())
            for name in groups:
                count = len([path for path in (directory / name / "TSeries").iterdir() if path.name.lower().endswith((".nii", ".nii.gz"))])
                lines.append(f"  Group {name}: {count} time series")
            anatomy = directory / "Anatomy"
            if anatomy.is_dir():
                names = sorted(path.name for path in anatomy.iterdir() if path.name.lower().endswith((".nii", ".nii.gz")))
                lines.append(f"  Anatomy: {len(names)} file(s)" + (f": {', '.join(names[:4])}" + (", ..." if len(names) > 4 else "") if names else ""))

            # Compare with the group this export would write, else the folder's PGL group.
            folderGroup = group if (directory / group / "TSeries").is_dir() else (manifest or {}).get("group", group)
            seriesDirectory = directory / folderGroup / "TSeries"
            series = sorted(path for path in seriesDirectory.iterdir() if path.name.lower().endswith((".nii", ".nii.gz"))) if seriesDirectory.is_dir() else []
            manifestScans = {record.get("filename"): record for record in (manifest or {}).get("scans", []) if isinstance(record, dict)}
            lines.append("")
            lines.append(f"Comparing the folder's {len(series)} time series in {folderGroup}/TSeries with this session's {len(scans)} matched {group} scans:")

            matches = sameAcquisitions = 0
            for position in range(max(len(series), len(scans))):
                lines.append("")
                folderInfo = sessionInfo = None
                if position < len(series):
                    path = series[position]
                    try:
                        header = nib.load(str(path)).header
                        shape = header.get_data_shape()
                        zooms = header.get_zooms()
                        units = header.get_xyzt_units()[1]
                        tr = float(zooms[3]) * {"sec": 1.0, "msec": 0.001, "usec": 1e-6}.get(units, 1.0) if len(zooms) > 3 else None
                        folderInfo = (tuple(int(value) for value in shape[:3]), int(shape[3]) if len(shape) > 3 else 1, tuple(float(value) for value in zooms[:3]), tr)
                        lines.append(f"  {position + 1:>2}. folder : {path.name} — {describe(*folderInfo)}")
                    except Exception as error:
                        lines.append(f"  {position + 1:>2}. folder : {path.name} — header unreadable ({type(error).__name__})")
                else:
                    lines.append(f"  {position + 1:>2}. folder : (none)")
                if position < len(scans):
                    record = scans[position]
                    scan = session.mri.scans[record["scanIndex"]]
                    summary = scan.getScanSummary(readHeaders=False)
                    dims = summary.get("scanDims") or [None] * 4
                    acquisition = scan.sourceMetadata.get("acquisition") if isinstance(scan.sourceMetadata, dict) else None
                    timestamp = acquisition.get("timestamp") if isinstance(acquisition, dict) else None
                    acquired = ""
                    if timestamp:
                        # Show acquisition times in local time.
                        try:
                            from datetime import datetime
                            local = datetime.fromisoformat(str(timestamp)).astimezone()
                            acquired = f", acquired {local.strftime('%Y-%m-%d %H:%M:%S')} {local.tzname()}"
                        except ValueError:
                            acquired = f", acquired {timestamp}"
                    # Volumes removed by mriRemoveSteadyStateVolumes are not exported.
                    sessionInfo = (tuple(int(value) for value in dims[:3]), int(dims[3]) - len(session.mri.getDiscardedVolumes(record["scanIndex"])), tuple(float(value) for value in summary.get("voxelDims") or ()), summary.get("trSeconds"))
                    lines.append(f"      session: scan {record['scanIndex']} {scan.name.split(': ')[0]}{acquired} — {describe(*sessionInfo)}")
                else:
                    lines.append("      session: (none)")

                if folderInfo is None or sessionInfo is None:
                    lines.append("      ✗ only one side has this scan")
                    continue
                differences = []
                if folderInfo[0] != sessionInfo[0]: differences.append("size")
                if folderInfo[1] != sessionInfo[1]: differences.append(f"volumes {folderInfo[1]} vs {sessionInfo[1]}")
                if len(folderInfo[2]) != len(sessionInfo[2]) or not np.allclose(folderInfo[2], sessionInfo[2], atol=0.01): differences.append("voxel size")
                if folderInfo[3] is None or sessionInfo[3] is None or abs(folderInfo[3] - sessionInfo[3]) > 0.001: differences.append("TR")
                exported = manifestScans.get(series[position].name)
                if exported is not None:
                    if exported.get("scanUUID") == record["scanUUID"]: sameAcquisitions += 1
                    else: differences.append(f"different acquisition (exported from scan {exported.get('scanIndex')})")
                if differences: lines.append("      ✗ differs: " + ", ".join(differences))
                else:
                    matches += 1
                    lines.append("      ✓ matches")

            lines.append("")
            verdict = f"Summary: {matches} of {max(len(series), len(scans))} scans match in size, volumes, voxel size and TR."
            if manifest is not None: verdict += f" {sameAcquisitions} are the same acquisitions as this session's scans."
            else: verdict += " Acquisition times are not recorded in a folder made outside PGL."
            lines.append(verdict)
            return "\n".join(lines)

        ################################################################
        # Choose the session name from the override or the pglRuns
        ################################################################
        def _sessionName(self, session, runIndices=None):
            if self.sessionName is not None and self.sessionName.strip(): return self.sessionName.strip()
            runs = list(session.runs or [])
            # Prefer the runs matched to exported scans, and fall back to every run.
            indices = [index for index in (runIndices or []) if index is not None and 0 <= index < len(runs)] or range(len(runs))
            names = []
            for index in indices:
                name = (runs[index].experimentSettings.sessionName or "").strip()
                if name and name not in names: names.append(name)
            if len(names) > 1:
                raise ValueError(f"The pglRuns record different session names: {', '.join(names)}. Set sessionName to choose the mrTools session folder name.")
            if names: return names[0]
            # Runs without a session name fall back to the session labels.
            labels = (session.experimentName, session.subjectID)
            parts = [label.strip() for label in labels if label and label.strip()]
            if session.sessionID is not None: parts.append(f"session{session.sessionID}")
            return "_".join(parts)

        ################################################################
        # Find the export folder from the destination and session name
        ################################################################
        def _folderPath(self, session, runIndices=None):
            """Return the session folder path, whether or not it exists."""
            import re
            from pathlib import Path

            if not self.destination.strip() or "://" in self.destination or any(char in self.destination for char in ("\x00", "\n", "\r")):
                raise ValueError("Supply a local parent directory as destination.")
            parent = Path(self.destination).expanduser().resolve()
            if parent.exists() and not parent.is_dir():
                raise ValueError(f"Destination must be a directory: {parent}.")

            name = self._sessionName(session, runIndices)
            # A session label must remain a single folder name on the export filesystem.
            name = re.sub(r"[\\/:\x00-\x1f\x7f]", "_", name)
            if name in ("", ".", ".."): name = f"session-{session.uuid}"
            return parent / name

        # ==============================================================
        def _destinationDirectory(self, session, runIndices=None):
            """Return (folder, connect) after applying existingFolder."""
            import os

            directory = self._folderPath(session, runIndices)
            if not os.path.lexists(directory): return directory, False
            if self.existingFolder == "connect": return directory, True
            if self.existingFolder == "new": return self._nextFreeFolder(directory), False
            raise FileExistsError(
                f"Session folder already exists: {directory}. Configure exportToMLR with session=... to compare it and choose, "
                "or set existingFolder=\"connect\" to use it or existingFolder=\"new\" to export to a new numbered folder."
            )

        # ==============================================================
        def _connect(self, session, directory):
            """Record an existing mrTools folder as this session's export."""
            from .pglExternalTools import pglExternalTool
            from .pglPipeline import pglActionStatus

            if not (directory / "mrSession.mat").is_file():
                raise ValueError(f"{directory} has no mrSession.mat, so it is not an mrTools session. Set existingFolder=\"new\" to export to a new folder.")
            manifestPath = directory / "Etc" / "pglExport.json"
            productName = f"mrTools export at {directory}"
            previous = next((
                record["productID"] for entry in reversed(session.actionHistory)
                if entry.actionStatus == pglActionStatus.SUCCESS
                for record in entry.actionProducts
                if record.get("name") == productName and record.get("kind") == "mrToolsSession"
                and record.get("recordStatus") == "committed"
            ), None)
            self.registerProduct(
                productName, "mrToolsSession", session=session, supersedesProductID=previous,
                metadata={
                    "sessionDirectory": str(directory),
                    "connectedExisting": True,
                    "manifestPath": "Etc/pglExport.json" if manifestPath.is_file() else None,
                    "manifestIdentity": pglExternalTool._fileIdentity(manifestPath) if manifestPath.is_file() else None,
                },
            )
            session.mri.mlrDirectory = str(directory)
            pglMessages.message(f"Connected this session to the existing mrTools session at {directory}. Nothing was written to it.")
            return session

        ################################################################
        # Resolve matched scans and committed stages
        ################################################################
        def _plan(self, session):
            from .pglMRI import pglMRIData

            mri = session.mri
            if mri is None: raise ValueError("Attach MRI scans to the PGL session before exporting.")
            matches = dict(session.getScanRunMatches()) if session.scanRunCorrespondence is not None else {}
            if self.scanIndices is None and not matches:
                raise ValueError("No matched MRI scans. Match scans and runs in the session, or supply scanIndices explicitly.")
            scans = pglActionsMRI._selectAcquisitionScans(mri, list(matches) if self.scanIndices is None else self.scanIndices)
            stages, _ = mri._getCommittedImageStages()
            for number, record in enumerate(scans, 1):
                index = record["scanIndex"]
                acquisition = mri.scans[index]
                stage = pglMRIData._resolveImageStage(acquisition.uuid, stages)
                record.update({
                    "scanNumber": number,
                    "runIndex": matches.get(index),
                    "description": acquisition.name,
                    "stageID": stage["stageID"] if stage else f"acquisition:{acquisition.uuid}",
                })
            rawIndices = [scan["scanIndex"] for scan in scans if scan["stageID"].startswith("acquisition:")]
            if rawIndices and len(rawIndices) != len(scans):
                raise ValueError(f"Selected scans have mixed motion-correction status. Scans without a replacement: {rawIndices}. Correct those scans or choose a consistent subset.")

            excluded = {record["scanIndex"] for record in scans} | set(matches)
            return "Raw" if rawIndices else "motionComp", scans, self._planAnatomies(mri, excluded)

        ################################################################
        # Select explicit or labeled anatomies and retain human-readable names
        ################################################################
        def _planAnatomies(self, mri, excluded):
            import re
            from pathlib import Path

            if self.anatomyFile:
                if self.anatomyScanIndex is not None:
                    raise ValueError("Supply either anatomyFile or anatomyScanIndex.")
                path = Path(self.anatomyFile).expanduser().resolve(strict=True)
                return [(None, path, path.name)]

            index = self.anatomyScanIndex
            if index is not None and (not 0 <= index < len(mri.scans) or index in excluded):
                raise ValueError("Choose a valid anatomyScanIndex outside the functional scans and saved matches.")

            anatomyPattern = re.compile(r"(?<![a-z0-9])(?:t[12]w?|mp[-_ ]?rage|spgr|flair|bold[-_ ]*flash|anat(?:omy|omical)?)(?![a-z0-9])", re.IGNORECASE)
            indices = [index] if index is not None else [i for i in range(len(mri.scans)) if i not in excluded]
            anatomies = []
            for scanIndex in indices:
                scan = mri.scans[scanIndex]
                label, filename = scan._getScanLabel()
                descriptions = [scan.sidecar.get(key) for key in ("SeriesDescription", "ProtocolName")]
                labels = [value for value in (label, *descriptions, filename) if isinstance(value, str) and value.strip() and value != "(unlabeled)"]
                if index is not None or any(anatomyPattern.search(value) for value in labels):
                    anatomies.append((scanIndex, scan, labels[0] if labels else "anatomy"))
            if not anatomies:
                raise ValueError("No labeled anatomical scans were found. Supply anatomyScanIndex or anatomyFile.")
            return anatomies

        ################################################################
        # Copy one acquisition or anatomy while retaining its file encoding
        ################################################################
        @staticmethod
        def _copyNifti(source, directory, stem):
            import shutil
            from pathlib import Path

            if isinstance(source, Path):
                sourceName = source.name
            else:
                sourceName = source._backing.path if source._backing is not None else source.localPath
            if not sourceName.lower().endswith((".nii", ".nii.gz")):
                raise ValueError(f"{stem} needs an attached .nii or .nii.gz source.")
            suffix = ".nii.gz" if sourceName.lower().endswith(".nii.gz") else ".nii"
            path = directory / f"{stem}{suffix}"
            if isinstance(source, Path):
                shutil.copyfile(source, path)
            elif source.data is not None and source.localPath:
                # Opening the scan verifies (and, once, downloads) its local cached copy.
                shutil.copyfile(source.localPath, path)
            elif source.exportSource(path) is None:
                raise ValueError(f"Could not export MRI acquisition {source.name}. Check that its source is available.")
            # the scan's qform and sform (pglMRIScan.getTransforms, e.g. its sform after mriAlignToCanonical), not the file's own
            if not isinstance(source, Path): source.writeTransformsToFile(path)
            return path

        ################################################################
        # Read the geometry and timing mrInit needs from a staged NIfTI
        ################################################################
        @staticmethod
        def _readNifti(path, dimensions, *, skipOtherDimensions=False):
            import nibabel as nib
            import numpy as np

            image = nib.load(str(path))
            singletonVolume = dimensions == 3 and len(image.shape) == 4 and image.shape[3] == 1
            validDimensions = len(image.shape) == dimensions or singletonVolume
            if not validDimensions and skipOtherDimensions: return None
            if not isinstance(image, nib.Nifti1Image) or not validDimensions or min(image.shape) < 1:
                raise ValueError(f"{path.name} must be a nonempty {dimensions}D NIfTI-1 image for mrTools.")
            if not np.isfinite(image.affine).all() or not np.linalg.det(image.affine[:3, :3]):
                raise ValueError(f"{path.name} has invalid spatial geometry.")
            if dimensions == 3: return image

            # mrInit reads timing from the actual file and prompts for an unusual TR.
            _, units = image.header.get_xyzt_units()
            scale = {"sec": 1.0, "msec": 0.001, "usec": 0.000001}.get(units)
            trSeconds = image.header.get_zooms()[3] * scale if scale is not None else None
            mrInitTR = trSeconds / 10 if units == "usec" else trSeconds
            if mrInitTR is None or not 0.01 <= mrInitTR <= 100:
                raise ValueError(f"{path.name} needs a NIfTI header TR that mrInit accepts without prompting. Check its time units and TR.")
            return image, float(trSeconds)

        ################################################################
        # Reconstruct the stored corrected tensor in original voxel order
        ################################################################
        @classmethod
        def _writeCorrected(cls, mri, record, path, workingDirectory):
            import base64
            from tempfile import TemporaryFile

            import nibabel as nib
            import numpy as np

            index = record["scanIndex"]
            matrix = mri.getDataMatrix(index, stageID=record["stageID"])
            if matrix is None: raise ValueError(f"Scan {index} has no retained corrected matrix.")
            try:
                replacement = matrix.provenance["sourceProvenance"]
                if replacement.get("sourceProvenance", {}).get("operation") != "motionCorrection":
                    raise ValueError(f"Scan {index}'s current image stage is not a motion-correction result. Choose an original or motion-corrected run set.")
                data = matrix.requireData()
                metadata = data.attrs["pglMRI"]
                spatialShape = tuple(metadata["spatialShape"])
                affine = np.asarray(metadata["affine"])
                tr = metadata["trSeconds"]
                if tr is None: raise ValueError(f"Scan {index}'s corrected matrix has no TR. Check the acquisition metadata.")

                snapshot = metadata["nifti"]
                headerType = nib.Nifti1Header if snapshot["niftiVersion"] == 1 else nib.Nifti2Header
                headerBytes = snapshot.get("workingHeader") or snapshot.get("raw")
                if not headerBytes: raise ValueError(f"Scan {index}'s corrected matrix is missing its NIfTI header snapshot.")
                header = headerType(base64.b64decode(headerBytes["header"]))
                if not np.allclose(header.get_best_affine(), affine, rtol=0, atol=1e-6):
                    raise ValueError(f"Scan {index}'s corrected affine disagrees with its recorded NIfTI geometry.")
                outputHeader = nib.Nifti1Header.from_header(header)
                outputHeader.set_data_dtype(np.float32)
                spatialUnits, _ = header.get_xyzt_units()
                outputHeader.set_xyzt_units(spatialUnits, "sec")

                # Disk-backed storage keeps peak memory bounded by one volume.
                volumeCount = data.sizes["volume"]
                with TemporaryFile(dir=workingDirectory) as scratch:
                    shape = (*spatialShape, volumeCount)
                    buffer = np.memmap(scratch, dtype=np.float32, mode="w+", shape=shape, order="F")
                    for volume in range(volumeCount):
                        buffer[..., volume] = np.asarray(data.data[:, volume]).reshape(spatialShape, order="C")
                    image = nib.Nifti1Image(buffer, affine, header=outputHeader)
                    # the scan's qform and sform (pglMRIScan.getTransforms): corrected images keep the acquisition grid
                    mri.scans[index].writeTransforms(image)
                    image.header.set_zooms((*header.get_zooms()[:3], tr))
                    image.header.set_slope_inter(1, 0)
                    nib.save(image, str(path))
                    del image, buffer

                exported, exportedTR = cls._readNifti(path, 4)
                if exported.shape != shape or not np.allclose(exported.affine, mri.scans[index].getTransforms()["affine"], rtol=0, atol=1e-5) or not np.isclose(exportedTR, tr):
                    raise ValueError(f"Scan {index}'s exported geometry or TR disagrees with the corrected matrix.")
                return exported, exportedTR, list(metadata["volumeIndices"])
            finally:
                matrix.close()

        ################################################################
        # Write the pooled, one-based mrTools stimvols for a matched scan
        ################################################################
        def _writeStimVolumes(self, session, record, etc):
            import numpy as np
            from scipy.io import savemat

            from .pglExternalTools import pglExternalTool
            from .pglMRI import pglMRINiftiMetadata

            runIndex = record["runIndex"]
            if not self.exportStimVolumes or runIndex is None: return None
            label = f"Scan {record['scanIndex']}, run {runIndex}"
            run = session.runs[runIndex]
            indices = record["volumeIndices"]
            if any(right != left + 1 for left, right in zip(indices, indices[1:])):
                pglMessages.warning(f"{label}: stimulus timing requires consecutive volumes in acquisition order. Export a contiguous stage to include it.", level=1)
                return None

            try:
                info = run.getTrialsInfo(taskName=self.taskName, segmentNum=self.segmentNum, groupAll=True)
                if info is None:
                    raise ValueError("No usable task or segment was found. Check taskName and segmentNum.")
                # Blank trials are the pooled trials with blanks minus those without.
                # Leading and trailing blanks (before the first or after the last
                # stimulus) are left out, keeping only blanks between stimuli.
                allInfo = run.getTrialsInfo(taskName=self.taskName, segmentNum=self.segmentNum, groupAll=True, includeBlank=True)
                stimulusTrials = set(int(trial) for trial in info.trialNums[0])
                firstStimulus, lastStimulus = (min(stimulusTrials), max(stimulusTrials)) if stimulusTrials else (0, -1)
                blankOnsets = [(volume, timestamp) for trial, volume, timestamp in zip(allInfo.trialNums[0], allInfo.volumes[0], allInfo.onsetTimestamps[0]) if int(trial) not in stimulusTrials and firstStimulus < int(trial) < lastStimulus]
                data = run.data
                if data is None: raise ValueError("The matched run has no recorded volume triggers.")
                triggerTimes = [event.timestamp for event in data.events if event.type == "volumeTrigger"]
                if record["stageID"].startswith("acquisition:"):
                    nAcquired = record["acquiredVolumeCount"]
                else:
                    scan = session.mri.scans[record["scanIndex"]]
                    snapshot = scan.sourceMetadata.get("nifti")
                    if snapshot is None:
                        snapshot = pglMRINiftiMetadata.readBacking(scan._backing) if scan._backing is not None else pglMRINiftiMetadata.read(scan.localPath)
                    nAcquired = snapshot["fields"]["dim"][4]
                # Leading volumes removed with their triggers still count as acquired.
                triggerOffset = run.getDiscardedVolumeCount()
                if len(triggerTimes) + triggerOffset != nAcquired:
                    raise ValueError(
                        f"Found {len(triggerTimes)} behavioral triggers (plus {triggerOffset} removed) for {nAcquired} acquired volumes. "
                        "Check the scan/run match and trigger log."
                    )
            except (KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
                pglMessages.warning(f"{label}: stimulus timing unavailable. {error}", level=1)
                return None

            rows = {volume: index for index, volume in enumerate(indices, 1)}
            halfTR = record["trSeconds"] / 2

            # ==============================================================
            def onsetVolumes(onsets):
                """One-based exported volumes of onsets inside the scan; duplicates combined."""
                kept = [
                    rows[volume + triggerOffset] for volume, timestamp in onsets
                    if volume is not None and volume + triggerOffset in rows and triggerTimes[0] - halfTR <= timestamp < triggerTimes[-1] + halfTR
                ]
                return sorted(set(kept)), len(onsets) - len(kept), len(kept) - len(set(kept))

            stimVolumes, outsideCount, coincidentCount = onsetVolumes(list(zip(info.volumes[0], info.onsetTimestamps[0])))
            blankVolumes, blankOutside, blankCoincident = onsetVolumes(blankOnsets)
            if outsideCount or coincidentCount:
                pglMessages.warning(
                    f"{label}: excluded {outsideCount} onsets outside the exported scan and combined "
                    f"{coincidentCount} onsets that share a volume.", level=1,
                )
            if blankOutside or blankCoincident:
                pglMessages.warning(f"{label}: excluded {blankOutside} blank trials outside the exported scan and combined {blankCoincident} that share a volume.", level=1)

            # ==============================================================
            def cells(values):
                """A MATLAB 1xN cell array."""
                array = np.empty((1, len(values)), dtype=object)
                for position, value in enumerate(values): array[0, position] = value
                return array

            # Conditions are skipped when empty, so a run without blanks has no "blank" condition.
            row = lambda values: np.asarray(values, dtype=np.float64).reshape(1, -1)
            variables = {"stimulusVsBlank": [("stimulus", stimVolumes), ("blank", blankVolumes)], "allStimuli": [("stimulus", stimVolumes)]}
            variables = {name: [(condition, values) for condition, values in conditions if values] for name, conditions in variables.items()}
            path = etc / f"stimvols-scan-{record['scanNumber']:04d}.mat"
            condition = info.groupNames[0]
            savemat(path, {
                "stimvol": cells([row(stimVolumes)]),
                "stimNames": cells([condition]),
                "variables": {name: {"stimvol": cells([row(values) for _, values in conditions]), "stimNames": cells([name for name, _ in conditions])} for name, conditions in variables.items()},
            })
            return {
                "variables": [{"name": name, "stimNames": [condition for condition, _ in conditions], "counts": [len(values) for _, values in conditions]} for name, conditions in variables.items()],
                "blankCount": len(blankVolumes),
                "filename": path.name,
                "condition": condition,
                "taskName": info.taskName,
                "segmentNum": info.segmentNum,
                "onsetCount": len(stimVolumes),
                "blankTrialCount": len(info.omittedTrialNums["blankStimulus"]),
                "missingSegmentCount": len(info.omittedTrialNums["missingSegmentStart"]),
                "outsideScanCount": outsideCount,
                "coincidentOnsetCount": coincidentCount,
                **pglExternalTool._fileIdentity(path),
            }

        ################################################################
        # Initialize and reopen the staged session in isolated MATLAB
        ################################################################
        @staticmethod
        def _initialize(staging, matlab):
            pglActionsMRI._runMLRBatch(staging, matlab, "initializeMrTools.m", """
assert(~isempty(which('mrInit')), 'mrInit is unavailable. Configure the mrTools directory in PGL.');
cd('session');
manifest = jsondecode(fileread(fullfile('Etc', 'pglExport.json')));
runs = manifest.scans;
groupParams.name = {runs.filename};
groupParams.description = {runs.description};
groupParams.totalFrames = [runs.volumeCount];
groupParams.nFrames = [runs.volumeCount];
groupParams.junkFrames = zeros(1, numel(runs));
sessionParams = struct('description', manifest.description, 'subject', manifest.subject, ...
    'operator', '', 'magnet', '', 'coil', '', 'pulseSequence', '', 'pulseSequenceText', '');
mrInit(sessionParams, groupParams, 'makeReadme=0');
assert(isfile('mrSession.mat'), 'mrInit did not create mrSession.mat.');

view = newView('Volume');
assert(~isempty(view), 'mrTools could not open the staged session.');
if strcmp(manifest.group, 'motionComp')
    view = viewSet(view, 'renameGroup', 'motionComp', 1);
end
for scan = 1:numel(runs)
    params = viewGet(view, 'scanParams', scan, 1);
    params.originalGroupName = {manifest.group};
    params.framePeriod = runs(scan).trSeconds;
    params.niftiHdr.hdr_name = fullfile(manifest.group, 'TSeries', runs(scan).filename);
    params.niftiHdr.img_name = params.niftiHdr.hdr_name;
    view = viewSet(view, 'scanParams', params, scan, 1);
    if ~isempty(runs(scan).stimulusTiming)
        view = viewSet(view, 'stimFileName', runs(scan).stimulusTiming.filename, scan, 1);
    end
end
saveSession(0);

[~, groups] = loadSession(pwd);
assert(numel(groups) == 1 && strcmp(groups.name, manifest.group), 'mrTools group verification failed.');
assert(numel(groups.scanParams) == numel(runs), 'mrTools scan count verification failed.');
for scan = 1:numel(runs)
    params = groups.scanParams(scan);
    assert(strcmp(params.fileName, runs(scan).filename), 'mrTools scan order verification failed.');
    assert(params.totalFrames == runs(scan).volumeCount && params.nFrames == runs(scan).volumeCount, ...
        'mrTools frame count verification failed.');
    assert(abs(params.framePeriod - runs(scan).trSeconds) < 1e-7, 'mrTools TR verification failed.');
    assert(isfile(fullfile(manifest.group, 'TSeries', params.fileName)), 'mrTools time series is missing.');
    timing = runs(scan).stimulusTiming;
    if ~isempty(timing)
        assert(isequal(groups.auxParams(scan).stimFileName, timing.filename), 'The stimulus link did not persist in mrSession.mat.');
        view = viewSet(view, 'curScan', scan);
        stimfiles = viewGet(view, 'stimFile', scan, 1);
        [volumes, names] = getStimvol(view);
        assert(iscell(stimfiles) && numel(stimfiles) == 1 && strcmp(stimfiles{1}.filetype, 'stimvol'), ...
            'mrTools could not load the linked stimulus file.');
        assert(isequal(names, {timing.condition}) && numel(volumes{1}) == timing.onsetCount ...
            && isequal(volumes{1}, stimfiles{1}.stimvol{1}), 'mrTools changed the linked stimulus condition or volumes.');
        % Each stimvol variable, when this mrTools supports them.
        if isfield(timing, 'variables') && ~isempty(timing.variables) && ~isempty(strfind(fileread(which('getStimvol')), 'variables'))
            for variable = reshape(timing.variables, 1, [])
                [volumes, names] = getStimvol(view, variable.name);
                expectedNames = cellstr(variable.stimNames);
                assert(isequal(reshape(names, 1, []), reshape(expectedNames, 1, [])), 'mrTools returned conditions %s for variable %s.', strjoin(names, ', '), variable.name);
                assert(isequal(cellfun(@numel, volumes(:))', variable.counts(:)'), 'mrTools returned different event counts for variable %s.', variable.name);
            end
            fprintf('PGL verified stimvol variables for scan %i\\n', scan);
        end
    end
end
for anatomyIndex = 1:numel(manifest.anatomies)
    filename = manifest.anatomies(anatomyIndex).filename;
    [anatomy, header] = mlrImageLoad(fullfile('Anatomy', filename));
    assert(~isempty(anatomy) && ~isempty(header), 'mrTools could not load the exported anatomy %s.', filename);
end
fprintf('PGL_MRTOOLS_EXPORT_VERIFIED\\n');
""", "PGL_MRTOOLS_EXPORT_VERIFIED")

        ################################################################
        # Publish the verified session without replacing an existing target
        ################################################################
        @staticmethod
        def _publish(stagedSession, destination):
            # Reserve the name exclusively and publish mrSession.mat last.
            destination.mkdir()
            moved = []
            try:
                paths = sorted(stagedSession.iterdir(), key=lambda path: path.name == "mrSession.mat")
                for path in paths:
                    path.rename(destination / path.name)
                    moved.append(path)
            except BaseException:
                for path in reversed(moved):
                    (destination / path.name).rename(path)
                destination.rmdir()
                raise

        ################################################################
        # Run the export through the ordinary PGL action runner
        ################################################################
        def _run(self, session):
            import json
            import re
            from pathlib import Path
            from tempfile import TemporaryDirectory

            import nibabel as nib

            from .pglExternalTools import pglExternalTool, pglMATLAB, pglToolSetupError
            from .pglPipeline import pglActionStatus

            try:
                group, scans, anatomies = self._plan(session)
                destination, connect = self._destinationDirectory(session, [record["runIndex"] for record in scans])
                if connect: return self._connect(session, destination)
                matlab = pglMATLAB()
                matlab._requireAvailable()
                destination.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(prefix=".pgl-mrtools-", dir=destination.parent) as temporary:
                    staging = Path(temporary)
                    stagedSession = staging / "session"
                    timeSeries = stagedSession / "Raw" / "TSeries"
                    anatomyDirectory = stagedSession / "Anatomy"
                    etc = stagedSession / "Etc"
                    for directory in (timeSeries, anatomyDirectory, etc):
                        directory.mkdir(parents=True)

                    automaticAnatomies = self.anatomyScanIndex is None and not self.anatomyFile
                    anatomyRecords = []
                    for scanIndex, anatomy, label in anatomies:
                        name = re.sub(r"\.nii(?:\.gz)?$", "", label, flags=re.IGNORECASE)
                        stem = re.sub(r"[^A-Za-z0-9-]+", "_", name).strip("_-")[:180] or "anatomy"
                        if scanIndex is not None: stem += f"_scan{scanIndex}"
                        path = self._copyNifti(anatomy, anatomyDirectory, stem)
                        if self._readNifti(path, 3, skipOtherDimensions=automaticAnatomies) is None:
                            pglMessages.warning(f"Skipping anatomy candidate {label} at scan {scanIndex}. It contains multiple volumes or lacks three spatial dimensions.", level=1)
                            path.unlink()
                            continue
                        anatomyRecords.append({"filename": path.name, "scanIndex": scanIndex, "scanUUID": getattr(anatomy, "uuid", None)})
                    if not anatomyRecords:
                        raise ValueError("No anatomical volumes could be exported. Supply a 3D anatomyScanIndex or anatomyFile.")
                    for record in scans:
                        stem = f"scan-{record['scanNumber']:04d}"
                        pglMessages.message(f"Exporting MRI scan {record['scanIndex']} to {group}/TSeries")
                        if group == "Raw":
                            path = self._copyNifti(session.mri.scans[record["scanIndex"]], timeSeries, stem)
                            image, tr = self._readNifti(path, 4)
                            record["acquiredVolumeCount"] = image.shape[3]
                            indices = list(range(image.shape[3]))
                            # Rewrite without volumes removed by mriRemoveSteadyStateVolumes.
                            discarded = set(session.mri.getDiscardedVolumes(record["scanIndex"]))
                            if discarded:
                                indices = [index for index in indices if index not in discarded]
                                if indices != list(range(indices[0], indices[-1] + 1)):
                                    raise ValueError(f"Scan {record['scanIndex']}: removed volumes must be leading volumes to export.")
                                # The slicer reads the kept volumes into memory before the file is replaced.
                                nib.save(image.slicer[..., indices[0]:indices[-1] + 1], str(path))
                                image, tr = self._readNifti(path, 4)
                        else:
                            path = timeSeries / f"{stem}.nii"
                            image, tr, indices = self._writeCorrected(session.mri, record, path, staging)
                        record.update({
                            "filename": path.name,
                            "volumeCount": image.shape[3],
                            "volumeIndices": indices,
                            "trSeconds": tr,
                        })
                        record["stimulusTiming"] = self._writeStimVolumes(session, record, etc)
                    manifestPath = etc / "pglExport.json"
                    manifestPath.write_text(json.dumps({
                        "schemaVersion": 2,
                        "group": group,
                        "subject": session.subjectID or "",
                        "description": session.description or session.experimentName or "",
                        "scans": scans,
                        "anatomies": anatomyRecords,
                    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                    self._initialize(staging, matlab)
                    productName = f"mrTools export at {destination}"
                    previous = next((
                        record["productID"] for entry in reversed(session.actionHistory)
                        if entry.actionStatus == pglActionStatus.SUCCESS
                        for record in entry.actionProducts
                        if record.get("name") == productName and record.get("kind") == "mrToolsSession"
                        and record.get("recordStatus") == "committed"
                    ), None)
                    self.registerProduct(
                        productName, "mrToolsSession", session=session, supersedesProductID=previous,
                        metadata={
                            "sessionDirectory": str(destination),
                            "manifestPath": "Etc/pglExport.json",
                            "manifestIdentity": pglExternalTool._fileIdentity(manifestPath),
                        },
                    )
                    self._publish(stagedSession, destination)
                    session.mri.mlrDirectory = str(destination)
            except pglToolSetupError:
                raise
            except (ValueError, OSError, RuntimeError) as error:
                self.setError(errorString=f"Could not export an mrTools session. {error}")
                return

            pglMessages.message(f"Exported mrTools session to {destination}")
            return session

    ################################################################
    # Export the session's MRI data as a BIDS dataset
    ################################################################
    class exportBIDS(pglAction):
        """Export this session's MRI scans and trial events as a BIDS dataset.

        Writes into destination, a BIDS dataset folder that is created if
        missing (its parent must exist). Other subjects and sessions already
        in the dataset are kept; an existing folder for this subject and
        session is never replaced, so the export stops instead.

        sub-<subject>/ses-<session>/:
            func/: each scan matched to a run (session.getScanRunMatches()), as
                _task-<task>_run-<NN>_bold.nii.gz with its JSON sidecar
                (TaskName and RepetitionTime added) and _events.tsv. Volumes
                removed by mriRemoveSteadyStateVolumes are left out and the
                sidecar's NumberOfVolumesDiscardedByUser records them.
                Events: onset in seconds from the first exported volume
                (negative before it), duration from the task's fixed segment
                length (n/a otherwise), trial_type (stimulus name, or "blank"),
                trial_number and stim_id. Onsets are the start of segmentNum,
                or trial START when segmentNum=None.
            anat/: anatomical scans found by name (or anatomyScanIndices):
                MP2RAGE parts as inv-1/inv-2_MP2RAGE, UNIT1 and T1map, other
                scans as T1w, T2w or FLAIR. When the inversion images lack the
                metadata BIDS requires for MP2RAGE (RepetitionTimeExcitation,
                RepetitionTimePreparation, NumberShots and others, which
                dcm2niix usually does not write), the UNI image is exported as
                _acq-mp2rage_T1w and the inversion images and T1 map are left
                out with a warning.
            fmap/: reverse phase-encode and spin-echo EPI scans as
                _acq-<se|bold>_dir-<XX>_epi, with IntendedFor listing the runs
                closest in acquisition order. Needs PhaseEncodingDirection in
                the sidecars, which scans converted from DICOM have.
        derivatives/pgl/ (derivatives=True): the current motion-corrected
            images as _desc-preproc_bold.nii and AFNI motion parameters as
            _desc-motion_timeseries.tsv. Slow when images are stored remotely.

        dataset_description.json, README, participants.tsv and
        task-<task>_events.json are created when missing; participants.tsv
        gains this subject. authors and license go into
        dataset_description.json (added to an existing one if it lacks them).
        The events description names the PGL version that ran each task. Files are written to a hidden staging folder and
        moved into place only after every file was written.

        Usage:
            session.exportBIDS("~/data/bids/nsd-mini")
            session.exportBIDS("~/data/bids/nsd-mini", derivatives=True)
        Validate with: deno run -A jsr:@bids/validator ~/data/bids/nsd-mini
        """

        destination = Unicode("", help="BIDS dataset folder; created if missing (its parent must exist)")
        subjectLabel = Unicode(default_value=None, allow_none=True, help="BIDS subject label; None uses the session subject ID without punctuation")
        sessionLabel = Unicode(default_value=None, allow_none=True, help="BIDS session label; None uses the acquisition date as YYYYMMDD")
        outputLabel = Unicode("BIDS dataset export", help="Readable title of the product, shown in the database viewer's history. outputName stays the name session.getProduct() selects it by.")
        scanIndices = List(Int(min=0), default_value=None, allow_none=True, textList=True, help="Matched functional scans to export; None exports every matched scan")
        taskName = Unicode(default_value=None, allow_none=True, help="Behavioral task for the events; None uses each run's main task")
        segmentNum = Int(default_value=0, min=0, allow_none=True, help="Zero-based segment whose start is each event onset; None uses trial START")
        anatomy = Bool(True, help="Export anatomical scans to anat/")
        anatomyScanIndices = List(Int(min=0), default_value=None, allow_none=True, textList=True, help="Anatomical scans to export; None finds them by name")
        fieldMaps = Bool(True, help="Export reverse phase-encode and spin-echo EPI scans to fmap/")
        derivatives = Bool(False, help="Also export the current motion-corrected images and motion parameters to derivatives/pgl")
        authors = List(Unicode(), default_value=None, allow_none=True, help="Dataset authors for dataset_description.json, one name per entry")
        license = Unicode(default_value=None, allow_none=True, help="Dataset license for dataset_description.json, for example 'CC0' or 'PDDL'")

        bidsVersion = "1.10.0"

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.version = "1.0"
            self._summary = None

        ################################################################
        # Configure and print the plan
        ################################################################
        def configure(self, *, session=None, **kwargs) -> None:
            super().configure(session=session, **kwargs)
            if session is None: return
            try:
                plan = self._plan(session)
            except (TypeError, ValueError) as error:
                pglMessages.warning(f"exportBIDS: {error}")
                return
            self._printPlan(plan)

        ################################################################
        # Decide every file to write, without writing anything
        ################################################################
        def _plan(self, session):
            import re
            from datetime import datetime
            from pathlib import Path

            from .pglSession import pglSession

            if not isinstance(session, pglSession): raise TypeError("Supply a pglSession.")
            if not self.destination.strip(): raise ValueError("Supply the BIDS dataset folder, for example session.exportBIDS('~/data/bids/myStudy').")
            root = Path(self.destination).expanduser().absolute()
            if not root.parent.is_dir(): raise ValueError(f"The parent folder {root.parent} does not exist. Create it first.")
            if root.exists() and not root.is_dir(): raise ValueError(f"{root} exists and is not a folder.")
            description = root / "dataset_description.json"
            if root.is_dir() and any(root.iterdir()) and not description.is_file():
                raise ValueError(f"{root} is not empty and has no dataset_description.json, so it is not a BIDS dataset. Choose an empty or new folder.")
            if session.mri is None or not session.mri.scans: raise ValueError("The session has no MRI scans.")
            matches = session.getScanRunMatches() if session.scanRunCorrespondence is not None else []
            if not matches:
                raise ValueError("No MRI scans are matched to behavioral runs, so the functional runs and their events are unknown. Match them first with pglActionsMRI.matchScansToRuns or session.setScanRunMatches().")

            # Labels: letters and digits only.
            clean = lambda text: re.sub(r"[^A-Za-z0-9]", "", str(text or ""))
            subject = clean(self.subjectLabel if self.subjectLabel is not None else session.subjectID)
            if not subject: raise ValueError("The session has no subject ID. Supply subjectLabel.")
            if self.sessionLabel is not None: sessionLabel = clean(self.sessionLabel)
            else:
                acquired = session.info().get("acquisitionDateTime")
                sessionLabel = datetime.fromisoformat(acquired).strftime("%Y%m%d") if acquired else ""
            if not sessionLabel: raise ValueError("The acquisition date is unknown. Supply sessionLabel.")
            prefix = f"sub-{subject}_ses-{sessionLabel}"
            sessionPath = Path(f"sub-{subject}") / f"ses-{sessionLabel}"
            if (root / sessionPath).exists():
                raise ValueError(f"{root / sessionPath} already exists. Export to another dataset folder, choose another sessionLabel, or remove that folder first.")
            derivativesPath = Path("derivatives") / "pgl" / sessionPath
            if self.derivatives and (root / derivativesPath).exists():
                raise ValueError(f"{root / derivativesPath} already exists. Remove it first, or export without derivatives.")

            scans = list(session.mri.scans)
            byScan = dict(matches)
            selected = sorted(byScan) if self.scanIndices is None else sorted(self.scanIndices)
            unmatched = [index for index in selected if index not in byScan]
            if unmatched: raise ValueError(f"Scan(s) {unmatched} are not matched to a run. Matched scans: {sorted(byScan)}.")
            label = lambda index: " ".join((scans[index].name or f"Scan {index}").split(": ")[0].split())

            # Functional runs, numbered within each task in acquisition order.
            func, runCounts = [], {}
            for scanIndex in selected:
                runIndex = byScan[scanIndex]
                run = session.runs[runIndex]
                events, taskName = self._events(run)
                task = clean(taskName)
                if not task: raise ValueError(f"Run {runIndex}: the task name {taskName!r} has no letters or digits.")
                runCounts[task] = runCounts.get(task, 0) + 1
                stem = f"{prefix}_task-{task}_run-{runCounts[task]:02d}"
                func.append({"scanIndex": scanIndex, "runIndex": runIndex, "name": label(scanIndex), "taskName": taskName, "task": task, "stem": stem, "pglVersion": str(getattr(run.data, "pglVersion", "") or ""), "path": str(sessionPath / "func" / f"{stem}_bold"), "discarded": session.mri.getDiscardedVolumes(scanIndex), "events": events})

            # Anatomy found by name, or the scans given.
            anat, notes = [], []
            if self.anatomy:
                candidates = self.anatomyScanIndices if self.anatomyScanIndices is not None else [index for index in range(len(scans)) if index not in byScan]
                counts = {}
                for scanIndex in candidates:
                    if not 0 <= scanIndex < len(scans): raise ValueError(f"anatomyScanIndices {scanIndex} is out of range.")
                    kind = self._classifyAnatomy(scans[scanIndex])
                    if kind is None:
                        if self.anatomyScanIndices is None: continue
                        kind = ("T1w", ())
                        notes.append(f"Scan {scanIndex} ({label(scanIndex)}) was not recognized as an anatomy type; exporting it as T1w.")
                    counts[kind] = counts.get(kind, 0) + 1
                    anat.append({"scanIndex": scanIndex, "name": label(scanIndex), "kind": kind})
                seen = {}
                for record in anat:
                    suffix, entities = record["kind"]
                    run = ""
                    if counts[record["kind"]] > 1:
                        seen[record["kind"]] = seen.get(record["kind"], 0) + 1
                        run = f"_run-{seen[record['kind']]:02d}"
                    record["stem"] = f"{prefix}{''.join(f'_{key}-{value}' for key, value in entities)}{run}_{suffix}"
                    record["path"] = str(sessionPath / "anat" / record["stem"])

            # Without the metadata BIDS requires for MP2RAGE, export UNI as T1w only.
            required = ("InversionTime", "FlipAngle", "MagneticFieldStrength", "RepetitionTimeExcitation", "RepetitionTimePreparation", "NumberShots")
            inversions = [record for record in anat if record["kind"][0] == "MP2RAGE"]
            missing = sorted({key for record in inversions for key in required if key not in self._sidecar(scans[record["scanIndex"]])})
            if missing:
                dropped = [record for record in anat if record["kind"][0] in ("MP2RAGE", "T1map")]
                for record in anat:
                    if record["kind"][0] == "UNIT1":
                        record["kind"] = ("T1w", (("acq", "mp2rage"),))
                        record["stem"] = f"{prefix}_acq-mp2rage_T1w"
                        record["path"] = str(sessionPath / "anat" / record["stem"])
                anat = [record for record in anat if record not in dropped]
                notes.append(f"The MP2RAGE inversion images lack required BIDS metadata ({', '.join(missing)}), so the UNI image is exported as acq-mp2rage_T1w and scan(s) {[record['scanIndex'] for record in dropped]} are left out.")

            # Field maps: reverse phase-encode and spin-echo EPIs on the functional grid.
            fmap, skippedFieldMaps = [], []
            if self.fieldMaps:
                fmap, skippedFieldMaps = self._planFieldMaps(session, func, {record["scanIndex"] for record in anat} | set(byScan), prefix, sessionPath, label)

            # Derivatives: current motion-corrected stages.
            derived, derivedNote = [], None
            if self.derivatives:
                derived, derivedNote = self._planDerivatives(session, func, derivativesPath)

            return {"root": root, "subject": subject, "session": sessionLabel, "sessionPath": sessionPath, "derivativesPath": derivativesPath, "func": func, "anat": anat, "fmap": fmap, "skippedFieldMaps": skippedFieldMaps, "derivatives": derived, "derivativesNote": derivedNote, "notes": notes, "newDataset": not description.is_file()}

        # ==============================================================
        def _events(self, run):
            """Return the run's events rows (onset from its first kept volume) and the task name."""
            import math

            from .pglImage import blankStimulusNum

            info = run.getTrialsInfo(taskName=self.taskName, segmentNum=self.segmentNum, includeBlank=True)
            grouped = info is not None
            if not grouped: info = run.getTrialsInfo(taskName=self.taskName, segmentNum=self.segmentNum, groupAll=True)
            if info is None: raise ValueError(f"Run {run.experimentSettings.runName if run.experimentSettings else ''}: no task with trials was found. Check taskName.")
            triggers = [float(event.timestamp) for event in run.data.events if event.type == "volumeTrigger"]
            if not triggers: raise ValueError("A matched run has no volume triggers, so event onsets cannot be referenced to the scan.")

            duration = "n/a"
            if self.segmentNum is not None:
                try:
                    duration, _ = pglActionsMRI.GLMsingle()._resolveStimDuration(run, info, self.segmentNum, None)
                except ValueError:
                    duration = "n/a"

            # TSV cells: no tabs or newlines, n/a when empty.
            cell = lambda value: " ".join(str(value).split()) or "n/a"
            rows = []
            for group in range(info.nGroups):
                stimulusID = info.stimulusIds[group] if grouped else None
                trialType = "blank" if grouped and info.stimulusNums[group] == blankStimulusNum else str(info.groupNames[group]) if grouped else "trial"
                for trialNum, timestamp in zip(info.trialNums[group], info.onsetTimestamps[group]):
                    if not math.isfinite(timestamp): continue
                    rows.append({"onset": timestamp - triggers[0], "duration": duration, "trial_type": cell(trialType), "trial_number": int(trialNum), "stim_id": cell(stimulusID) if stimulusID is not None else "n/a"})
            rows.sort(key=lambda row: (row["onset"], row["trial_number"]))
            return rows, info.taskName

        # ==============================================================
        @staticmethod
        def _sidecar(scan):
            """Return the scan's sidecar, opening its file so the neighboring JSON is read."""
            scan.data
            return dict(scan.sidecar)

        # ==============================================================
        @staticmethod
        def _classifyAnatomy(scan):
            """Return (suffix, ((entity, value), ...)) for a recognized 3D anatomy, or None."""
            import re

            dims = scan.getScanSummary(readHeaders=False)["scanDims"]
            if dims is None or (len(dims) > 3 and dims[3] > 1) or min(dims[:3]) < 32: return None
            text = " ".join(str(value) for value in (scan.name, scan.sidecar.get("SeriesDescription"), scan.sidecar.get("ProtocolName")) if value).lower()
            if re.search(r"scout|localizer|b1map|flash", text): return None
            return pglActionsMRI.exportBIDS._anatomyKindFromText(text)

        # ==============================================================
        @staticmethod
        def _anatomyKindFromText(text):
            """Return (suffix, ((entity, value), ...)) for an anatomy recognized by its lowercase name text (scan name, series
            description, protocol), or None. Also used to find the scan a brain mask is computed in (mriBrainMaskAFNI)."""
            import re

            if "mp2rage" in text:
                if re.search(r"inv-?1(?![0-9])", text): return ("MP2RAGE", (("inv", "1"),))
                if re.search(r"inv-?2(?![0-9])", text): return ("MP2RAGE", (("inv", "2"),))
                if re.search(r"uni", text): return ("UNIT1", ())
                if re.search(r"t1_?images|t1_?map", text): return ("T1map", ())
                return None
            if re.search(r"flair", text): return ("FLAIR", ())
            if re.search(r"t2w|t2_space|space_t2|(?<![a-z0-9])t2(?![a-z0-9*])", text): return ("T2w", ())
            if re.search(r"t1w|mprage|spgr|(?<![a-z0-9])t1(?![a-z0-9])", text): return ("T1w", ())
            return None

        # ==============================================================
        @staticmethod
        def _planFieldMaps(session, func, excluded, prefix, sessionPath, label):
            """Return (field-map records, skipped scans with reasons)."""
            import re

            import numpy as np

            scans = list(session.mri.scans)
            if not func: return [], []
            funcShape = scans[func[0]["scanIndex"]].getScanSummary(readHeaders=False)["scanDims"][:3]
            pattern = re.compile(r"rev_?pe|reverse|topup|fmap|field_?map|pepolar|ep2d_se|spin_?echo|(?<![a-z0-9])se(?![a-z0-9])", re.IGNORECASE)
            candidates = [index for index in range(len(scans)) if index not in excluded and pattern.search(label(index)) and list(scans[index].getScanSummary(readHeaders=False)["scanDims"][:3]) == list(funcShape)]
            records, skipped = [], []
            for scanIndex in candidates:
                scan = scans[scanIndex]
                scan.data   # resolves the sidecar
                qform = scan.getTransforms()["qform"]
                direction = scan.sidecar.get("PhaseEncodingDirection")
                if not isinstance(direction, str) or direction.rstrip("-") not in ("i", "j", "k"):
                    skipped.append({"scanIndex": scanIndex, "name": label(scanIndex), "reason": "no PhaseEncodingDirection in its sidecar"})
                    continue
                # Direction label from where phase encoding points in RAS space.
                axis = "ijk".index(direction[0])
                if qform is None:
                    skipped.append({"scanIndex": scanIndex, "name": label(scanIndex), "reason": "no coded qform in known spatial units"})
                    continue
                vector = qform[:3, axis] * (-1 if direction.endswith("-") else 1)
                component = int(np.argmax(np.abs(vector)))
                labels = (("RL", "LR"), ("AP", "PA"), ("SI", "IS"))[component]
                records.append({"scanIndex": scanIndex, "name": label(scanIndex), "dir": labels[1] if vector[component] > 0 else labels[0], "acq": "se" if re.search(r"ep2d_se|spin_?echo|(?<![a-z0-9])se(?![a-z0-9])", label(scanIndex), re.IGNORECASE) else "bold"})

            # Number duplicates, and point each run at the nearest field-map set.
            counts, seen = {}, {}
            for record in records: counts[(record["acq"], record["dir"])] = counts.get((record["acq"], record["dir"]), 0) + 1
            for record in records:
                key = (record["acq"], record["dir"])
                run = ""
                if counts[key] > 1:
                    seen[key] = seen.get(key, 0) + 1
                    run = f"_run-{seen[key]:02d}"
                record["stem"] = f"{prefix}_acq-{record['acq']}_dir-{record['dir']}{run}_epi"
                record["path"] = str(sessionPath / "fmap" / record["stem"])
                record["intendedFor"] = []
            # Sets are field maps acquired together (consecutive scan indices).
            sets = []
            for record in records:
                if sets and record["scanIndex"] - sets[-1][-1]["scanIndex"] <= 2: sets[-1].append(record)
                else: sets.append([record])
            for runRecord in func:
                if not sets: break
                nearest = min(sets, key=lambda members: min(abs(member["scanIndex"] - runRecord["scanIndex"]) for member in members))
                for member in nearest: member["intendedFor"].append(runRecord["path"])
            # Leave out sets that no exported run uses, for example when scanIndices selects a few runs.
            return [record for record in records if record["intendedFor"]], skipped

        # ==============================================================
        @staticmethod
        def _planDerivatives(session, func, derivativesPath):
            """Return (derivative records, note) for runs whose current stage is motion corrected."""
            from .pglMRI import pglMRIData
            from .pglPipeline import pglActionStatus

            stages, _ = session.mri._getCommittedImageStages()
            motionProducts = [record for entry in reversed(session.actionHistory) if entry.actionStatus == pglActionStatus.SUCCESS for record in entry.actionProducts if record.get("kind") == "rigidMotion" and record.get("recordStatus") == "committed"]
            records, missing = [], []
            for runRecord in func:
                scan = session.mri.scans[runRecord["scanIndex"]]
                stage = pglMRIData._resolveImageStage(scan.uuid, stages)
                if stage is None:
                    missing.append(runRecord["scanIndex"])
                    continue
                motion = next(((product, item) for product in motionProducts for item in product["metadata"].get("scans", []) if item.get("scanUUID") == scan.uuid), None)
                records.append({"scanIndex": runRecord["scanIndex"], "stageID": stage["stageID"], "stem": runRecord["stem"], "path": str(derivativesPath / "func" / runRecord["stem"]), "rawPath": runRecord["path"], "motion": motion})
            note = f"Scan(s) {missing} have no motion-corrected images, so they have no derivatives. Run pglActionsMRI.mriEstimateMotionAFNI first." if missing else None
            return records, note

        # ==============================================================
        def _printPlan(self, plan):
            pglMessages.printHeader("BIDS export plan")
            pglMessages.print(f"Dataset: {plan['root']}{' (new)' if plan['newDataset'] else ''}")
            pglMessages.print(f"Subject sub-{plan['subject']}, session ses-{plan['session']}:")
            for record in plan["func"]:
                removed = f", without removed volume(s) {record['discarded'][0]}–{record['discarded'][-1]}" if record["discarded"] else ""
                pglMessages.print(f"  func  scan {record['scanIndex']:>2} ↔ run {record['runIndex']}: {record['stem']}_bold (+ {len(record['events'])} events){removed}")
            for record in plan["anat"]: pglMessages.print(f"  anat  scan {record['scanIndex']:>2} {record['name']}: {record['stem']}")
            for record in plan["fmap"]: pglMessages.print(f"  fmap  scan {record['scanIndex']:>2} {record['name']}: {record['stem']} (for {len(record['intendedFor'])} run(s))")
            for record in plan["derivatives"]: pglMessages.print(f"  derivatives  scan {record['scanIndex']:>2}: {record['stem']}_desc-preproc_bold" + (", motion parameters" if record["motion"] else ""))
            for note in plan["notes"]: pglMessages.warning(note, level=1)
            if plan["skippedFieldMaps"]:
                names = ", ".join(f"{record['scanIndex']} ({record['name']})" for record in plan["skippedFieldMaps"])
                pglMessages.warning(f"Field-map scans {names} were left out: they have no PhaseEncodingDirection in their sidecars. Scans loaded from Flywheel NIfTI files lack the dcm2niix sidecar; load the session from DICOM (pglActions.loadFlywheel, the default) to export field maps.", level=1)
            if plan["derivativesNote"]: pglMessages.warning(plan["derivativesNote"], level=1)

        ################################################################
        # Write everything into staging, then move it into the dataset
        ################################################################
        def _run(self, session):
            import json
            import os
            import shutil
            import tempfile
            from pathlib import Path

            import nibabel as nib
            import numpy as np

            from .pglInfo import pglInfo

            self._summary = None
            try:
                plan = self._plan(session)
            except (TypeError, ValueError) as error:
                self.setError(f"Nothing was exported: {error}")
                return None

            root = plan["root"]
            root.mkdir(exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=".pgl-bids-", dir=root))
            written = []

            def writeJSON(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

            def writeImage(scanIndex, relative, discarded):
                """Copy the cached acquisition, leaving out removed leading volumes; return the file name."""
                scan = session.mri.scans[scanIndex]
                scan.data   # resolves the local cached copy and the sidecar
                source = Path(scan.localPath)
                extension = ".nii.gz" if source.name.lower().endswith(".nii.gz") else ".nii"
                path = staging / f"{relative}{extension}"
                path.parent.mkdir(parents=True, exist_ok=True)
                if discarded:
                    image = nib.load(str(source))
                    first = max(discarded) + 1
                    if sorted(discarded) != list(range(first)): raise ValueError(f"Scan {scanIndex}: removed volumes must be leading volumes to export.")
                    nib.save(image.slicer[..., first:], str(path))
                else:
                    shutil.copyfile(source, path)
                written.append(path)
                return path

            try:
                for position, record in enumerate(plan["func"]):
                    statusOutput(f"Writing functional run {position + 1} of {len(plan['func'])}: scan {record['scanIndex']}")
                    path = writeImage(record["scanIndex"], record["path"], record["discarded"])
                    record["file"] = path.name
                    scan = session.mri.scans[record["scanIndex"]]
                    sidecar = dict(scan.sidecar)
                    sidecar["TaskName"] = record["taskName"]
                    if "RepetitionTime" not in sidecar: sidecar["RepetitionTime"] = float(nib.load(str(path)).header.get_zooms()[3])
                    if record["discarded"] and not sidecar.get("NumberOfVolumesDiscardedByUser"): sidecar["NumberOfVolumesDiscardedByUser"] = len(record["discarded"])
                    writeJSON(staging / f"{record['path']}.json", sidecar)
                    eventsPath = staging / f"{record['path'][:-len('_bold')]}_events.tsv"
                    lines = ["onset\tduration\ttrial_type\ttrial_number\tstim_id"]
                    for row in record["events"]:
                        duration = row["duration"] if row["duration"] == "n/a" else f"{row['duration']:.4f}"
                        lines.append(f"{row['onset']:.4f}\t{duration}\t{row['trial_type']}\t{row['trial_number']}\t{row['stim_id']}")
                    eventsPath.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    written.append(eventsPath)

                for record in plan["anat"]:
                    statusOutput(f"Writing anatomy: scan {record['scanIndex']}")
                    writeImage(record["scanIndex"], record["path"], [])
                    writeJSON(staging / f"{record['path']}.json", dict(session.mri.scans[record["scanIndex"]].sidecar))

                for record in plan["fmap"]:
                    statusOutput(f"Writing field map: scan {record['scanIndex']}")
                    writeImage(record["scanIndex"], record["path"], [])
                    # IntendedFor names the functional files with their actual extensions.
                    files = {run["path"]: run["file"] for run in plan["func"]}
                    sidecar = dict(session.mri.scans[record["scanIndex"]].sidecar)
                    sidecar["IntendedFor"] = [f"bids::{Path(path).parent / files[path]}" for path in record["intendedFor"]]
                    writeJSON(staging / f"{record['path']}.json", sidecar)

                for position, record in enumerate(plan["derivatives"]):
                    statusOutput(f"Writing motion-corrected run {position + 1} of {len(plan['derivatives'])}: scan {record['scanIndex']}")
                    path = staging / f"{record['path']}_desc-preproc_bold.nii"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    _, tr, indices = pglActionsMRI.exportToMLR._writeCorrected(session.mri, {"scanIndex": record["scanIndex"], "stageID": record["stageID"]}, path, staging)
                    written.append(path)
                    rawFile = next(run["file"] for run in plan["func"] if run["scanIndex"] == record["scanIndex"])
                    writeJSON(path.with_name(path.name[:-len(".nii")] + ".json"), {"TaskName": next(run["taskName"] for run in plan["func"] if run["scanIndex"] == record["scanIndex"]), "RepetitionTime": tr, "SkullStripped": False, "Sources": [f"bids:raw:{Path(record['rawPath']).parent / rawFile}"], "Description": f"PGL image stage {record['stageID']}: within-run motion correction (and run alignment, when it was applied), on the acquisition grid."})
                    if record["motion"]:
                        product, item = record["motion"]
                        resolved = pglProductSelector(productID=product["productID"], kind="rigidMotion").resolve(session)
                        parametersFile = resolved.getFile(role=item["motionParametersRole"]) if resolved is not None else None
                        if parametersFile is None: raise ValueError(f"Scan {record['scanIndex']}: the motion parameters could not be retrieved.")
                        parameters = np.loadtxt(parametersFile, ndmin=2)
                        if parameters.shape[0] != item["volumeCount"]: raise ValueError(f"Scan {record['scanIndex']}: the motion parameters do not have one row per volume.")
                        columns = ["afni_roll", "afni_pitch", "afni_yaw", "afni_dS", "afni_dL", "afni_dP"]
                        tablePath = path.with_name(f"{record['stem']}_desc-motion_timeseries.tsv")
                        tablePath.write_text("\t".join(columns) + "\n" + "".join("\t".join(f"{value:.6f}" for value in parameters[index]) + "\n" for index in indices), encoding="utf-8")
                        written.append(tablePath)
                        writeJSON(tablePath.with_suffix(".json"), {**{name: {"Description": f"AFNI 3dvolreg {name[5:]} relative to volume {item['referenceVolumeIndex']}", "Units": "degrees" if index < 3 else "mm"} for index, name in enumerate(columns)}, "Sources": [f"bids:raw:{Path(record['rawPath']).parent / rawFile}"]})

                # Move the session folders into the dataset, then add dataset files.
                for relative in (plan["sessionPath"], plan["derivativesPath"]):
                    if not (staging / relative).exists(): continue
                    if (root / relative).exists(): raise ValueError(f"{root / relative} appeared during the export; nothing was moved there.")
                    (root / relative).parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staging / relative, root / relative)
            finally:
                shutil.rmtree(staging, ignore_errors=True)

            repository = pglInfo.getRepoState()
            generatedBy = [{"Name": "PGL", "Version": str(repository.get("version") or ""), "Description": f"pglActionsMRI.exportBIDS, commit {repository.get('commit') or 'unknown'}"}]
            descriptionPath = root / "dataset_description.json"
            description = json.loads(descriptionPath.read_text(encoding="utf-8")) if descriptionPath.is_file() else {"Name": session.experimentName or "PGL export", "BIDSVersion": self.bidsVersion, "DatasetType": "raw", "GeneratedBy": generatedBy}
            changed = not descriptionPath.is_file()
            for key, value in (("Authors", list(self.authors) if self.authors else None), ("License", self.license)):
                if value and key not in description:
                    description[key] = value
                    changed = True
            if changed: writeJSON(descriptionPath, description)
            if not (root / "README").is_file():
                (root / "README").write_text(f"{session.experimentName or 'PGL'} data exported from PGL with pglActionsMRI.exportBIDS.\n\nEvent onsets are in seconds from the first volume of each run; volumes removed before steady state are counted in NumberOfVolumesDiscardedByUser.\n", encoding="utf-8")
            participants = root / "participants.tsv"
            rows = participants.read_text(encoding="utf-8").splitlines() if participants.is_file() else ["participant_id"]
            if f"sub-{plan['subject']}" not in [row.split("\t")[0] for row in rows]:
                participants.write_text("\n".join(rows + [f"sub-{plan['subject']}" + "\tn/a" * (len(rows[0].split("\t")) - 1)]) + "\n", encoding="utf-8")
            for task in sorted({record["task"] for record in plan["func"]}):
                path = root / f"task-{task}_events.json"
                versions = sorted({record["pglVersion"] for record in plan["func"] if record["task"] == task and record["pglVersion"]})
                if not path.is_file():
                    writeJSON(path, {
                        "StimulusPresentation": {"SoftwareName": "PGL", **({"SoftwareVersion": ", ".join(versions)} if versions else {})},
                        "onset": {"Description": "Start of segment" + (f" {self.segmentNum} (zero-based)" if self.segmentNum is not None else "s: trial START") + ", in seconds from the first volume of the run", "Units": "s"},
                        "duration": {"Description": "Configured length of that task segment", "Units": "s"},
                        "trial_type": {"Description": "Stimulus name, or blank for a trial without a stimulus"},
                        "trial_number": {"Description": "Zero-based trial number in the PGL task"},
                        "stim_id": {"Description": "PGL stimulus identifier"},
                    })
            if plan["derivatives"] and not (root / "derivatives" / "pgl" / "dataset_description.json").is_file():
                writeJSON(root / "derivatives" / "pgl" / "dataset_description.json", {"Name": f"{session.experimentName or 'PGL'} motion correction", "BIDSVersion": self.bidsVersion, "DatasetType": "derivative", "GeneratedBy": generatedBy, "SourceDatasets": [{"URL": "bids:raw"}], "DatasetLinks": {"raw": "../../"}})

            files = sorted(str(path.relative_to(staging)) for path in written)
            sizes = {name: (root / name).stat().st_size for name in files if (root / name).is_file()}
            self.registerProduct(
                f"BIDS export sub-{plan['subject']} ses-{plan['session']} at {root}", "bidsDataset", session=session,
                metadata={
                    "schemaVersion": 1,
                    "destination": str(root),
                    "subject": plan["subject"],
                    "session": plan["session"],
                    "bidsVersion": self.bidsVersion,
                    "segmentNum": self.segmentNum,
                    "func": [{key: record[key] for key in ("scanIndex", "runIndex", "taskName", "stem", "discarded")} | {"nEvents": len(record["events"]), "scanUUID": session.mri.scans[record["scanIndex"]].uuid} for record in plan["func"]],
                    "anat": [{"scanIndex": record["scanIndex"], "stem": record["stem"], "scanUUID": session.mri.scans[record["scanIndex"]].uuid} for record in plan["anat"]],
                    "fmap": [{"scanIndex": record["scanIndex"], "stem": record["stem"], "intendedFor": record["intendedFor"]} for record in plan["fmap"]],
                    "derivatives": [{"scanIndex": record["scanIndex"], "stageID": record["stageID"]} for record in plan["derivatives"]],
                    "files": [{"path": name, "size_bytes": sizes.get(name)} for name in files],
                },
            )
            self._summary = {"root": str(root), "sessionPath": str(root / plan["sessionPath"]), "nFiles": len(files), "nBytes": sum(size for size in sizes.values() if size)}
            return session

        # ==============================================================
        def _afterSuccess(self, session):
            if self._summary is None: return
            pglMessages.message(f"Exported {self._summary['nFiles']} files ({self._summary['nBytes'] / 1e9:.2f} GB) to {self._summary['sessionPath']}")
            pglMessages.message(f"Validate with: deno run -A jsr:@bids/validator {self._summary['root']}")

    ################################################################
    # Export a GLMsingle analysis with diagnostic overlays and an interrogator
    ################################################################
    class exportGLMsingleToMLR(pglAction):
        """Add a committed GLMsingle fit to an existing PGL-exported mrTools session.

        When an analysis named analysisName already exists in the session, a
        dialog offers to replace it or to save under another name (suggested
        as analysisName_2, _3, ...). confirm=False replaces it without asking.
        """
        EXTERNAL_TOOLS = ("matlab",)

        product = Instance(pglProductSelector, default_value=None, allow_none=True, help="GLMsingle product selector. None uses the latest committed fit.")
        sessionDirectory = Unicode(default_value=None, allow_none=True, isPath=True, help="mrTools session folder. None uses the remembered folder, export history, or a folder picker.")
        browse = Bool(False, help="Choose a mrTools session folder even when an export is already known.")
        model = Enum(["B", "C", "D"], default_value=None, allow_none=True, help="GLMsingle model. None uses the highest retained trial-beta model.")
        analysisName = Unicode("GLMsingle", help="Name for the new analysis in mrLoadRet.")
        confirm = Bool(True, help="When analysisName already exists, ask whether to replace it or save under another name. False replaces it without asking.")

        ################################################################
        # Resolve the committed fit and its retained matrix payloads
        ################################################################
        def _fit(self, session):
            import json

            from .pglPipeline import pglActionStatus

            selector = self.product
            if selector is None:
                identifier = next((
                    record["productID"] for entry in reversed(session.actionHistory)
                    if entry.actionStatus == pglActionStatus.SUCCESS
                    for record in reversed(entry.actionProducts)
                    if record.get("kind") == "GLMsingleAnalysis" and record.get("recordStatus") == "committed"
                ), None)
                if identifier is None: raise ValueError("Run GLMsingle before exporting its overlay.")
                selector = pglProductSelector(productID=identifier, kind="GLMsingleAnalysis")
            product = selector.resolve(session)
            if product is None or product.kind != "GLMsingleAnalysis":
                raise ValueError("Select a committed GLMsingleAnalysis product.")
            path = product._getFile("analysis.json")
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest.get("operation") != "GLMsingleAnalysis" or manifest.get("productID") != product.productID or manifest.get("voxelOrder") != "C":
                raise ValueError("The GLMsingle manifest has an incompatible fit identity or voxel order.")

            roles = set(product.listMatrices())
            fields = {"betasmd": ("voxel", "trial"), "R2": ("voxel",), "HRFindex": ("voxel",)}
            model = self.model or next((
                choice for choice in ("D", "C", "B") if all(f"type{choice.lower()}.{field}" in roles for field in fields)
            ), None)
            if model is None: raise ValueError("This fit has no retained Type B, C, or D trial-beta model.")

            arrays = {}
            for field, dims in fields.items():
                data = product._getMatrix(f"type{model.lower()}.{field}").requireData()
                if data.dims != dims or data.dtype.kind not in "iuf":
                    raise ValueError(f"Type {model} {field} has incompatible dimensions or dtype.")
                arrays[field] = data.data
            for field, role in (("onoffR2", "typea.onoffR2"), ("FRACvalue", f"type{model.lower()}.FRACvalue")):
                if role in roles: arrays[field] = product._getMatrix(role).requireData().data
            if "onoffR2" not in arrays:
                pglMessages.warning("This fit has no saved on-off R². To export that overlay, refit with retainIntermediateModels=True.", level=1)
            return manifest, model, arrays

        ################################################################
        # Match fit runs to the exported scans and confirm a common voxel grid
        ################################################################
        @staticmethod
        def _matchScans(directory, fit, exported):
            import nibabel as nib
            import numpy as np

            progress = currentProgress()
            group = exported.get("group")
            if exported.get("schemaVersion") not in (1, 2) or group not in ("Raw", "motionComp"):
                raise ValueError("Use a session created by exportToMLR.")
            scans = exported["scans"]
            if [record["scanNumber"] for record in scans] != list(range(1, len(scans) + 1)):
                raise ValueError("The mrTools export has an invalid scan order.")
            byUUID = {record["scanUUID"]: record for record in scans}
            if len(byUUID) != len(scans): raise ValueError("The mrTools export has duplicate scan identities.")
            unitsToMM = {"mm": 1.0, "m": 1000.0, "um": 0.001}
            matched = []
            reference = None
            runs = fit["runs"]
            for index, run in enumerate(runs):
                if progress is not None:
                    progress(index / len(runs), f"Checking scan geometry — scan {index + 1} of {len(runs)}")
                record = byUUID.get(run["scanUUID"])
                if record is None:
                    raise ValueError(f"Fit scan {run['scanIndex']} is missing from the mrTools export.")
                if record["stageID"] != run["input"]["sourceStageID"] or record["volumeIndices"] != run["volumeIndices"]:
                    raise ValueError(f"Fit scan {run['scanIndex']} uses a different image stage or volume order. Export the MRI stages used by GLMsingle.")
                filename = record["filename"]
                if not isinstance(filename, str) or "/" in filename or "\\" in filename or not filename.endswith((".nii", ".nii.gz")):
                    raise ValueError("The mrTools export has an invalid time-series filename.")
                image, tr = pglActionsMRI.exportToMLR._readNifti(directory / group / "TSeries" / filename, 4)
                shape = tuple(run["spatialShape"])
                units = unitsToMM.get(run["spatialUnits"])
                imageUnits = unitsToMM.get(image.header.get_xyzt_units()[0])
                if units is None or imageUnits is None:
                    raise ValueError(f"Fit scan {run['scanIndex']} has unrecognized spatial units.")
                # The voxel grid is compared by qform (where the scanner placed it), which an alignment's sform does not change;
                # fits made before GLMsingle recorded qformMM recorded only the file's affine.
                affine = np.asarray(run["qformMM"], dtype=float)[:3] if run.get("qformMM") is not None else np.asarray(run["affine"], dtype=float)[:3] * units
                exportedQform, qformCode = image.get_qform(coded=True)
                if (
                    image.shape != (*shape, run["nVolumes"]) or not np.isclose(tr, run["trSeconds"], atol=1e-6, rtol=0)
                    or exportedQform is None or not np.allclose(exportedQform[:3] * imageUnits, affine, atol=1e-3, rtol=0)
                ):
                    raise ValueError(f"Fit scan {run['scanIndex']} and its exported NIfTI have different geometry or timing.")
                if reference is None: reference = (shape, affine)
                if shape != reference[0] or not np.allclose(affine, reference[1], atol=1e-3, rtol=0):
                    raise ValueError("The fitted runs do not share a common voxel grid. Align the runs and refit before exporting.")
                matched.append({"scanNumber": record["scanNumber"], "filename": filename})
            if not matched or len({record["scanNumber"] for record in matched}) != len(matched):
                raise ValueError("The GLMsingle fit has missing or duplicate scan identities.")
            return group, matched, reference[0]

        ################################################################
        # Estimate noise-ceiling SNR for a block of voxels
        ################################################################
        @staticmethod
        def _ncsnr(betas, repeatedColumns):
            """ncsnr of a block of voxels: mriNCSNR.compute, the one way it is estimated."""
            return pglActionsMRI.mriNCSNR.compute(betas, repeatedColumns)

        ################################################################
        # Write the voxel-readable beta sidecar and overlay data for MATLAB
        ################################################################
        def _writeFit(self, staging, fit, arrays, shape, model):
            from time import monotonic

            import h5py
            import numpy as np
            from scipy.io import savemat

            progress = currentProgress()
            nVoxels, nTrials = fit["nVoxels"], fit["nTrials"]
            if (
                nVoxels != np.prod(shape) or nTrials < 1 or arrays["betasmd"].shape != (nVoxels, nTrials)
                or arrays["R2"].shape != (nVoxels,) or arrays["HRFindex"].shape != (nVoxels,)
            ):
                raise ValueError("The GLMsingle arrays disagree with the saved voxel and trial counts.")
            conditions = fit["conditions"]
            trials = fit["trials"]
            if [row["conditionIndex"] for row in conditions] != list(range(len(conditions))) or [row["betaIndex"] for row in trials] != list(range(nTrials)):
                raise ValueError("The GLMsingle condition or beta ordering is invalid.")
            conditionIndices = [row["conditionIndex"] for row in trials]
            if not conditions or any(type(index) is not int or not 0 <= index < len(conditions) for index in conditionIndices):
                raise ValueError("A GLMsingle trial refers to an unknown condition.")

            settings = fit["savedLibraryParams"]
            library = np.asarray(settings["hrflibrary"], dtype=float)
            if library.ndim != 2 or not library.size or not np.isfinite(library).all() or fit["hrfIndexBase"] != 0:
                raise ValueError("The fitted HRF library or its index convention is invalid.")
            indices = np.asarray(arrays["HRFindex"], dtype=float)
            # GLMsingle's single-HRF branch can report 1 for its sole template.
            if library.shape[1] == 1: indices = np.where(indices == 1, 0, indices)
            valid = np.isfinite(indices) & (indices >= 0) & (indices < library.shape[1]) & (indices == np.floor(indices))
            hrfColumns = np.where(valid, indices + 1, 0).astype(np.uint32)
            tr = float(fit["tr"])
            if not np.isfinite(tr) or tr <= 0: raise ValueError("The GLMsingle fit has no valid HRF sampling interval.")

            betas = arrays["betasmd"]
            columnsByCondition = [[] for _ in conditions]
            for column, condition in enumerate(conditionIndices):
                columnsByCondition[condition].append(column)
            repeatedColumns = [columns for columns in columnsByCondition if len(columns) >= 2]
            ncsnr = np.empty(nVoxels, dtype=np.float32)
            if progress is not None:
                progress(0.04, f"Writing betas and estimating ncsnr — 0/{nVoxels:,} voxels")
                lastReport = monotonic()
            # Read whole stored voxel chunks so each compressed chunk is read once,
            # grouping small chunks to about 64 MiB. Unchunked arrays use 64 MiB blocks.
            rowBytes = nTrials * betas.dtype.itemsize
            targetRows = max(1, (64 * 1024**2) // rowBytes)
            storedRows = getattr(betas, "chunks", None)
            storedRows = list(storedRows[0]) if storedRows and isinstance(storedRows[0], tuple) else []
            boundaries, start, rows = [], 0, 0
            for size in storedRows or [targetRows] * (-(-nVoxels // targetRows)):
                rows += size
                if rows >= targetRows:
                    boundaries.append((start, min(start + rows, nVoxels)))
                    start, rows = start + rows, 0
            if start < nVoxels: boundaries.append((start, nVoxels))

            def readBlock(bounds):
                import dask

                # Decompress the chunks of one block in parallel.
                with dask.config.set(scheduler="threads"):
                    return np.asarray(betas[bounds[0]:bounds[1]])

            from concurrent.futures import ThreadPoolExecutor

            with h5py.File(staging / f"{self.analysisName}_betas.h5", "x") as output, ThreadPoolExecutor(max_workers=1) as reader:
                target = output.create_dataset(
                    "betas", shape=betas.shape, dtype=betas.dtype,
                    chunks=(min(nVoxels, 64), min(nTrials, 256)), compression="gzip",
                )
                # Read the next block while writing and scoring the current one.
                pending = reader.submit(readBlock, boundaries[0])
                for position, (start, stop) in enumerate(boundaries):
                    block = pending.result()
                    if position + 1 < len(boundaries): pending = reader.submit(readBlock, boundaries[position + 1])
                    target[start:stop] = block
                    ncsnr[start:stop] = self._ncsnr(block, repeatedColumns)
                    del block
                    if progress is not None:
                        now = monotonic()
                        if stop == nVoxels or now - lastReport >= 0.5:
                            progress(0.04 + 0.86 * stop / nVoxels, f"Writing betas and estimating ncsnr — {stop:,}/{nVoxels:,} voxels")
                            lastReport = now

            if progress is not None: progress(0.91, "Preparing mrTools overlays")
            maps = [
                ("r2", f"Type {model} R2", arrays["R2"], [0, 100]),
                ("ncsnr", "ncsnr", ncsnr, None),
                ("hrfIndex", "HRF index", np.where(valid, hrfColumns, np.nan), [1, max(2, library.shape[1])]),
            ]
            if "onoffR2" in arrays: maps.insert(1, ("onoffR2", "On-off R2", arrays["onoffR2"], [0, 100]))
            if "FRACvalue" in arrays: maps.append(("ridgeFraction", "Ridge fraction", arrays["FRACvalue"], [0, 1]))

            overlays = []
            payload = {
                "hrfColumns": hrfColumns,
                "hrfLibrary": library,
                "hrfTimes": np.arange(library.shape[0]) * tr,
                "conditionIndices": np.asarray(conditionIndices) + 1,
            }
            for key, name, values, limits in maps:
                values = np.asarray(values)
                if values.shape != (nVoxels,) or values.dtype.kind not in "iuf":
                    raise ValueError(f"Overlay {name!r} disagrees with the saved voxel grid.")
                if limits is None:
                    finite = values[np.isfinite(values)]
                    limits = [0, float(finite.max()) if finite.size and finite.max() > 0 else 1]
                payload[key] = values.reshape(shape, order="C")
                # R² maps use hot; others keep mrTools' default jet. Every overlay
                # names one so MATLAB decodes the list as a struct array.
                overlays.append({"key": key, "name": name, "range": limits, "colormap": "hot" if key in ("r2", "onoffR2") else "jet"})
            if progress is not None: progress(0.97, "Saving mrTools overlay data")
            savemat(staging / "fit.mat", payload, do_compression=True)
            return overlays, [str(row["name"]) for row in conditions], "Beta (% BOLD)" if settings.get("wantpercentbold") else "Beta"

        ################################################################
        # Build and reload a native multi-overlay mrTools analysis in staging
        ################################################################
        @staticmethod
        def _initialize(staging, matlab):
            pglActionsMRI._runMLRBatch(staging, matlab, "initializeGLMsingle.m", """
assert(~isempty(which('glmSinglePlot')), 'glmSinglePlot is unavailable. Use the mrTools checkout containing the GLMsingle interrogator.');
config = jsondecode(fileread('analysis.json'));
assert(isvarname(config.name), 'Use an analysis name that is a valid MATLAB variable.');
fit = load('fit.mat');
cd('session');
view = newView('Volume');
assert(~isempty(view), 'mrTools could not open the staged session.');
group = viewGet(view, 'groupNum', config.group);
assert(~isempty(group), 'The exported mrTools group is unavailable.');
view = viewSet(view, 'currentGroup', group);

overlay.groupName = config.group;
overlay.interrogator = 'glmSinglePlot';
overlay.data = cell(1, viewGet(view, 'nScans'));
overlay.params.scanList = [config.scans.scanNumber];
overlay.params.tseriesFile = {config.scans.filename};
for i = 1:numel(config.scans)
    scan = config.scans(i).scanNumber;
    assert(strcmp(viewGet(view, 'tseriesFile', scan), config.scans(i).filename), 'The mrTools scan order changed.');
end
for i = 1:numel(config.overlays)
    spec = config.overlays(i);
    overlay.name = spec.name;
    overlay.range = spec.range(:)';
    assert(any(strcmp(spec.colormap, {'hot', 'jet'})), 'Unsupported overlay colormap.');
    overlay.colormap = feval(spec.colormap, 256);
    for scan = overlay.params.scanList
        overlay.data{scan} = fit.(spec.key);
    end
    overlays(i) = overlay;
end

analysis.name = config.name;
analysis.groupName = config.group;
analysis.type = 'pglGLMsingle';
analysis.overlays = overlays;
analysis.curOverlay = 1;
analysis.params.pglGLMsingle = config;
analysis.params.pglGLMsingle.hrfColumns = fit.hrfColumns;
analysis.params.pglGLMsingle.hrfLibrary = fit.hrfLibrary;
analysis.params.pglGLMsingle.hrfTimes = fit.hrfTimes;
analysis.params.pglGLMsingle.conditionIndices = fit.conditionIndices;
view = viewSet(view, 'newAnalysis', analysis);
saveAnalysis(view, config.name, 0);

folder = viewGet(view, 'analysisDir');
filename = [config.name '.mat'];
assert(isfile(fullfile(folder, filename)), 'The GLMsingle analysis was not saved.');
view = viewSet(view, 'deleteAnalysis', viewGet(view, 'currentAnalysis'));
view = loadAnalysis(view, filename, folder);
saved = viewGet(view, 'analysis');
assert(numel(saved.overlays) == numel(config.overlays), 'The GLMsingle overlays failed to reload.');
for i = 1:numel(saved.overlays)
    spec = config.overlays(i);
    assert(strcmp(saved.overlays(i).name, spec.name) && strcmp(saved.overlays(i).interrogator, 'glmSinglePlot'), 'The saved GLMsingle overlay identity changed.');
    assert(isequal(saved.overlays(i).colormap, feval(spec.colormap, 256)), 'The saved GLMsingle overlay colormap changed.');
    for scan = [config.scans.scanNumber]
        assert(isequaln(saved.overlays(i).data{scan}, fit.(spec.key)), 'The saved GLMsingle overlay data changed.');
    end
end
fprintf('PGL_GLM_OVERLAY_VERIFIED\\n');
""", "PGL_GLM_OVERLAY_VERIFIED")

        ################################################################
        # Export the overlay and plot data beside one another without overwrite
        ################################################################
        @operationProgress("Exporting GLMsingle to mrTools")
        def _run(self, session):
            import json
            import os
            import re
            import shutil
            from pathlib import Path
            from tempfile import TemporaryDirectory

            from .pglExternalTools import pglMATLAB, pglToolSetupError
            from .pglPipeline import pglActionStatus

            progress = currentProgress()
            try:
                if session.mri is None: raise ValueError("Attach the MRI data and GLMsingle fit before exporting.")
                if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,62}", self.analysisName):
                    raise ValueError("Use an analysisName that starts with a letter and contains up to 63 letters, numbers, or underscores.")
                progress(0, "Resolving the mrTools session folder")
                directory = session.mri._resolveMLRDirectory(self.sessionDirectory, browse=self.browse, requireExport=True)
                if directory is None:
                    self.status = pglActionStatus.SKIPPED
                    pglMessages.message("GLMsingle export canceled. No mrTools session was selected.")
                    return
                with (directory / "Etc" / "pglExport.json").open(encoding="utf-8") as source:
                    exported = json.load(source)
                fit, model, arrays = progressCall(progress, 0.04, 0.12, "Loading the saved GLMsingle fit", self._fit, session)
                group, matched, shape = progressCall(
                    progress, 0.12, 0.19, "Checking scan geometry", self._matchScans, directory, fit, exported,
                )
                analysisDirectory = directory / group / "pglGLMsingle"
                analysisPath = analysisDirectory / f"{self.analysisName}.mat"
                sidecarPath = analysisDirectory / f"{self.analysisName}_betas.h5"
                replacing = False
                if any(os.path.lexists(path) for path in (analysisPath, sidecarPath)):
                    name = self._askExisting(analysisDirectory)
                    if name is None:
                        self.status = pglActionStatus.SKIPPED
                        pglMessages.message(f"GLMsingle export canceled. The existing analysis {self.analysisName} was kept.")
                        return
                    replacing = name == self.analysisName
                    # History records the name actually written.
                    self.analysisName = name
                    analysisPath = analysisDirectory / f"{name}.mat"
                    sidecarPath = analysisDirectory / f"{name}_betas.h5"
                progress(0.19, "Checking MATLAB availability")
                matlab = pglMATLAB()
                progressCall(progress, 0.19, 0.28, "Checking MATLAB availability", matlab._requireAvailable)
                with TemporaryDirectory(prefix=".pgl-glmsingle-", dir=directory) as temporary:
                    staging = Path(temporary)
                    stagedSession = staging / "session"
                    (stagedSession / group).mkdir(parents=True)
                    shutil.copyfile(directory / "mrSession.mat", stagedSession / "mrSession.mat")
                    overlays, labels, betaLabel = progressCall(
                        progress, 0.28, 0.82, "Preparing beta and HRF data", self._writeFit, staging, fit, arrays, shape, model,
                    )
                    (staging / "analysis.json").write_text(json.dumps({
                        "name": self.analysisName, "group": group, "scans": matched, "shape": shape,
                        "productID": fit["productID"], "model": model, "conditionLabels": labels,
                        "betaLabel": betaLabel, "betaFile": sidecarPath.name, "nTrials": fit["nTrials"],
                        "overlays": overlays,
                    }, ensure_ascii=True), encoding="utf-8")
                    progressCall(progress, 0.82, 0.97, "Building and verifying the analysis in MATLAB", self._initialize, staging, matlab)

                    # Publish the sidecar first. The analysis file marks a complete export.
                    progress(0.97, "Publishing the verified GLMsingle analysis")
                    analysisDirectory.mkdir(exist_ok=True)
                    stagedAnalysis = stagedSession / group / "pglGLMsingle" / analysisPath.name
                    if replacing:
                        # Remove the old analysis file first, so a half-finished
                        # replacement is never mistaken for a complete export.
                        analysisPath.unlink(missing_ok=True)
                        os.replace(staging / sidecarPath.name, sidecarPath)
                        os.replace(stagedAnalysis, analysisPath)
                    else:
                        os.link(staging / sidecarPath.name, sidecarPath)
                        try:
                            os.link(stagedAnalysis, analysisPath)
                        except BaseException:
                            sidecarPath.unlink()
                            raise
            except pglToolSetupError:
                raise
            except (ValueError, KeyError, OSError, RuntimeError) as error:
                self.setError(errorString=f"Could not export the GLMsingle overlay. {error}")
                return

            pglMessages.message(f"{'Replaced' if replacing else 'Exported'} {len(overlays)} Type {model} GLMsingle overlays and the interrogator data {'in' if replacing else 'to'} {analysisPath}")
            return session

        ################################################################
        # Ask whether to replace an existing analysis or use another name
        ################################################################
        def _askExisting(self, analysisDirectory):
            """Return the analysis name to write (analysisName replaces it), or None when canceled."""
            import itertools
            import re
            from datetime import datetime

            from .pglDialog import pglDialogs

            taken = lambda name: any((analysisDirectory / f"{name}{suffix}").exists() for suffix in (".mat", "_betas.h5"))
            if not self.confirm:
                pglMessages.message(f"Replacing the existing GLMsingle analysis {self.analysisName} (confirm=False).")
                return self.analysisName
            suggestion = next(f"{self.analysisName}_{number}" for number in itertools.count(2) if not taken(f"{self.analysisName}_{number}"))

            # ==============================================================
            def checkName(text):
                if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,62}", text): return "Use a name that starts with a letter and contains up to 63 letters, numbers, or underscores."
                if taken(text): return f"An analysis named {text} already exists in this session."
                return None

            existing = analysisDirectory / f"{self.analysisName}.mat"
            when = f", written {datetime.fromtimestamp(existing.stat().st_mtime).strftime('%Y-%m-%d %H:%M')}" if existing.exists() else ""
            answer = pglDialogs.confirm(
                f"A GLMsingle analysis named {self.analysisName} already exists in {analysisDirectory}{when}.\n\nReplace it, or save this fit as a separate analysis?",
                title="GLMsingle analysis exists",
                confirmButtonText="Replace",
                additionalButtons=[pglDialogs.textButton("Save as:", suggestion, validator=checkName)],
            )
            if answer is True: return self.analysisName
            if isinstance(answer, tuple): return answer[1]
            return None

    # ==================================================================
    # Noise-ceiling SNR (ncsnr) of a GLMsingle fit's single-trial betas
    # ==================================================================
    class mriNCSNR(pglAction):
        """Estimate each voxel's noise-ceiling signal-to-noise ratio (ncsnr) from a GLMsingle fit's single-trial betas.

        ncsnr is the standard deviation of the response across conditions
        (the signal) over that of the trial-to-trial variability of each
        condition's response (the noise), from the conditions shown at least
        twice (Allen et al. 2022, the Natural Scenes Dataset): each repeated
        condition is weighted equally, and the noise left in the condition
        means is taken out of the signal's variance. GLMsingle does not
        give it. The betas are those of a committed GLMsingle fit (product;
        None uses the newest), of its model (None: the highest kept of D,
        C and B). The same estimate goes into exportGLMsingleToMLR's ncsnr
        overlay.

        The product (outputName, default "ncsnr"; kind ncsnr) holds the
        matrix ncsnr (one value per voxel of the fitted scans' grid, NaN
        where it cannot be estimated) and offers it as an overlay
        (product.listOverlays(), session.mri.getOverlays()), which the
        volume viewer draws over the scans. Running again with the same
        outputName replaces the earlier product.

        Usage:
            session.configure(pglActionsMRI.mriNCSNR)
            session = session.run()
            session.getProduct("ncsnr").getMatrix("ncsnr")
        """

        product = Instance(pglProductSelector, default_value=None, allow_none=True, help="The GLMsingle fit whose betas are used. None uses the newest committed GLMsingle fit.")
        model = Enum(["B", "C", "D"], default_value=None, allow_none=True, help="The GLMsingle model whose single-trial betas are used. None uses the highest kept (D, then C, then B).")
        outputName = Unicode("ncsnr", help="Name of the ncsnr product.")
        outputLabel = Unicode("Noise-ceiling SNR (ncsnr)", help="Readable title of the product, shown in the database viewer's history. outputName stays the name session.getProduct() selects it by.")

        PRODUCT_KIND = "ncsnr"

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.version = "1.0"

        ################################################################
        # Configure: only the choices; the fit is found when it runs
        ################################################################
        def configure(self, *, session=None, **kwargs):
            self.configureTraits(**kwargs)
            self._validateOptions()
            super().configure(session=session)

        # ==============================================================
        def _validateOptions(self):
            """Validate again at execution because traits can be edited later."""
            if not self.outputName.strip() or any(character in self.outputName for character in ("\x00", "\n", "\r", "/")):
                raise ValueError("outputName must be nonblank and contain no slashes, NULs, or newlines.")

        ################################################################
        # Estimate ncsnr for a block of voxels
        ################################################################
        @staticmethod
        def compute(betas, repeatedColumns):
            """ncsnr of each voxel (row) of betas (voxels by trials), from the columns of each condition shown at least twice
            (repeatedColumns, a list of column lists): NaN where fewer than two such conditions have two finite betas."""
            import numpy as np

            # Match the voxel plot: weight repeated conditions equally, and
            # subtract residual noise in the condition means from signal variance.
            count = np.zeros(betas.shape[0], dtype=int)
            mean = np.zeros(betas.shape[0])
            sumSquares = np.zeros(betas.shape[0])
            noise = np.zeros(betas.shape[0])
            residual = np.zeros(betas.shape[0])
            for columns in repeatedColumns:
                values = betas[:, columns].astype(np.float64)
                finite = np.isfinite(values)
                n = finite.sum(axis=1)
                valid = n >= 2
                values = values[valid]
                finite = finite[valid]
                n = n[valid]
                conditionMean = np.where(finite, values, 0).sum(axis=1) / n
                variance = np.square(np.where(finite, values - conditionMean[:, None], 0)).sum(axis=1) / (n - 1)
                count[valid] += 1
                delta = conditionMean - mean[valid]
                mean[valid] += delta / count[valid]
                sumSquares[valid] += delta * (conditionMean - mean[valid])
                noise[valid] += variance
                residual[valid] += variance / n

            valid = (count >= 2) & (noise > 0)
            result = np.full(len(count), np.nan, dtype=np.float32)
            signal = np.maximum(sumSquares[valid] / (count[valid] - 1) - residual[valid] / count[valid], 0)
            result[valid] = np.sqrt(signal / (noise[valid] / count[valid]))
            return result

        ################################################################
        # Find the fit, estimate ncsnr, save it as a matrix product
        ################################################################
        def _run(self, session):
            import json
            import shutil
            from uuid import uuid4

            import numpy as np
            import xarray as xr

            from .pglData import pglDataMatrix
            from .pglExternalTools import getExecutionRecorder
            from .pglPipeline import pglActionStatus
            from .pglStorage import pglStorage

            self._validateOptions()
            progress = currentProgress()
            mri = session.mri
            if mri is None: raise ValueError("The session has no MRI data, so it has no GLMsingle fit.")

            # the fit: the one chosen, else the newest
            selector = self.product
            if selector is None:
                identifier = next((record["productID"] for entry in reversed(session.actionHistory) if entry.actionStatus == pglActionStatus.SUCCESS
                                   for record in reversed(entry.actionProducts) if record.get("kind") == "GLMsingleAnalysis" and record.get("recordStatus") == "committed"), None)
                if identifier is None: raise ValueError("The session has no GLMsingle fit: run pglActionsMRI.GLMsingle first.")
                selector = pglProductSelector(productID=identifier, kind="GLMsingleAnalysis")
            fit = selector.resolve(session)
            if fit is None or fit.kind != "GLMsingleAnalysis": raise ValueError("product must select a committed GLMsingle fit (kind GLMsingleAnalysis).")
            manifestPath = fit.getFile("analysis.json")
            if manifestPath is None: raise ValueError(f"The GLMsingle fit {fit.name!r} has no manifest (analysis.json) to read its trials from.")
            manifest = json.loads(manifestPath.read_text(encoding="utf-8"))
            if manifest.get("productID") != fit.productID or manifest.get("voxelOrder") != "C": raise ValueError("The GLMsingle manifest has another fit's identity or voxel order.")
            roles = set(fit.listMatrices())
            model = self.model or next((choice for choice in ("D", "C", "B") if f"type{choice.lower()}.betasmd" in roles), None)
            if model is None or f"type{model.lower()}.betasmd" not in roles: raise ValueError(f"The GLMsingle fit {fit.name!r} kept no Type {self.model or 'B, C or D'} single-trial betas.")
            matrix = fit.getMatrix(f"type{model.lower()}.betasmd")
            if matrix is None: raise ValueError(f"The Type {model} betas of {fit.name!r} could not be read (see the warning above).")
            betas = matrix.requireData()
            if tuple(betas.dims) != ("voxel", "trial"): raise ValueError(f"The Type {model} betas have dimensions {betas.dims}, not voxel and trial.")
            nVoxels, nTrials = betas.shape
            # its voxels are the fit's: placed as the fit's maps are (its overlays' transform), else by its first run's scan
            run = manifest["runs"][0]
            shape = [int(size) for size in run["spatialShape"]]
            if int(np.prod(shape)) != nVoxels: raise ValueError(f"The betas have {nVoxels:,} voxels, not the {int(np.prod(shape)):,} of the fitted scans' grid {shape}.")
            fitTransform = next((overlay["transform"] for overlay in fit.listOverlays() if overlay["transform"]["name"] == "overlay2scan"),
                                {"name": "overlay2scan", "matrix": np.eye(4).tolist(), "scanUUID": run["scanUUID"]})
            scanIndex = next((index for index, scan in enumerate(mri.scans) if scan.uuid == fitTransform["scanUUID"]), None)
            if scanIndex is None: raise ValueError("The scan whose voxels the fit is on is no longer in the session.")

            # each condition's trials (columns), from the manifest
            conditions, trials = manifest["conditions"], manifest["trials"]
            if [row["betaIndex"] for row in trials] != list(range(nTrials)) or any(not 0 <= row["conditionIndex"] < len(conditions) for row in trials):
                raise ValueError("The GLMsingle manifest's trials do not match its betas.")
            columnsByCondition = [[] for _ in conditions]
            for column, row in enumerate(trials): columnsByCondition[row["conditionIndex"]].append(column)
            repeatedColumns = [columns for columns in columnsByCondition if len(columns) >= 2]
            if len(repeatedColumns) < 2: raise ValueError(f"ncsnr needs at least two conditions shown at least twice; this fit has {len(repeatedColumns)}.")

            # in blocks of about 64 MB of betas
            ncsnr = np.empty(nVoxels, dtype=np.float32)
            blockRows = max(1, (64 * 1024**2) // max(1, nTrials * betas.dtype.itemsize))
            for start in range(0, nVoxels, blockRows):
                stop = min(start + blockRows, nVoxels)
                progress(0.9 * start / nVoxels, f"Estimating ncsnr — {start:,}/{nVoxels:,} voxels")
                ncsnr[start:stop] = self.compute(np.asarray(betas.isel(voxel=slice(start, stop)).values), repeatedColumns)
            progress(0.9, "Saving the ncsnr matrix")

            # the matrix, kept with the MRI data as GLMsingle's are
            productID = str(uuid4())
            recorder = getExecutionRecorder()
            workspace = session._workingFolder("ncsnr")
            try:
                existing = set(session.dataMatrices) | set(mri.dataMatrices or {})
                matrixName, suffix = self.outputName, 2
                while matrixName in existing: matrixName, suffix = f"{self.outputName}_v{suffix}", suffix + 1
                data = xr.DataArray(ncsnr, dims=("voxel",), attrs={"description": "Noise-ceiling signal-to-noise ratio of each voxel of the fitted scans' grid (C order), from the single-trial betas; NaN where it cannot be estimated."})
                output = pglDataMatrix(data, name=matrixName)
                output.provenance = {"operation": "ncsnr", "productID": productID, "producerActionID": recorder.actionID if recorder is not None else None, "outputRole": "ncsnr",
                                     "sourceProductID": fit.productID, "model": model}
                savedPath = pglStorage.saveDataMatrix(output, str(workspace / "matrices"))
                restored = pglStorage.loadDataMatrix(savedPath)
                stored = restored.requireData()
                if restored.uuid != output.uuid or stored.shape != data.shape or stored.dtype != data.dtype: raise ValueError("The ncsnr matrix changed when it was written.")
            except BaseException:
                shutil.rmtree(workspace, ignore_errors=True)
                raise
            mri.dataMatrices = {**(mri.dataMatrices or {}), matrixName: restored}
            declaration = {"role": "ncsnr", "matrixName": matrixName, "matrixUUID": restored.uuid, "dimensions": list(stored.dims), "shape": list(stored.shape), "dtype": str(stored.dtype)}

            # running again with the same name replaces the earlier product, whose matrix is released
            previous = next((record["productID"] for entry in reversed(session.actionHistory) if entry.actionStatus == pglActionStatus.SUCCESS for record in entry.actionProducts
                             if record.get("name") == self.outputName and record.get("kind") == self.PRODUCT_KIND and record.get("recordStatus") == "committed"), None)
            finite = ncsnr[np.isfinite(ncsnr)]
            self.registerOverlay("ncsnr", session=session, scan=scanIndex, transform=fitTransform["matrix"], shape=shape, label="Noise-ceiling signal-to-noise\n(ncsnr, ratio)")
            self.registerProduct(self.outputName, self.PRODUCT_KIND, session=session, productID=productID, supersedesProductID=previous, inputProductIDs=[fit.productID], label=self.outputLabel, metadata={
                "schemaVersion": 1, "operation": "ncsnr", "sourceProductID": fit.productID, "sourceProductName": fit.name, "model": model, "matrices": [declaration],
                "nVoxels": int(nVoxels), "nVoxelsEstimated": int(finite.size), "nTrials": int(nTrials),
                "nConditionsRepeated": len(repeatedColumns), "medianNcsnr": float(np.median(finite)) if finite.size else None,
                "description": f"Noise-ceiling signal-to-noise ratio of each voxel, from the Type {model} single-trial betas of GLMsingle fit {fit.name!r}."})
            if previous is not None:
                record = next(record for entry in session.actionHistory for record in entry.actionProducts if record.get("productID") == previous)
                released = [item["matrixName"] for item in (record.get("metadata") or {}).get("matrices", []) if isinstance(item, dict) and item.get("matrixName") in mri.dataMatrices]
                if released: mri.dataMatrices = {name: matrix for name, matrix in mri.dataMatrices.items() if name not in released}
            progress(1.0, "ncsnr saved")
            pglMessages.message(f"Estimated ncsnr of {finite.size:,} of {nVoxels:,} voxels from {len(repeatedColumns)} repeated conditions of {fit.name!r} (Type {model})"
                                + (f"; median {np.median(finite):.3f}" if finite.size else ""))
            return session


# the overlays of the products these actions made before they registered them (pglDerivedProduct.listOverlays)
from .pglPipeline import pglDerivedProduct  # noqa: E402

pglDerivedProduct.declareOverlays("GLMsingleAnalysis", pglActionsMRI.GLMsingle.overlays)
pglDerivedProduct.declareOverlays("rois", pglActionsMRI.mriBensonAtlas.overlays)
