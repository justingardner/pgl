# Local PGL instructions

## PGL development conventions

- Use camelCaps for PGL names. Keep simple statements on one line unless
  wrapping improves clarity, and keep each trait declaration on one line.
- Add comments where they clarify intent or behavior. Preserve existing
  comments unless they need a factual update.
- Group related methods in the appropriate class. Mark the start of each
  function or method with a clear comment divider, such as a row of `=`
  characters. Use more prominent dividers for sections of related functions.
- Label every plot axis with a human-readable phrase for the quantity it
  plots, followed by its units in parentheses, e.g. "Luminance (cd/m2)",
  "Perceptual color error (ΔE*ab)" or "Gray level (normalized 0-1)". Do not
  label an axis with a bare symbol or abbreviation such as "Delta E*ab".
  When a label is longer than about 25 characters, put the units on a
  second line, e.g. "Perceptual color error\n(ΔE*ab)".
  Chromaticity coordinates (e.g. "CIE 1931 chromaticity x") may omit units.
  On log axes, write tick labels as plain numbers (0.1, 1, 10), never as
  powers of ten.
- Keep the public API simple. Choose sensible defaults so callers can use
  the common path with minimal configuration.
- Use the public PGL API to read data in PGL actions, notebooks, and other
  analyses. Do not bypass it with one-off SQL queries, storage reads, manual
  parsing of backend files, or access to private fields and helpers.
  Use `getBehaviorTable()` for behavioral trial tables and `getBehaviorData()`
  for behavioral matrices on a session or dataset. For saved analysis products
  such as GLMsingle, use `session.getProduct()` (singular) for inspection and
  `pglProductSelector(...).resolve(session)` inside actions to record the input
  dependency. Retrieve the selected product's outputs with its public
  `getMatrix()` and `getFile()` methods.
- Give every value one way to read it and one way to change it, and use
  only those everywhere. A scan's position, for example, is read only with
  `pglMRIScan.getTransforms()` (which `session.mri.getTransform(i, "qform")`
  and `"sform"` read), changed only with `setSform()`, and written into
  NIfTIs only with `writeTransforms()`/`writeTransformsToFile()`. Summaries, viewers, masks,
  exports and alignments all go through these, so a changed sform reaches
  all of them. Never read the same value from a second place (a file's own
  header, a cached copy, a matrix attribute, a saved summary); reading a
  file's header is only for checking its bytes are the ones recorded.
  Before writing code that reads or changes a value, find its accessor and
  use it; if there is none, add one and move existing readers onto it. If
  you find two ways to get the same thing, fold them into one.
- Name every transform `from2to`: the space it starts in, `2`, the space it
  ends in, e.g. `roi2canonical`, `scan2scanner`, `tkr2scanner`. Space names
  are short (three letters when that is still clear: `roi`, `tkr`) but
  readability wins (`canonical`, not `can`). Use the same space names
  everywhere (variables, dictionary keys, metadata, methods, docstrings).
  The spaces in use:
    `scan`: a scan's voxel indices; `roi`: an ROI's voxel indices (the
    grid it was made on); `orig`: the voxel indices of FreeSurfer's
    orig.mgz; `scanner`: a session's scanner (magnet) RAS in mm, the
    space of its qforms; `canonical`: the scanner RAS of the canonical
    anatomy (FreeSurfer's orig.mgz vox2ras), which other sessions are
    aligned to; `tkr`: FreeSurfer's tkregister RAS, the space of its
    surface vertices; `talairach`: FreeSurfer's Talairach space (MNI305
    RAS in mm), reached from `canonical` by its talairach.xfm;
    `overlay`: the voxel indices of a product's map that viewers draw
    over scans (an overlay), which records the one transform that places
    it: `overlay2scan` (naming the scan), `overlay2orig` or
    `overlay2canonical`.
  Store only the transforms that are measured or recorded; compute
  inverses and compositions when they are asked for (as mrTools does), e.g.
  `canonical2roi` is the inverse of the stored `roi2canonical`, and
  `roi2scan` composes `roi2canonical` with `canonical2scan`. Never save a
  transform that can be computed from saved ones.
- Anything the database viewer or another interface does must follow,
  within reason, the same code path as the public API: call the same
  functions a notebook would (e.g. both `session.mri.display()` and the
  database viewer open scans through `pglMRI._viewerItem`). No one-off
  reimplementations in the interface. If the interface needs something the
  API lacks, add it to the API and call it from both.
- Keep the public API and the viewer interface closely matched: what a
  viewer lets you choose, the matching API call should let you choose too,
  with the same choices under the same names and the same default where
  sensible. Define the choices once in the API and have the viewer read
  them from there. For example, the database viewer's scans column offers
  matched, all or the alignment scan, so `session.mri.print(show=...)`
  takes "matched" (the default), "all" or "alignmentScan", both from
  `pglMRI.SCAN_SETS`. When you add a choice to either, add it to the other.
- If the public API does not expose a value needed for an analysis, stop the
  affected analysis and tell the user which value is missing and why it is
  needed. Propose specific public API additions or extensions that would expose
  the value. Get the user's approval before changing the API, and explain that
  the approved API change needs a GitHub pull request for review.
- At the end of a PGL analysis notebook, save the executed `.ipynb` in the
  editor and run `session.saveNotebook()`. By default it archives the
  calling notebook and publishes a database checkpoint with the action in
  session history. Supply `notebookFile=` to override discovery, or use
  `saveSession=False` to defer publishing. Use a Markdown cell starting
  with `##` to begin each browser tab.
- Prefer self-contained analysis notebooks. List required code outside PGL and
  the notebook, along with other setup needed to rerun it, in Markdown at the
  top. For a session analysis, prefer loading the session immediately after
  imports with `session = pglDatabase.loadSession(sessionID)`. Keep the
  `sessionID` easy to change so the same notebook can run on another session.
  For multi-session analyses, prefer loading the input sessions together near
  the top when it improves readability and reuse.
- Keep history lightweight and JSON-serializable for every PGL action.
  Record the settings, identifiers, outcome, and artifact references and
  hashes needed to understand an execution. Store large derived outputs and
  configuration inputs separately as lazily loaded artifacts. Later actions
  should reference the same artifact instead of storing another copy.
- Hold database locks and transactions as briefly as possible, so other
  saves, deletions, cleanup and schema updates are not queued behind them.
  Do slow work such as uploads, copies, hashing and computation before the
  transaction opens, then register the result in one short transaction that
  rechecks what the earlier work assumed. Give every lock wait a timeout.
  Make each step safe to kill at any point: an interrupted transaction must
  roll back cleanly, and files written outside it must stay unregistered
  until that transaction commits, so cleanup can remove them.
- Declare the external tools each action runs in `EXTERNAL_TOOLS`, by
  their `pglExternalTool.toolName` (e.g. `EXTERNAL_TOOLS = ("afni",)`),
  or override `_externalTools()` when they depend on the action's
  settings. A run on a runner whose tools come with it (a Sherlock
  container) is refused as it starts when one of its steps runs a tool
  that is not there, so an undeclared tool fails only once the job runs.
- Write each action's `configure()` knowing that earlier actions in the
  queue may not have run yet. A queued action can change the session before
  this one runs; for example, `mriRemoveSteadyStateVolumes` changes each
  scan's volume count. Store only the user's choices as traits at configure
  time, such as scan selections and rules like `referenceVolume="first"`.
  In `_run`, re-derive every session-dependent value from the session as it
  is then: volume counts, removed volumes, timing, file paths and product
  inputs. Treat values computed at configure time, including those shown in
  confirmation dialogs, as previews only. Only traits survive the
  `toJSON`/`fromJSON` rebuild, so private state set in `configure()` is gone
  by `_run` anyway.
- Add functions to an existing related class first. If a new class is needed,
  prefer the existing file that best fits its purpose. Ask before creating a
  new file.
- Handle failures with `pglMessages.warning`. Use the default `level=2` when
  an operation must stop, explain what went wrong, include a fix when known,
  and return cleanly. Reserve `level=1` for very minor issues that callers can
  safely ignore and where processing can continue.
- Put what happened first in every warning, error and status message, as
  one short line on its own, e.g. "GitHub could not build the PGL with
  FreeSurfer container: its build failed at its step 'Build and publish'."
  Then a blank line, then the details: why, where to look, and what to do.
  When other text comes before that line (e.g. earlier output in the same
  window or log), put a blank line before it too, so it stands apart.
  Say what actually happened (failed, still running, never started, not
  allowed) rather than a vague state such as "not ready", and check for it
  when it can be found out (e.g. ask GitHub how a build went rather than
  only noticing that its result is missing).
- No text in PGL's windows is smaller than the general settings' Minimum
  text size (`pgl.generalSettings()`, default 14 px; read only through
  `pglDialog._pglMinimumTextSize()`). Pass every style sheet or HTML that
  sets a font size in px through `_pglTextSizes(...)`, and every size given
  to `setPixelSize`/`setPointSize` through `_pglTextSize(...)`. A program PGL
  runs on its own (e.g. the confirm dialog's) gets the minimum passed to it.
- Make every text in PGL's windows readable by contrast: whitish text on a
  blackish background, or blackish on whitish, never dark text on mid gray
  (or light on light). Set both the text and the background color of
  whatever you style (labels, choices, tick boxes, fields, lists and trees,
  buttons, their disabled state), rather than leaving one to the parent's
  style or the system's appearance, which can pair them badly (e.g. black
  labels in a dialog whose parent paints it dark gray). PGL's dialogs are
  dark: use `_pglTraitsDialog._darkPalette()` and colors such as #eaecef
  text on #1e1f22/#2b2d31, and keep grayed-out text light enough to read
  (#9aa0a6, not darker).
- Make buttons in a dialog as wide as its input items (dropdowns, fields):
  in their column, with nothing to their left. Only a dialog with no input
  items there (just buttons, or only full-width controls such as
  `pgl.launcher()`'s) shows its buttons full width. `_pglTraitsDialog` does
  this for `isButton=True` traits by default; set `fieldWidth=True` or
  `False` on a button only to override it.
- Public API functions do not crash out. When one cannot do what it was
  asked (bad arguments, missing data, unreadable files, an unexpected
  error), it prints a `level=2` warning saying why (and the fix, when
  known) and returns a reasonable null value: None where it returns an
  object, an empty list or dict where it returns a collection. Catch
  unexpected errors at the public function (keep the work in a private
  helper that may raise, and wrap it). Prefer making the function work
  for more inputs over refusing them: e.g. `session.mri.getDataMatrix(10)`
  on an anatomy (a single 3D volume) returns its image as one volume,
  rather than failing because it is not a time series.
- Do not sandbox mglMetal. A sandboxed build can read only ~/Movies,
  ~/Pictures and ~/Downloads, so stimuli kept elsewhere (e.g. /Users/Shared,
  the Desktop) fail to load with "No permission for file". The mgl project
  (~/proj/mgl, metal/mglMetal.xcodeproj) builds with ENABLE_APP_SANDBOX = NO,
  and metal/mglMetal/mglMetal.entitlements has no
  com.apple.security.app-sandbox key. Keep them that way, and before
  committing a rebuilt metal/mglMetal.app, check that
  `pgl().getMetalSandbox(appPath)["sandboxed"]` is False (or that
  `codesign -d --entitlements - <app>` lists no app-sandbox). An app that is
  sandboxed can be fixed with `codesign --force --deep --sign - <app>`.
