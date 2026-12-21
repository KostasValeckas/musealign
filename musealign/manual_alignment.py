"""
Manual alignment of one exposure to the reference, set up from the output of
a pipeline run.

The exposure and the reference are prepared exactly as the pipeline does it
(all exposures of the pointing reprojected to the frame of the first one, the
common NaN edges cropped, the reference reprojected to that frame), so the
offsets found here are in the same convention as the output table:
``shift_image(exposure, tx, ty, rot)`` matches the reference, and (tx, ty) is
converted to RA / Dec offsets with the WCS of that frame.

The initial guess is taken, in this order, from ``--guess``, the row of the
exposure in the output table of the run, the median of the other exposures of
the same pointing in that table, or zero.

In the window the reference and the shifted exposure blink, the offsets are
set with sliders, and saved. The output tables of the run are never changed:
saving writes, in ``<output_dir>/manual_alignment``,

- ``Manual_<exposure>_alignment_output_table.fits`` with the one exposure (in
  the format of the output table, ALIGNMENT_QUALITY MANUAL, no errors),
- the difference image of the saved result.

If the output table of the run has FLUX_SCALE and BACKGROUND (run with
``--scale_ref``), they are fitted again for the saved offsets, as in the
pipeline (reference converted with ``--ref_filter``).

Example::

    musealign-manual IMAGE_FOV_..._0003.fits \\
        --output_dir results/NGC4535 --config_file NGC4535_sorted.json \\
        --input_dir /data/NGC4535/Alignment --ref_file_path ref.fits
"""

import json
import os
import pathlib
import warnings

import numpy as np

# name of the method column in the hybrid table (see hybrid_pipeline.py)
METHOD_COLUMN = "ALIGNMENT_METHOD"

# directory (inside the output directory of the run) for the results
MANUAL_DIR = "manual_alignment"

# method name of a result set by hand
MANUAL_METHOD_NAME = "Manual"

# output tables looked for in the output directory, in this order
RESULT_TABLE_NAMES = ("Hybrid", "FFT", "OpticalFlow", "PointSources", "NoAlignment")

# half ranges of the sliders around the initial guess
SLIDER_RANGE = (15.0, 1.5)  # pixels (tx, ty), degrees (rot)

# binning of the frames in the window (1: none; 2 made the display ~25 %
# faster, but blurred it)
DISPLAY_BIN = 1

# percentiles used to scale the frames for display
DISPLAY_PERCENTILES = (5, 99.5)

# time each frame is shown in the blink panel, and its limits for the keys
BLINK_INTERVAL = 500  # milliseconds
BLINK_INTERVAL_LIMITS = (50, 5000)  # milliseconds

# grid over the blinking images (at the axis ticks; key 'g', option --grid)
GRID_STYLE = dict(color="red", alpha=0.7, linewidth=1.0)


# ============================================================================
# Set-up from the output of the pipeline run
# ============================================================================


def find_results_table(output_dir, table_name=None, logger=None):
    """
    Find the output table of a pipeline run.

    Parameters
    ----------
    output_dir : str or pathlib.Path
        Output directory of the run (hybrid or single method).

    table_name : str, optional
        Method name of the table (``<table_name>_alignment_output_table.fits``).
        If None, the names in ``RESULT_TABLE_NAMES`` are tried in order.

    Returns
    -------
    name : str
        Method name of the table.

    table : astropy.table.Table
        The output table.
    """

    from astropy.table import Table

    names = (table_name,) if table_name else RESULT_TABLE_NAMES

    for name in names:
        filename = pathlib.Path(output_dir) / f"{name}_alignment_output_table.fits"
        if filename.exists():
            if logger:
                logger.info(f"Using output table {filename}")
            return name, Table.read(filename, mask_invalid=False)

    raise FileNotFoundError(
        f"No output table ({', '.join(f'{n}_alignment_output_table.fits' for n in names)}) "
        f"found in {output_dir}."
    )


def find_run_manifest(output_dir):
    """
    Read the run manifest (reference file and input directory of the run) from
    `output_dir`, or from one of its sub-directories (hybrid run).

    Returns the manifest as a dict, empty if there is none.
    """

    from musealign.pipeline import RUN_MANIFEST_NAME

    output_dir = pathlib.Path(output_dir)
    candidates = [output_dir / RUN_MANIFEST_NAME] + sorted(
        output_dir.glob(f"*/{RUN_MANIFEST_NAME}")
    )

    for candidate in candidates:
        if candidate.exists():
            try:
                with open(candidate) as f:
                    return json.load(f)
            except (OSError, ValueError):
                continue

    return {}


def find_exposure(config_dict, filename):
    """
    Find an exposure in the configuration by its file name.

    Returns (pointing, index of the exposure in the pointing, row index in the
    output table), or (None, None, None) if it is not in the configuration.
    """

    name = os.path.basename(str(filename))
    row = 0

    for pointing, exposures in config_dict.items():
        if pointing == "headers":
            continue
        for i, exposure in enumerate(exposures):
            if os.path.basename(str(exposure[2])) == name:
                return pointing, i, row + i
        row += len(exposures)

    return None, None, None


def find_table_row(table, date_obs, logger=None):
    """
    Row of the exposure with `date_obs` in the output table, or None.
    """

    rows = [
        k
        for k, value in enumerate(table["DATE_OBS"])
        if str(value).strip() == str(date_obs).strip()
    ]

    if not rows:
        return None

    if len(rows) > 1 and logger:
        logger.warning(
            f"DATE_OBS {date_obs} appears in {len(rows)} rows of the output table, "
            f"using the first one (row {rows[0]})."
        )

    return rows[0]


def prepare_frames(
    file_path,
    pointing_files,
    index,
    reference_file,
    ref_filter=None,
    ref_unit=None,
    logger=None,
    rotate_grid=False,
):
    """
    Prepare the exposure and the reference as the pipeline does for the
    science alignment (see ``AlignmentPipeline._run``).

    Parameters
    ----------
    file_path : str or pathlib.Path
        The exposure to align.

    pointing_files : list
        All exposures of its pointing, in configuration order (the exposure
        itself at `index`). If only the exposure is given, its own frame is
        used.

    index : int
        Index of the exposure in `pointing_files`.

    Other parameters and returns: see ``prepare_pointing`` (one of its
    entries, the one of `index`).
    """

    files = list(pointing_files)
    files[index] = file_path

    prepared = prepare_pointing(
        files,
        reference_file,
        ref_filter=ref_filter,
        ref_unit=ref_unit,
        logger=logger,
        rotate_grid=rotate_grid,
        indices=[index],
    )[index]

    if prepared is None:
        raise ValueError(
            f"{file_path} has no finite pixels after the preparation, it cannot be "
            f"aligned."
        )

    return prepared


def read_reference(reference_file, logger=None):
    """
    Read the reference image once (see ``prepare_pointing``).

    Returns
    -------
    tuple
        (data, hdul, wcs) of the reference.
    """

    from musealign.IO import read_fits_image, extract_image_wcs

    reference_wcs = extract_image_wcs(reference_file, logger=logger)
    read = read_fits_image(reference_file, logger=logger)

    if reference_wcs is None or read is None:
        raise ValueError(f"Could not read the reference {reference_file}.")

    return read[0], read[1], reference_wcs


def prepare_pointing(
    pointing_files,
    reference_file,
    ref_filter=None,
    ref_unit=None,
    logger=None,
    rotate_grid=False,
    indices=None,
    reference=None,
):
    """
    Prepare the exposures of a pointing and the reference as the pipeline does
    for the science alignment (see ``AlignmentPipeline._run``): all exposures
    reprojected to the frame of the first one, the common NaN edges cropped,
    the reference reprojected to that frame.

    Parameters
    ----------
    pointing_files : list
        All exposures of the pointing, in configuration order. If only one
        exposure is given, its own frame is used.

    reference_file : str
        Path of the reference image.

    ref_filter : str, optional
        If given, also the reference in MUSE units for the flux normalisation
        ("flux_reference"), as the pipeline with ``--scale_ref``: unit
        conversion with this filter and the pixel area factor.

    ref_unit : str, optional
        Unit of the reference, used instead of its BUNIT (``--ref_unit``).

    rotate_grid : bool, optional
        Common grid rotated along the field of view, as ``--rotate_grid`` of
        the pipeline. Default False.

    indices : list of int, optional
        The exposures to return (default: all).

    reference : tuple, optional
        The reference as read by ``read_reference``, so it is read only once
        for several pointings. Default: read from `reference_file`.

    Returns
    -------
    dict
        Index in `pointing_files` -> None if the exposure has no data on the
        common frame (e.g. a sky frame far from the first exposure), else dict
        with
        "reference" and "exposure" (2D arrays of the same shape), "wcs" (WCS
        of the common frame, used for the sky offsets), "hdul" (of the
        exposure, for the header entries of the output table),
        "flux_reference" (None without `ref_filter`), "grid_angle" (rotation
        of the common frame against the first exposure, degrees, for the
        north-up display of the QA plot), and "centre" and "pivot" ((x, y)
        rotation centre of the alignment and pointing position of the
        exposure on the common frame, for the output table convention, see
        ``geometry.alignment_to_table_offsets``).
    """

    from musealign.IO import read_fits_image, extract_image_wcs
    from musealign.geometry import (
        reproject_dithers,
        remove_nan_edges_dithers,
        reproject_image_to_target_wcs,
        pointing_pixel,
    )

    indices = list(range(len(pointing_files))) if indices is None else list(indices)

    arrays = []
    wcs_set = []
    hduls = []
    first_header = None

    for k, path in enumerate(pointing_files):
        wcs = extract_image_wcs(path, logger=logger, wcs_extension=1)
        read = read_fits_image(path, logger=logger, data_extension=1)

        if wcs is None or read is None:
            raise ValueError(f"Could not read the image or the WCS of {path}.")

        arrays.append(read[0])
        wcs_set.append(wcs)
        hduls.append(read[1])
        if k == 0:
            first_header = read[1][0].header

    # the WCS of the exposures themselves (pointing positions)
    exposure_wcs_set = list(wcs_set)

    # same frame and shape for all exposures of the pointing (as the pipeline:
    # the grid of the first exposure, with `rotate_grid` rotated along the
    # field of view)
    arrays, wcs_set, grid_angle = reproject_dithers(
        arrays,
        wcs_set,
        logger=logger,
        method="interpolation",
        header=first_header,
        return_angle=True,
        rotate_grid=rotate_grid,
    )

    original_shape = arrays[0].shape

    # rotation centre of the alignment and pointing position of the exposure
    # on the common frame, for the output table convention (the centre is the
    # same after the symmetric crop)
    centre = ((original_shape[1] - 1) / 2.0, (original_shape[0] - 1) / 2.0)

    arrays, edge_cut_value = remove_nan_edges_dithers(arrays, logger=logger)

    if reference is None:
        reference = read_reference(reference_file, logger=logger)
    reference_data, reference_hdul, reference_wcs = reference

    reference, _ = reproject_image_to_target_wcs(
        reference_data, reference_wcs, wcs_set[0], shape_out=original_shape
    )

    reference = reference[
        edge_cut_value : reference.shape[0] - edge_cut_value,
        edge_cut_value : reference.shape[1] - edge_cut_value,
    ]

    # the conversion and the area factor are constants, so they can be applied
    # after the reprojection
    flux_reference_base = None
    if ref_filter is not None:
        from musealign.flux import (
            reference_conversion_factor,
            pixel_area_factor,
            check_flux_scale_before_alignment,
        )

        conversion_factor = reference_conversion_factor(
            ref_filter, header=reference_hdul[0].header, logger=logger, unit=ref_unit
        )
        area_factor = pixel_area_factor(wcs_set[0], reference_wcs)
        flux_reference_base = reference * conversion_factor * area_factor

    prepared = {}

    for index in indices:

        file_path = pointing_files[index]
        exposure = arrays[index]

        if not np.any(np.isfinite(exposure)):
            if logger:
                logger.warning(
                    f"{file_path} has no finite pixels after the preparation (no "
                    f"data on the frame of the first exposure of the pointing)."
                )
            prepared[index] = None
            continue

        flux_reference = None
        if flux_reference_base is not None:
            # as the pipeline: the unit of the header, else the known WFI fix,
            # else an error (FluxScaleError)
            _, fix = check_flux_scale_before_alignment(
                exposure,
                flux_reference_base,
                logger=logger,
                name=f"({pathlib.Path(file_path).stem})",
                unit_source="--ref_unit" if ref_unit is not None else "its BUNIT",
                header=reference_hdul[0].header,
                allow_fix=ref_unit is None,
                details={
                    "reference file": reference_file,
                    "reference filter": ref_filter,
                    "unit conversion factor": f"{conversion_factor:.6g}",
                    "pixel area factor": f"{area_factor:.6g}",
                    "exposure": str(file_path),
                },
            )
            flux_reference = (
                flux_reference_base * fix if fix is not None else flux_reference_base
            )

        prepared[index] = dict(
            reference=reference,
            exposure=exposure,
            wcs=wcs_set[0],
            hdul=hduls[index],
            flux_reference=flux_reference,
            grid_angle=grid_angle,
            centre=centre,
            pivot=pointing_pixel(wcs_set[index], exposure_wcs_set[index]),
        )

    return prepared


def _row_to_pixels(table, row, wcs, centre, pivot):
    """
    (tx, ty, rot) of a row of the output table in pixels of `wcs` (internal
    convention, rotation about `centre`), or None if it has no result. Tables
    in the ESO MUSE pipeline convention are converted with the pointing
    position `pivot` (``geometry.table_offsets_to_alignment``), older tables
    (no OFFCONV keyword) with the old convention.
    """

    from musealign.IO import has_muse_offset_convention
    from musealign.geometry import (
        sky_translation_to_detector_translation,
        table_offsets_to_alignment,
    )

    dRA, dDEC, rot = (
        float(table["RA_OFFSET"][row]),
        float(table["DEC_OFFSET"][row]),
        float(table["ROTANGLE"][row]),
    )

    if not np.all(np.isfinite([dRA, dDEC, rot])):
        return None

    if has_muse_offset_convention(table):
        return table_offsets_to_alignment(wcs, dRA, dDEC, rot, centre, pivot)

    tx, ty = sky_translation_to_detector_translation(wcs, dRA, dDEC)

    return tx, ty, rot


def initial_guess(
    table, table_name, row, pointing_rows, wcs, centre, pivot, guess=None, logger=None
):
    """
    Initial guess (tx, ty, rot) for the manual alignment, see the module
    docstring for the order of the sources.

    Parameters
    ----------
    table : astropy.table.Table
        The output table of the run.

    table_name : str
        Its method name (for the log).

    row : int or None
        Row of the exposure in the table.

    pointing_rows : list
        Rows of the other exposures of the same pointing.

    wcs : astropy.wcs.WCS
        WCS of the common frame of the pointing.

    centre, pivot : tuple
        (x, y) rotation centre of the alignment and pointing position of the
        exposure on the common frame (``prepare_frames``). The rows of the
        other exposures are converted with the same pointing position (a
        rough guess only).

    guess : tuple, optional
        (tx, ty, rot) given by the user, used if not None.

    Returns
    -------
    (tx, ty, rot), source : the guess and a description of where it came from.
    """

    if guess is not None:
        return tuple(float(v) for v in guess), "given on the command line"

    if row is not None:
        values = _row_to_pixels(table, row, wcs, centre, pivot)
        if values is not None:
            method = (
                str(table[METHOD_COLUMN][row]).strip()
                if METHOD_COLUMN in table.colnames
                else table_name
            )
            return values, f"{table_name} output table ({method})"

    others = [
        _row_to_pixels(table, r, wcs, centre, pivot) for r in pointing_rows if r != row
    ]
    others = [values for values in others if values is not None]

    if others:
        values = tuple(float(v) for v in np.median(np.array(others), axis=0))
        if logger:
            logger.warning(
                f"No result for this exposure in the {table_name} output table: "
                f"using the median of {len(others)} other exposure(s) of the "
                f"pointing as initial guess. This is only a rough guess."
            )
        return values, f"median of {len(others)} other exposure(s) of the pointing"

    if logger:
        logger.warning(
            "No result for this exposure or its pointing in the output table: "
            "starting from zero offsets."
        )

    return (0.0, 0.0, 0.0), "none (zero)"


# ============================================================================
# Saving
# ============================================================================


def save_alignment(
    state,
    prepared,
    obs_name,
    manual_dir,
    header_entries,
    logger=None,
):
    """
    Write the result of the manual alignment (see the module docstring). The
    output tables of the run are not changed.

    Parameters
    ----------
    state : dict
        "tx", "ty", "rot" (pixels, degrees).

    prepared : dict
        Output of ``prepare_frames``.

    obs_name : str
        Name of the exposure for the file names.

    manual_dir : pathlib.Path
        Directory to write to.

    header_entries : list
        Header keywords of the identification columns (as in the pipeline).

    Returns
    -------
    str
        Short description of what was written.
    """

    from musealign.IO import (
        make_table_entry,
        write_final_results,
        QA_EXTENSION,
    )
    from musealign.flux import fit_flux_normalisation, shift_image_with_nans
    from musealign.geometry import alignment_to_table_offsets
    from musealign.methods import NoAlignment

    wcs = prepared["wcs"]

    # output table convention (ESO MUSE pipeline / pymusepipe), as the pipeline
    dRA, dDEC, rotangle = alignment_to_table_offsets(
        wcs,
        state["tx"],
        state["ty"],
        state["rot"],
        prepared["centre"],
        prepared["pivot"],
    )

    # set by hand: no errors, quality MANUAL
    quality, roundtrip = "MANUAL", np.nan

    # flux normalisation for the saved offsets, if the run has it
    flux = None
    if prepared.get("flux_reference") is not None:
        flux = fit_flux_normalisation(
            shift_image_with_nans(
                prepared["exposure"], state["tx"], state["ty"], state["rot"]
            ),
            prepared["flux_reference"],
            logger=logger,
            name=f"({obs_name})",
        )
        if logger:
            logger.info(
                f"Flux normalisation of {obs_name}: FLUX_SCALE = {flux[0]:.4g}, "
                f"BACKGROUND = {flux[1]:.4g}"
            )

    manual_dir.mkdir(parents=True, exist_ok=True)

    # 1) table of this exposure alone (identification columns from the header,
    #    as in the pipeline)
    table_entry = make_table_entry(
        prepared["hdul"],
        dRA,
        np.nan,
        dDEC,
        np.nan,
        rotangle,
        np.nan,
        output_table_entries=header_entries,
        logger=logger,
    )

    write_final_results(
        [tuple(value for _, value in table_entry.items())],
        method_name=f"{MANUAL_METHOD_NAME}_{obs_name}",
        path=str(manual_dir),
        logger=logger,
        flux_columns=[flux] if flux is not None else None,
        quality_columns=[(quality, roundtrip)],
    )

    written = [f"Manual_{obs_name}_alignment_output_table.fits"]

    # 2) difference image of the saved result, as in the pipeline QA
    qa = NoAlignment(QA_path=manual_dir)
    qa.name = MANUAL_METHOD_NAME
    qa.display_rotation = prepared.get("grid_angle", 0.0)
    qa.plot_difference_image(
        prepared["reference"],
        prepared["exposure"],
        state["tx"],
        state["ty"],
        state["rot"],
        obs_name,
        custom_title=f"{obs_name}: {MANUAL_METHOD_NAME} alignment",
    )
    written.append(f"difference_image_{obs_name}_{MANUAL_METHOD_NAME}.{QA_EXTENSION}")

    if logger:
        logger.info(
            f"Saved the {MANUAL_METHOD_NAME} alignment of {obs_name}: tx = "
            f"{state['tx']:.3f}, ty = {state['ty']:.3f}, rot = {state['rot']:.4f} "
            f"(RA_OFFSET {dRA * 3600:.4f} arcsec, DEC_OFFSET {dDEC * 3600:.4f} arcsec, "
            f"ROTANGLE {rotangle:.4f} deg, ESO MUSE pipeline convention) "
            f"to {manual_dir}"
        )

    return ", ".join(written)


# ============================================================================
# Interactive window
# ============================================================================


def _normalise(image):
    """Scale an image to roughly [0, 1] with the ``DISPLAY_PERCENTILES`` (NaN kept)."""
    lo, hi = np.nanpercentile(image, DISPLAY_PERCENTILES)
    return (image - lo) / (hi - lo if hi > lo else 1.0)


def _bin_image(image, factor):
    """Mean of factor x factor blocks (NaN where a block has no data); the last rows / columns are dropped if they do not fill a block."""
    if factor <= 1:
        return np.asarray(image, dtype=float)
    ny, nx = (s // factor * factor for s in image.shape)
    blocks = np.asarray(image[:ny, :nx], dtype=float).reshape(
        ny // factor, factor, nx // factor, factor
    )
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(blocks, axis=(1, 3))


def _display_shift(image, tx, ty, rot, centre):
    """
    Fast, low quality rotate-then-shift for the display: one bilinear
    interpolation (``scipy.ndimage.affine_transform``, order 1), NaN outside
    the frame. Same convention as ``geometry.transformation_matrix``.
    """
    from scipy.ndimage import affine_transform
    from musealign.geometry import transformation_matrix

    # output pixel -> input pixel, (x, y) swapped to (row, column)
    inverse = np.linalg.inv(transformation_matrix(tx, ty, rot, centre))
    return affine_transform(
        image,
        inverse[:2, :2][::-1, ::-1],
        offset=inverse[:2, 2][::-1],
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )


class ManualAlignmentWindow:
    """
    Interactive matplotlib window for the manual alignment of one exposure.

    One panel blinks the reference and the shifted exposure (every
    ``BLINK_INTERVAL`` ms). The display is fast and of lower quality than the
    pipeline (one bilinear interpolation, frames binned by ``DISPLAY_BIN`` if
    above 1); the saved result uses the full frames with the pipeline's
    interpolation.

    Sliders set tx, ty (pixels) and the rotation (degrees). "Reset" goes back
    to the initial guess, "Save" writes the current values (one-exposure
    table, see ``save_alignment``).

    Keys: space pauses / resumes the blinking, 'b' shows the other frame (and
    pauses), '[' and ']' make the blinking slower / faster.
    """

    def __init__(
        self,
        reference,
        exposure,
        guess,
        guess_source,
        obs_name,
        save_fn,
        logger=None,
        info="",
        warn_unsaved=True,
        grid=False,
    ):
        """
        Set up the window and load the first exposure (``load_exposure``).

        Parameters
        ----------
        reference, exposure : np.2darray
            The prepared frames (``prepare_frames``).

        guess : tuple
            Initial (tx, ty, rot).

        guess_source : str
            Where the guess came from (shown in the window).

        obs_name : str
            Name of the exposure.

        save_fn : callable
            save_fn(state) -> str, see ``save_alignment``.

        info : str, optional
            Extra line for the status line (e.g. the position in a run).

        warn_unsaved : bool, optional
            Log a warning if the window is closed without saving. Default True.

        grid : bool, optional
            Start with the grid shown (key 'g' or the check box). Default False.
        """

        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib.widgets import Button, CheckButtons, Slider, TextBox

        # 'g' / 'G' toggle the axis grid by default; 'g' is ours
        for key in ("keymap.grid", "keymap.grid_minor"):
            plt.rcParams[key] = [k for k in plt.rcParams[key] if k not in ("g", "G")]

        self.plt = plt
        self.logger = logger
        self.warn_unsaved = warn_unsaved
        self.message = ""
        self._syncing = False

        self.blink_showing_reference = True
        self.blinking = True

        self.fig = plt.figure(figsize=(10, 10))

        self.ax_blink = self.fig.add_axes([0.08, 0.31, 0.84, 0.60])
        # both frames are normalised to ~[0, 1] (_normalise), so one scale fits
        # both; NaN opaque, so the blitted frames cover each other completely
        self.blink_image = self.ax_blink.imshow(
            np.zeros((2, 2)),
            cmap=plt.get_cmap("gray").with_extremes(bad="0.25"),
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
        self.ax_blink.set_xlabel("X Pixel")
        self.ax_blink.set_ylabel("Y Pixel")

        # grid at the axis ticks, drawn over the image (blitted, see _on_draw)
        self.grid_lines = LineCollection([], **GRID_STYLE)
        self.grid_lines.set_visible(grid)
        self.ax_blink.add_collection(self.grid_lines, autolim=False)

        ax = self.fig.add_axes([0.86, 0.925, 0.12, 0.045])
        self.grid_button = CheckButtons(
            ax,
            ["grid (g)"],
            [grid],
            frame_props=dict(edgecolor="white"),
            check_props=dict(facecolor="deepskyblue"),
        )
        self.grid_button.on_clicked(lambda _label: self._toggle_grid())

        # current values and NCC (above the panel)
        self.value_text = self.fig.text(0.5, 0.955, "", ha="center", fontsize=10)

        # sliders: the initial guess +/- SLIDER_RANGE (set by load_exposure)
        self.sliders = {}
        for k, (key, label) in enumerate(
            (("tx", "tx [px]"), ("ty", "ty [px]"), ("rot", "rot [deg]"))
        ):
            ax = self.fig.add_axes([0.14, 0.21 - 0.045 * k, 0.50, 0.03])
            slider = Slider(
                ax,
                label,
                -1.0,
                1.0,
                valinit=0.0,
                valfmt="%.3f" if key != "rot" else "%.4f",
                color="deepskyblue",
            )
            # drawn by _blit, not with a redraw of the whole figure
            slider.drawon = False
            slider.on_changed(lambda value, key=key: self._on_slider(key, value))
            self.sliders[key] = slider

        # fields to type the values (in place of the value text of the sliders)
        self.text_boxes = {}
        for k, key in enumerate(("tx", "ty", "rot")):
            self.sliders[key].valtext.set_visible(False)
            ax = self.fig.add_axes([0.655, 0.21 - 0.045 * k, 0.075, 0.03])
            box = TextBox(ax, "", initial="", color="0.15", hovercolor="0.25")
            box.text_disp.set_color("white")
            box.on_submit(lambda text, key=key: self._on_text(key, text))
            self.text_boxes[key] = box

        self.buttons = {}
        for k, (label, callback) in enumerate(
            (
                ("Reset", self._on_reset),
                ("Save", self._on_save),
            )
        ):
            ax = self.fig.add_axes([0.74, 0.17 - 0.07 * k, 0.15, 0.045])
            button = Button(ax, label, color="0.2", hovercolor="0.35")
            button.on_clicked(callback)
            self.buttons[label] = button

        self.status_text = self.fig.text(0.02, 0.005, "", fontsize=8, va="bottom")

        # blitting: a full redraw of the figure takes ~100 ms, so slider moves
        # and blinks redraw only these artists over a saved background
        self.animated = [
            self.blink_image,
            self.grid_lines,
            self.ax_blink.title,
            self.value_text,
            *(slider.ax for slider in self.sliders.values()),
            *(box.ax for box in self.text_boxes.values()),
        ]
        for artist in self.animated:
            artist.set_animated(True)
        self._background = None

        self.fig.canvas.mpl_connect("draw_event", self._on_draw)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("close_event", self._on_close)

        self.blink_timer = self.fig.canvas.new_timer(interval=BLINK_INTERVAL)
        self.blink_timer.add_callback(self._on_blink)

        self.load_exposure(
            reference, exposure, guess, guess_source, obs_name, save_fn, info=info
        )
        self.blink_timer.start()

    def load_exposure(
        self, reference, exposure, guess, guess_source, obs_name, save_fn, info=""
    ):
        """
        Show a (new) exposure: frames, initial guess, slider ranges and titles
        (parameters as in ``__init__``).
        """

        self.obs_name = obs_name
        self.save_fn = save_fn
        self.guess = tuple(float(v) for v in guess)
        self.guess_source = guess_source
        self.info = info
        self.saved = False
        self.message = ""

        # binned display frames; the rotation centre of the full frame
        # (scipy.ndimage.rotate: the middle of the array) in binned pixels
        self.reference_display = _bin_image(_normalise(reference), DISPLAY_BIN)
        self.exposure_display = _bin_image(_normalise(exposure), DISPLAY_BIN)
        ny, nx = exposure.shape
        self.display_centre = (
            ((nx - 1) / 2 - (DISPLAY_BIN - 1) / 2) / DISPLAY_BIN,
            ((ny - 1) / 2 - (DISPLAY_BIN - 1) / 2) / DISPLAY_BIN,
        )

        # the binned frame drawn over the pixels of the full frame
        extent = (
            -0.5,
            self.reference_display.shape[1] * DISPLAY_BIN - 0.5,
            self.reference_display.shape[0] * DISPLAY_BIN - 0.5,
            -0.5,
        )
        self.blink_image.set_extent(extent)
        self.ax_blink.set_xlim(extent[0], extent[1])
        self.ax_blink.set_ylim(extent[2], extent[3])

        self._set_state(*self.guess)

        # slider ranges around the new guess
        self._syncing = True
        for key, half_range in (
            ("tx", SLIDER_RANGE[0]),
            ("ty", SLIDER_RANGE[0]),
            ("rot", SLIDER_RANGE[1]),
        ):
            slider = self.sliders[key]
            value = self.state[key]
            slider.valmin, slider.valmax = value - half_range, value + half_range
            slider.ax.set_xlim(slider.valmin, slider.valmax)
            # the filled bar starts at valmin, the thin line marks the guess
            slider.poly.set_x(slider.valmin)
            slider.vline.set_xdata([value, value])
            slider.valinit = value
            slider.set_val(value)
        self._syncing = False

        self.fig.suptitle(obs_name, fontsize=10)
        if self.fig.canvas.manager is not None:
            self.fig.canvas.manager.set_window_title(f"Manual alignment: {obs_name}")

        self._update()

    # -- state ------------------------------------------------------------

    def _set_state(self, tx, ty, rot):
        """Set the current values."""
        self.state = dict(tx=float(tx), ty=float(ty), rot=float(rot))

    def _sync_sliders(self):
        """Put the current values on the sliders (re-centred if a value is outside)."""
        self._syncing = True
        for key, slider in self.sliders.items():
            value = self.state[key]
            if not slider.valmin <= value <= slider.valmax:
                half_range = (slider.valmax - slider.valmin) / 2
                slider.valmin, slider.valmax = value - half_range, value + half_range
                slider.ax.set_xlim(slider.valmin, slider.valmax)
                slider.poly.set_x(slider.valmin)
            slider.set_val(value)
        self._syncing = False

    # -- drawing ------------------------------------------------------------

    def _aligned(self):
        """The binned display exposure, rotated and shifted by the current values."""
        return _display_shift(
            self.exposure_display,
            self.state["tx"] / DISPLAY_BIN,
            self.state["ty"] / DISPLAY_BIN,
            self.state["rot"],
            self.display_centre,
        )

    def _correlation(self, aligned):
        """Normalised cross-correlation of the display frames, over the pixels both cover."""
        from musealign.stats import masked_ncc

        mask = np.isfinite(self.reference_display) & np.isfinite(aligned)
        if mask.sum() < 100:
            return np.nan
        return masked_ncc(
            np.nan_to_num(self.reference_display), np.nan_to_num(aligned), mask
        )

    def _show_blink_frame(self, aligned=None):
        """Show the current frame of the blink panel (reference or aligned exposure)."""
        if self.blink_showing_reference:
            self.blink_image.set_data(self.reference_display)
        else:
            self.blink_image.set_data(self._aligned() if aligned is None else aligned)
        frame = "REFERENCE" if self.blink_showing_reference else "EXPOSURE"
        state = "" if self.blinking else " (paused, space resumes)"
        self.ax_blink.set_title(f"Blink: {frame}{state}")

    def _on_draw(self, _event):
        """After a full redraw: save the background and draw the animated artists."""
        self._background = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        # the ticks (and so the grid) change with the zoom
        self._set_grid_lines()
        for artist in self.animated:
            self.fig.draw_artist(artist)

    def _set_grid_lines(self):
        """Put the grid lines at the current axis ticks."""
        x0, x1 = sorted(self.ax_blink.get_xlim())
        y0, y1 = sorted(self.ax_blink.get_ylim())
        segments = [
            [(x, y0), (x, y1)] for x in self.ax_blink.get_xticks() if x0 <= x <= x1
        ] + [[(x0, y), (x1, y)] for y in self.ax_blink.get_yticks() if y0 <= y <= y1]
        self.grid_lines.set_segments(segments)

    def _toggle_grid(self):
        """Show / hide the grid."""
        self.grid_lines.set_visible(not self.grid_lines.get_visible())
        self._set_grid_lines()
        self._blit()

    def _blit(self):
        """Redraw only the animated artists (fast), or everything before the first draw."""
        if self._background is None:
            self.fig.canvas.draw_idle()
            return
        self.fig.canvas.restore_region(self._background)
        for artist in self.animated:
            self.fig.draw_artist(artist)
        self.fig.canvas.blit(self.fig.bbox)

    def _update_frames(self, blit=True):
        """Update the blink panel and the values line (and blit them)."""
        aligned = self._aligned()
        self._show_blink_frame(aligned)
        self.value_text.set_text(
            f"tx = {self.state['tx']:.3f} px, ty = {self.state['ty']:.3f} px, "
            f"rot = {self.state['rot']:.4f} deg   (NCC "
            f"{self._correlation(aligned):.4f})"
        )
        # the fields show the current values (not while one is being edited);
        # set directly, set_val would redraw the whole figure
        for key, box in self.text_boxes.items():
            if not box.capturekeystrokes:
                box.text_disp.set_text(self._format_value(key))
        if blit:
            self._blit()

    def _format_value(self, key):
        """A current value as shown in its field."""
        return f"{self.state[key]:.4f}" if key == "rot" else f"{self.state[key]:.3f}"

    def _update(self):
        """Update everything, including the status line (full redraw)."""

        self._update_frames(blit=False)

        self.status_text.set_text(
            (f"{self.info}\n" if self.info else "")
            + f"Initial guess: {self.guess_source} ({self.guess[0]:.3f}, "
            f"{self.guess[1]:.3f}, {self.guess[2]:.4f}).   Blink "
            f"{self.blink_timer.interval} ms: "
            f"space pauses, 'b' flips, '[' ']' slower / faster, 'g' grid.   Type a "
            f"value in a field and press Enter."
            + (f"   Display binned {DISPLAY_BIN}x{DISPLAY_BIN}." if DISPLAY_BIN > 1 else "")
            + "\n"
            + (self.message or " ")
        )

        self.fig.canvas.draw_idle()

    def _show_message(self, message):
        """Show a message in the status line and draw it right away (before a long step)."""
        self.message = message
        self._update()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    # -- callbacks ------------------------------------------------------------

    def _on_text(self, key, text):
        """A value was typed into a field (Enter)."""
        try:
            value = float(text)
        except ValueError:
            self.message = f"Not a number: {text!r}"
            self._update()
            return
        values = {k: self.state[k] for k in ("tx", "ty", "rot")}
        values[key] = value
        self._set_state(values["tx"], values["ty"], values["rot"])
        self.message = ""
        # the sliders follow (their range is moved if the value is outside)
        self._sync_sliders()
        self._update()

    def _typing(self):
        """True while one of the fields is being edited (keys go to the field)."""
        return any(box.capturekeystrokes for box in self.text_boxes.values())

    def _on_slider(self, key, value):
        """A slider was moved."""
        if self._syncing:
            return
        values = {k: self.state[k] for k in ("tx", "ty", "rot")}
        values[key] = float(value)
        self._set_state(values["tx"], values["ty"], values["rot"])
        self._update_frames()

    def _flip_blink_frame(self):
        """Show the other frame in the blink panel."""
        self.blink_showing_reference = not self.blink_showing_reference
        self._show_blink_frame()
        self._blit()

    def _on_blink(self):
        """Timer callback: switch the blink panel to the other frame."""
        if self.blinking:
            self._flip_blink_frame()

    def _on_key(self, event):
        """Keyboard controls of the blinking."""
        if self._typing():
            return
        if event.key == "g":
            # through the check box, so it shows the state (it calls _toggle_grid)
            self.grid_button.set_active(0)
        elif event.key == " ":
            self.blinking = not self.blinking
            self._show_blink_frame()
            self._blit()
        elif event.key == "b":
            self.blinking = False
            self._flip_blink_frame()
        elif event.key in ("[", "]"):
            interval = (
                self.blink_timer.interval / 2
                if event.key == "]"
                else self.blink_timer.interval * 2
            )
            self.blink_timer.interval = int(np.clip(interval, *BLINK_INTERVAL_LIMITS))
            self._update()

    def _on_reset(self, _event):
        """Go back to the initial guess."""
        self._set_state(*self.guess)
        self.message = ""
        self._sync_sliders()
        self._update()

    def _on_save(self, _event):
        """Save the current values."""
        self._show_message("Saving ...")
        try:
            written = self.save_fn(dict(self.state))
        except Exception as error:
            if self.logger:
                self.logger.exception("Saving the manual alignment failed")
            self.message = f"Saving failed: {error!r}, see the log."
        else:
            self.saved = True
            self.message = f"Saved: {written}"
        self._update()

    def _on_close(self, _event):
        """Stop the blinking; warn if the window is closed without saving."""
        self.blink_timer.stop()
        if self.warn_unsaved and not self.saved and self.logger:
            self.logger.warning(
                f"Manual alignment window of {self.obs_name} closed without saving."
            )

    def show(self):
        """Open the window (blocks until it is closed)."""
        self.plt.show()


# ============================================================================
# Command line
# ============================================================================

def main():
    """
    Command line entry point (musealign-manual): manual alignment of one exposure.
    """

    import argparse

    parser = argparse.ArgumentParser(
        description="Manual alignment of one exposure, set up from the output of "
        "a pipeline run."
    )

    parser.add_argument(
        "file",
        type=str,
        help="The exposure to align: a path, or a file name in the input directory.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=".",
        help="Output directory of the pipeline run (hybrid or single method). The "
        "initial guess is taken from its output table, and the results are written "
        f"to <output_dir>/{MANUAL_DIR}. Default is the current working directory.",
    )

    parser.add_argument(
        "--config_file",
        type=str,
        default=None,
        help="Configuration file of the run. Needed to prepare the frames exactly "
        "as the pipeline (common frame of the pointing). "
        "Without it the exposure is aligned in its own frame (the rotation centre "
        "can then differ slightly from the pipeline's).",
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        default=None,
        help="Directory of the exposures. Default: the directory of `file` if it is "
        "a path, else the input directory of the run (run manifest).",
    )

    parser.add_argument(
        "--ref_file_path",
        type=str,
        default=None,
        help="Path of the reference file. Default: the reference file of the run "
        "(run manifest).",
    )

    parser.add_argument(
        "--table",
        type=str,
        default=None,
        help="Method name of the output table to take the initial guess from "
        f"(<table>_alignment_output_table.fits). Default: the first of "
        f"{', '.join(RESULT_TABLE_NAMES)} that exists.",
    )

    parser.add_argument(
        "--guess",
        type=float,
        nargs=3,
        default=None,
        metavar=("TX", "TY", "ROT"),
        help="Initial guess in pixels and degrees, instead of the output table.",
    )

    parser.add_argument(
        "--grid",
        action="store_true",
        help="Start with a grid over the blinking images (key 'g' toggles it). "
        "Default is False.",
    )

    parser.add_argument(
        "--ref_filter",
        type=str,
        default="WFI_BB",
        help="Filter of the reference for the unit conversion, used when the output "
        "table of the run has FLUX_SCALE and BACKGROUND (as --ref_filter of the "
        "pipeline). Default is 'WFI_BB'.",
    )

    parser.add_argument(
        "--ref_unit",
        type=str,
        default=None,
        help="Unit of the reference (e.g. 'uJy'), used instead of its BUNIT keyword, "
        "as --ref_unit of the pipeline. Default: BUNIT.",
    )

    parser.add_argument(
        "--rotate_grid",
        action="store_true",
        help="If set, use the common grid rotated along the field of view, as "
        "--rotate_grid of the pipeline (the interactive panels then show the "
        "rotated grid, the saved QA plot is north up). Default is False.",
    )

    parser.add_argument(
        "--n_cores",
        type=int,
        default=None,
        help="Maximum number of CPU cores (threads) to use. By default the numerical "
        "libraries (numpy / scipy) use all cores of the machine, also on a cluster "
        "node where the job was given fewer. Default: no limit.",
    )

    args = parser.parse_args()

    # before the heavy imports, see logger.limit_cores
    from musealign.logger import limit_cores

    if args.n_cores is not None and args.n_cores < 1:
        parser.error("--n_cores must be at least 1")
    limit_cores(args.n_cores)

    from astropy.io import fits

    from musealign.logger import get_logger, log_run_environment
    from musealign.IO import (
        OUTPUT_TABLE_ENTRIES,
        FLUX_COLUMNS,
        has_muse_offset_convention,
    )

    manual_dir = pathlib.Path(args.output_dir) / MANUAL_DIR
    manual_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger(manual_dir)
    log_run_environment(logger)

    manifest = find_run_manifest(args.output_dir)

    config = None
    if args.config_file is not None:
        with open(args.config_file, "r") as f:
            config = json.load(f)

    # where the files are
    if args.input_dir is not None:
        input_dir = args.input_dir
    elif os.path.dirname(args.file):
        input_dir = os.path.dirname(args.file)
    else:
        input_dir = manifest.get("input_dir", ".")

    file_path = (
        args.file if os.path.exists(args.file) else os.path.join(input_dir, args.file)
    )
    reference_file = args.ref_file_path or manifest.get("reference_file")

    for description, path in (("exposure", file_path), ("reference", reference_file)):
        if path is None or not os.path.exists(path):
            raise FileNotFoundError(
                f"The {description} {path} does not exist (the paths of the run "
                f"manifest are those of the machine the pipeline ran on). Give it "
                f"with " + ("`file` / --input_dir." if description == "exposure" else "--ref_file_path.")
            )

    obs_name = pathlib.Path(file_path).stem

    logger.info(f"Manual alignment of {file_path}")
    logger.info(f"Reference file: {reference_file}")
    logger.info(f"Output directory of the run: {args.output_dir}")

    table_name, table = find_results_table(
        args.output_dir, table_name=args.table, logger=logger
    )

    if not has_muse_offset_convention(table):
        logger.warning(
            f"The {table_name} output table has no OFFCONV = 'MUSE' keyword: it was "
            f"written before the change to the ESO MUSE pipeline convention, its "
            f"offsets are read in the old convention."
        )

    # the exposures of the pointing, as in the pipeline
    pointing, index, config_row = (None, None, None)
    if config is not None:
        pointing, index, config_row = find_exposure(config, file_path)
        if pointing is None:
            logger.warning(
                f"{os.path.basename(file_path)} is not in {args.config_file}, "
                f"aligning it in its own frame."
            )
    else:
        logger.warning(
            "No --config_file: aligning the exposure in its own frame, not in the "
            "common frame of its pointing as the pipeline does (the rotation "
            "centre can differ slightly from the pipeline's)."
        )

    if pointing is not None:
        exposures = config[pointing]
        pointing_files = [
            file_path if k == index else os.path.join(input_dir, exposure[2])
            for k, exposure in enumerate(exposures)
        ]
        logger.info(
            f"Pointing {pointing}, exposure {index + 1} of {len(exposures)}: "
            f"preparing the frames of the {len(exposures)} exposures."
        )
    else:
        pointing_files, index = [file_path], 0

    # refit the flux normalisation when saving if the run has it
    ref_filter = None
    if all(column in table.colnames for column in FLUX_COLUMNS):
        ref_filter = args.ref_filter
        logger.info(
            f"The {table_name} output table has {', '.join(FLUX_COLUMNS)}: they are "
            f"fitted again for the saved offsets (reference filter {ref_filter})."
        )

    prepared = prepare_frames(
        file_path,
        pointing_files,
        index,
        reference_file,
        ref_filter=ref_filter,
        ref_unit=args.ref_unit,
        logger=logger,
        rotate_grid=args.rotate_grid,
    )

    # row of the exposure in the output table
    date_obs = fits.getheader(file_path, 0).get("DATE-OBS")
    row = find_table_row(table, date_obs, logger=logger)

    if row is None:
        logger.warning(
            f"DATE-OBS {date_obs} of {file_path} is not in the {table_name} output "
            f"table: the initial guess comes from the other exposures of the "
            f"pointing (if any)."
        )
    elif config_row is not None and config_row != row:
        logger.warning(
            f"The exposure is row {config_row} of the configuration but row {row} "
            f"of the output table (by DATE_OBS). Was the run made with this "
            f"configuration?"
        )

    # rows of the other exposures of the pointing (for the guess)
    if pointing is not None:
        first_row = config_row - index
        pointing_rows = list(range(first_row, first_row + len(config[pointing])))
        pointing_rows = [r for r in pointing_rows if r < len(table)]
    elif row is not None and int(table["POINTING_OBS"][row]) >= 0:
        pointing_rows = [
            r
            for r in range(len(table))
            if int(table["POINTING_OBS"][r]) == int(table["POINTING_OBS"][row])
        ]
    else:
        pointing_rows = []

    guess, guess_source = initial_guess(
        table,
        table_name,
        row,
        pointing_rows,
        prepared["wcs"],
        prepared["centre"],
        prepared["pivot"],
        guess=args.guess,
        logger=logger,
    )

    logger.info(
        f"Initial guess from {guess_source}: tx = {guess[0]:.3f}, ty = "
        f"{guess[1]:.3f}, rot = {guess[2]:.4f}"
    )

    header_entries = (
        list(config["headers"].values()) if config is not None else OUTPUT_TABLE_ENTRIES
    )

    def save(state):
        """Saving for the window, see ``save_alignment``."""
        return save_alignment(
            state,
            prepared,
            obs_name,
            manual_dir,
            header_entries,
            logger=logger,
        )

    window = ManualAlignmentWindow(
        prepared["reference"],
        prepared["exposure"],
        guess,
        guess_source,
        obs_name,
        save_fn=save,
        logger=logger,
        grid=args.grid,
    )
    window.show()


if __name__ == "__main__":
    main()
