"""
Blink the mosaic of a finished run against the reference.

Opens the mosaic FITS file written by the mosaic QA at the end of a run
(``mosaic_<name>.fits``, see ``mosaic.py``): the mosaic of all exposures with a
result, made with the original WCS (``BEFORE``) and with the WCS corrected by
the output table (``AFTER``), and the reference on the same grid
(``REFERENCE``). The window blinks the reference against one of the two
mosaics; switching between them shows whether the alignment improved the
match. Nothing is written.

The reference is shown in the unit of the mosaic (the flux match of the mosaic
QA, keywords MOSFSCAL / MOSBKGND), and only where the shown mosaic has data.
All frames share one display scale, so differences in brightness are real.

Example::

    musealign-mosaic-blink NGC1365_HYBRID
    musealign-mosaic-blink NGC1365_HYBRID/final_difference_images/mosaic_Hybrid.fits
"""

import pathlib

import numpy as np

from musealign.manual_alignment import (
    BLINK_INTERVAL,
    BLINK_INTERVAL_LIMITS,
    GRID_STYLE,
)

# directories of a run with the mosaic FITS file (hybrid run, single method run)
MOSAIC_DIRS = ("final_difference_images", "aligment_QA/science")

# percentiles of the aligned mosaic for the display scale
DISPLAY_PERCENTILES = (1, 99.8)

# softening of the asinh display stretch (smaller: more of the faint parts)
ASINH_SOFTENING = 0.05

# margin around the area with data in the initial view
ZOOM_MARGIN = 20  # pixels

# labels of the two mosaics
WCS_LABELS = {"BEFORE": "Original WCS", "AFTER": "Aligned WCS"}


def find_mosaic_file(path):
    """
    Find the mosaic FITS file of a run.

    Parameters
    ----------
    path : str or pathlib.Path
        A mosaic FITS file, or the output directory of a run (the hybrid
        mosaic is preferred if there are several).

    Returns
    -------
    pathlib.Path
        The mosaic FITS file.
    """

    path = pathlib.Path(path)

    if path.is_file():
        return path

    if not path.is_dir():
        raise FileNotFoundError(f"{path} is neither a mosaic FITS file nor a directory.")

    candidates = []
    for directory in (path, *(path / d for d in MOSAIC_DIRS)):
        candidates += sorted(directory.glob("mosaic_*.fits"))

    if not candidates:
        raise FileNotFoundError(
            f"No mosaic_*.fits in {path} or in its {' / '.join(MOSAIC_DIRS)}. The "
            f"mosaic is made at the end of a run (or with dev/plot_mosaic.py)."
        )

    for candidate in candidates:
        if candidate.name == "mosaic_Hybrid.fits":
            return candidate

    return candidates[0]


def read_mosaic(mosaic_file):
    """
    Read the mosaics and the reference, the reference in the unit of the mosaic.

    Parameters
    ----------
    mosaic_file : pathlib.Path
        Mosaic FITS file written by ``mosaic.plot_mosaic_difference``.

    Returns
    -------
    dict
        "BEFORE", "AFTER", "REFERENCE" (np.2darray), "flux_matched" (bool) and
        "header" (primary header).
    """

    from astropy.io import fits

    with fits.open(mosaic_file) as hdul:
        frames = {
            key: np.asarray(hdul[key].data, dtype=float)
            for key in ("BEFORE", "AFTER", "REFERENCE")
        }
        reference_header = hdul["REFERENCE"].header
        primary_header = hdul[0].header.copy()

    # reference = MOSFSCAL * (AFTER + MOSBKGND), see mosaic.py
    flux_scale = reference_header.get("MOSFSCAL")
    background = reference_header.get("MOSBKGND")
    flux_matched = flux_scale is not None and background is not None and flux_scale != 0

    if flux_matched:
        frames["REFERENCE"] = frames["REFERENCE"] / flux_scale - background
    else:
        # no flux match: bring the reference to the level of the mosaic
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.nanpercentile(frames["AFTER"], 99) / np.nanpercentile(
                frames["REFERENCE"], 99
            )
        if np.isfinite(ratio) and ratio > 0:
            frames["REFERENCE"] = frames["REFERENCE"] * ratio

    frames["flux_matched"] = flux_matched
    frames["header"] = primary_header

    return frames


class MosaicBlinkWindow:
    """
    Interactive matplotlib window that blinks the reference against the
    mosaic with the original or with the aligned WCS.

    Keys: 'w' switches between the original and the aligned WCS (also the
    buttons), space pauses / resumes the blinking, 'b' shows the other frame
    (and pauses), '[' and ']' make the blinking slower / faster, 'g' shows /
    hides a grid (also the check box). Zoom and pan with the toolbar; they are
    kept while blinking.
    """

    def __init__(self, frames, title, blink_interval=BLINK_INTERVAL, grid=False):
        """
        Set up the window.

        Parameters
        ----------
        frames : dict
            Output of ``read_mosaic``.

        title : str
            Shown above the image (e.g. the file name).

        blink_interval : int
            Time each frame is shown, in milliseconds.

        grid : bool, optional
            Start with the grid shown. Default False.
        """

        import matplotlib.pyplot as plt
        from matplotlib.widgets import CheckButtons, RadioButtons

        # 'g' / 'G' toggle the axis grid by default; 'g' is ours
        for key in ("keymap.grid", "keymap.grid_minor"):
            plt.rcParams[key] = [k for k in plt.rcParams[key] if k not in ("g", "G")]
        from astropy.visualization import AsinhStretch, ImageNormalize

        from musealign.stats import masked_ncc

        self.plt = plt
        self.frames = frames
        self.title = title
        self.mosaic_key = "AFTER"
        self.showing_reference = True
        self.blinking = True

        # the reference only where the shown mosaic has data
        self.references = {
            key: np.where(np.isfinite(frames[key]), frames["REFERENCE"], np.nan)
            for key in WCS_LABELS
        }

        # NCC with the reference over the pixels covered by both mosaics
        common = (
            np.isfinite(frames["BEFORE"])
            & np.isfinite(frames["AFTER"])
            & np.isfinite(frames["REFERENCE"])
        )
        self.ncc = {
            key: masked_ncc(
                np.nan_to_num(frames["REFERENCE"]), np.nan_to_num(frames[key]), common
            )
            if common.sum() >= 100
            else np.nan
            for key in WCS_LABELS
        }

        # one display scale for all frames
        vmin, vmax = np.nanpercentile(frames["AFTER"], DISPLAY_PERCENTILES)
        norm = ImageNormalize(
            vmin=vmin, vmax=vmax, stretch=AsinhStretch(ASINH_SOFTENING), clip=True
        )

        self.fig = plt.figure(figsize=(16, 9))
        self.fig.canvas.manager.set_window_title(f"Mosaic blink: {title}")

        self.ax = self.fig.add_axes([0.04, 0.11, 0.80, 0.75])
        self.image = self.ax.imshow(
            self.references[self.mosaic_key],
            cmap="gray",
            norm=norm,
            origin="lower",
            interpolation="nearest",
        )
        self.ax.set_xlabel("X Pixel (north up, east left)")
        self.ax.set_ylabel("Y Pixel")

        # start zoomed to the area with data (the grid also covers exposures
        # without a result, which are not shown)
        covered = np.isfinite(frames["BEFORE"]) | np.isfinite(frames["AFTER"])
        if covered.any():
            rows = np.flatnonzero(covered.any(axis=1))
            columns = np.flatnonzero(covered.any(axis=0))
            margin = ZOOM_MARGIN
            self.ax.set_xlim(columns[0] - margin, columns[-1] + margin)
            self.ax.set_ylim(rows[0] - margin, rows[-1] + margin)

        ax = self.fig.add_axes([0.86, 0.70, 0.12, 0.12])
        ax.set_title("Mosaic with", fontsize=9)
        self.wcs_buttons = RadioButtons(
            ax,
            [WCS_LABELS["BEFORE"], WCS_LABELS["AFTER"]],
            active=1,
            radio_props=dict(edgecolor="white", facecolor="deepskyblue"),
        )
        self.wcs_buttons.on_clicked(self._on_wcs_button)

        # grid at the axis ticks (follows the zoom), over the image
        self.grid = grid
        self.ax.set_axisbelow(False)
        self._show_grid()
        ax = self.fig.add_axes([0.86, 0.62, 0.12, 0.05])
        self.grid_button = CheckButtons(
            ax,
            ["grid (g)"],
            [grid],
            frame_props=dict(edgecolor="white"),
            check_props=dict(facecolor="deepskyblue"),
        )
        self.grid_button.on_clicked(lambda _label: self._toggle_grid())

        self.status_text = self.fig.text(0.04, 0.01, "", fontsize=9, va="bottom")

        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("close_event", self._on_close)

        self.timer = self.fig.canvas.new_timer(interval=int(blink_interval))
        self.timer.add_callback(self._on_blink)

        self._update()
        self.timer.start()

    # -- drawing ------------------------------------------------------------

    def _update(self):
        """Show the current frame and update the titles."""

        if self.showing_reference:
            self.image.set_data(self.references[self.mosaic_key])
            frame = "REFERENCE"
        else:
            self.image.set_data(self.frames[self.mosaic_key])
            frame = f"MOSAIC, {WCS_LABELS[self.mosaic_key]}"

        state = "" if self.blinking else "  (paused, space resumes)"
        self.ax.set_title(f"Blink: {frame}{state}")

        header = self.frames["header"]
        self.fig.suptitle(
            f"{self.title}: {header.get('NUSED', '?')} exposures, "
            f"{header.get('NMISSING', '?')} without a result (not shown)\n"
            f"NCC with the reference: original WCS {self.ncc['BEFORE']:.4f}, "
            f"aligned WCS {self.ncc['AFTER']:.4f}"
        )

        self.status_text.set_text(
            f"Keys: 'w' original / aligned WCS, space pauses the blinking, 'b' "
            f"flips it, '[' ']' slower / faster ({self.timer.interval} ms per "
            f"frame), 'g' grid. Zoom and pan with the toolbar."
            + (
                ""
                if self.frames["flux_matched"]
                else "\nNo flux match in the mosaic file: the reference is only "
                "scaled to the level of the mosaic."
            )
        )

        self.fig.canvas.draw_idle()

    # -- callbacks ------------------------------------------------------------

    def _set_mosaic(self, key):
        """Show the mosaic with the original ("BEFORE") or aligned ("AFTER") WCS."""
        if key != self.mosaic_key:
            self.mosaic_key = key
            self._update()

    def _on_wcs_button(self, label):
        """A WCS button was clicked."""
        self._set_mosaic("BEFORE" if label == WCS_LABELS["BEFORE"] else "AFTER")

    def _on_blink(self):
        """Timer callback: switch to the other frame."""
        if self.blinking:
            self.showing_reference = not self.showing_reference
            self._update()

    def _on_key(self, event):
        """Keyboard controls."""

        if event.key == "g":
            # through the check box, so it shows the state (it calls _toggle_grid)
            self.grid_button.set_active(0)
        elif event.key == "w":
            # through the buttons, so they show the choice
            self.wcs_buttons.set_active(0 if self.mosaic_key == "AFTER" else 1)
        elif event.key == " ":
            self.blinking = not self.blinking
            self._update()
        elif event.key == "b":
            self.blinking = False
            self.showing_reference = not self.showing_reference
            self._update()
        elif event.key in ("[", "]"):
            interval = (
                self.timer.interval / 2 if event.key == "]" else self.timer.interval * 2
            )
            self.timer.interval = int(np.clip(interval, *BLINK_INTERVAL_LIMITS))
            self._update()

    def _show_grid(self):
        """Show the grid if self.grid (with line properties, grid() always turns it on)."""
        if self.grid:
            self.ax.grid(True, **GRID_STYLE)
        else:
            self.ax.grid(False)

    def _toggle_grid(self):
        """Show / hide the grid."""
        self.grid = not self.grid
        self._show_grid()
        self.fig.canvas.draw_idle()

    def _on_close(self, _event):
        """Stop the blinking."""
        self.timer.stop()

    def show(self):
        """Open the window (blocks until it is closed)."""
        self.plt.show()


# ============================================================================
# Command line
# ============================================================================


def main():
    """
    Command line entry point (musealign-mosaic-blink): blink the mosaic of a
    finished run against the reference.
    """

    import argparse

    parser = argparse.ArgumentParser(
        description="Blink the mosaic of a finished run against the reference, with "
        "the original or the aligned WCS."
    )

    parser.add_argument(
        "path",
        type=str,
        help="The mosaic FITS file (mosaic_<name>.fits), or the output directory of "
        "the run (the hybrid mosaic is preferred).",
    )

    parser.add_argument(
        "--blink_interval",
        type=int,
        default=BLINK_INTERVAL,
        help=f"Time each frame is shown, in milliseconds. Default is {BLINK_INTERVAL}.",
    )

    parser.add_argument(
        "--grid",
        action="store_true",
        help="Start with a grid over the blinking images (key 'g' toggles it). "
        "Default is False.",
    )

    args = parser.parse_args()

    # before the heavy imports, see logger.limit_cores
    from musealign.logger import limit_cores

    limit_cores(1)

    mosaic_file = find_mosaic_file(args.path)
    print(f"Mosaic: {mosaic_file}")

    window = MosaicBlinkWindow(
        read_mosaic(mosaic_file),
        title=mosaic_file.name,
        blink_interval=int(np.clip(args.blink_interval, *BLINK_INTERVAL_LIMITS)),
        grid=args.grid,
    )
    window.show()


if __name__ == "__main__":
    main()
