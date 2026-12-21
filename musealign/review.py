"""
Review a whole run by eye: flip through all exposures in the blink window of
the manual alignment tool (``manual_alignment.py``).

Every exposure is prepared exactly as in the pipeline (and in
``musealign-manual``) and shown blinking against the reference, starting from
its result in the output table of the run (exposures without a result start
from the median of their pointing). The sliders, Reset and Save work as in
``musealign-manual``: Save writes a one-exposure table and a difference image
to ``<output_dir>/manual_alignment``; the output tables of the run are never
changed.

The exposures of a pointing are prepared together, the first time one of them
is shown, and kept, so flipping within a pointing is immediate.

Example::

    musealign-review NGC1365_HYBRID NGC1365.json
"""

import json
import os
import pathlib

from musealign.manual_alignment import (
    ManualAlignmentWindow,
    MANUAL_DIR,
    METHOD_COLUMN,
    RESULT_TABLE_NAMES,
    find_results_table,
    find_run_manifest,
    find_table_row,
    initial_guess,
    prepare_pointing,
    read_reference,
    save_alignment,
)

# quality column of the output table (see IO.QUALITY_COLUMNS)
QUALITY_COLUMN = "ALIGNMENT_QUALITY"


def list_exposures(config):
    """
    All exposures of a configuration, in its order.

    Parameters
    ----------
    config : dict
        The configuration file of the run (pointing -> [[iexpo, date_obs,
        file name], ...], and "headers").

    Returns
    -------
    list of dict
        "pointing", "index" (in the pointing), "date_obs" and "file".
    """

    return [
        dict(pointing=pointing, index=index, date_obs=entry[1], file=entry[2])
        for pointing, entries in config.items()
        if pointing != "headers"
        for index, entry in enumerate(entries)
    ]


class RunReviewWindow(ManualAlignmentWindow):
    """
    The window of the manual alignment tool with "Previous" / "Next" buttons
    (and the left / right arrow keys) to flip through the exposures of a run.
    """

    def __init__(self, load_fn, n_exposures, start=0, logger=None, grid=False):
        """
        Set up the window and show the exposure `start`.

        Parameters
        ----------
        load_fn : callable
            load_fn(k) -> dict with the arguments of ``load_exposure``
            ("reference", "exposure", "guess", "guess_source", "obs_name",
            "save_fn", "info") for exposure k.

        n_exposures : int
            Number of exposures.

        start : int, optional
            Index of the first exposure shown. Default 0.

        grid : bool, optional
            Start with the grid shown. Default False.
        """

        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        # the arrow keys are "back" / "forward" of the toolbar by default
        for key in ("keymap.back", "keymap.forward"):
            plt.rcParams[key] = [
                k for k in plt.rcParams[key] if k not in ("left", "right")
            ]

        self.load_fn = load_fn
        self.n_exposures = n_exposures
        self.logger = logger

        # the first exposure that can be shown, from `start` on
        k, arguments, skipped = self._load_next(start, 1)
        if arguments is None:
            raise ValueError("None of the exposures can be shown, see the log.")
        self.current = k

        super().__init__(**arguments, logger=logger, warn_unsaved=False, grid=grid)
        self.message = skipped

        for k, (label, step) in enumerate((("< Previous", -1), ("Next >", 1))):
            ax = self.fig.add_axes([0.74 + 0.08 * k, 0.24, 0.075, 0.045])
            button = Button(ax, label, color="0.2", hovercolor="0.35")
            button.on_clicked(lambda _event, step=step: self.go(step))
            self.buttons[label] = button

        self._update()

    def _load_next(self, k, step):
        """
        Load exposure k, or the next one in the direction `step` that can be
        shown. Returns (index, arguments, message about skipped exposures);
        arguments is None if none can be shown.
        """

        skipped = []
        for _ in range(self.n_exposures):
            try:
                return k, self.load_fn(k), self._skipped_message(skipped)
            except Exception as error:
                if self.logger:
                    self.logger.warning(f"Skipping exposure {k + 1}: {error}")
                skipped.append(k + 1)
            k = (k + step) % self.n_exposures

        return k, None, self._skipped_message(skipped)

    @staticmethod
    def _skipped_message(skipped):
        """Message about the exposures that could not be shown."""
        if not skipped:
            return ""
        return (
            f"Skipped exposure(s) {', '.join(str(k) for k in skipped)}: cannot be "
            f"shown, see the log."
        )

    def go(self, step):
        """Show the exposure `step` places further (wraps around; exposures that cannot be shown are skipped)."""

        k = (self.current + step) % self.n_exposures

        self._show_message(f"Loading exposure {k + 1} of {self.n_exposures} ...")

        k, arguments, skipped = self._load_next(k, step)

        if arguments is None:
            self.message = skipped
            self._update()
            return

        self.current = k
        self.load_exposure(**arguments)
        if skipped:
            self.message = skipped
            self._update()

    def _on_key(self, event):
        """Left / right arrows flip through the exposures; the rest as the manual tool."""
        if self._typing():
            return
        if event.key == "left":
            self.go(-1)
        elif event.key == "right":
            self.go(1)
        else:
            super()._on_key(event)


# ============================================================================
# Command line
# ============================================================================


def main():
    """
    Command line entry point (musealign-review): flip through all exposures of
    a run in the blink window of the manual alignment tool.
    """

    import argparse

    parser = argparse.ArgumentParser(
        description="Review a run by eye: flip through all exposures, each blinking "
        "against the reference, starting from its result in the output table."
    )

    parser.add_argument(
        "output_dir",
        type=str,
        help="Output directory of the pipeline run (hybrid or single method).",
    )

    parser.add_argument(
        "config_file",
        type=str,
        help="Configuration file of the run (lists the exposures).",
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        default=None,
        help="Directory of the exposures. Default: the input directory of the run "
        "(run manifest).",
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
        help="Method name of the output table to start from "
        f"(<table>_alignment_output_table.fits). Default: the first of "
        f"{', '.join(RESULT_TABLE_NAMES)} that exists.",
    )

    parser.add_argument(
        "--start",
        type=int,
        default=1,
        help="Number of the exposure to start with (1 = the first of the "
        "configuration file). Default is 1.",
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
        "--rotate_grid of the pipeline. Default is False.",
    )

    args = parser.parse_args()

    # before the heavy imports, see logger.limit_cores
    from musealign.logger import limit_cores

    limit_cores(1)

    from musealign.logger import get_logger, log_run_environment
    from musealign.IO import FLUX_COLUMNS, has_muse_offset_convention

    manual_dir = pathlib.Path(args.output_dir) / MANUAL_DIR
    manual_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger(manual_dir)
    log_run_environment(logger)

    manifest = find_run_manifest(args.output_dir)

    with open(args.config_file, "r") as f:
        config = json.load(f)

    input_dir = args.input_dir or manifest.get("input_dir", ".")
    reference_file = args.ref_file_path or manifest.get("reference_file")

    if reference_file is None or not os.path.exists(reference_file):
        raise FileNotFoundError(
            f"The reference {reference_file} does not exist (the paths of the run "
            f"manifest are those of the machine the pipeline ran on). Give it with "
            f"--ref_file_path."
        )

    exposures = list_exposures(config)
    if not exposures:
        raise ValueError(f"No exposures in {args.config_file}.")

    table_name, table = find_results_table(
        args.output_dir, table_name=args.table, logger=logger
    )

    if not has_muse_offset_convention(table):
        logger.warning(
            f"The {table_name} output table has no OFFCONV = 'MUSE' keyword: it was "
            f"written before the change to the ESO MUSE pipeline convention, its "
            f"offsets are read in the old convention."
        )

    # refit the flux normalisation when saving if the run has it
    ref_filter = (
        args.ref_filter
        if all(column in table.colnames for column in FLUX_COLUMNS)
        else None
    )

    logger.info(
        f"Reviewing {len(exposures)} exposures of {args.config_file} with the "
        f"{table_name} output table of {args.output_dir}, reference {reference_file}"
    )

    # the reference is read once, the pointings are prepared when first shown
    reference = read_reference(reference_file, logger=logger)
    prepared_pointings = {}

    header_entries = list(config["headers"].values())

    # rows of the output table, by DATE_OBS
    for exposure in exposures:
        exposure["row"] = find_table_row(table, exposure["date_obs"], logger=logger)

    def table_value(column, row):
        """A value of the output table as text ('-' without a row or column)."""
        if row is None or column not in table.colnames:
            return "-"
        return str(table[column][row]).strip()

    def load(k):
        """Prepare exposure k for the window (see RunReviewWindow)."""

        exposure = exposures[k]
        pointing = exposure["pointing"]
        entries = [e for e in exposures if e["pointing"] == pointing]

        if pointing not in prepared_pointings:
            logger.info(f"Preparing the {len(entries)} exposures of pointing {pointing}")
            prepared_pointings[pointing] = prepare_pointing(
                [os.path.join(input_dir, e["file"]) for e in entries],
                reference_file,
                ref_filter=ref_filter,
                ref_unit=args.ref_unit,
                logger=logger,
                rotate_grid=args.rotate_grid,
                reference=reference,
            )

        prepared = prepared_pointings[pointing][exposure["index"]]
        obs_name = pathlib.Path(exposure["file"]).stem

        if prepared is None:
            raise ValueError(
                f"{obs_name} has no data on the frame of the first exposure of "
                f"pointing {pointing} (e.g. a sky frame), it cannot be shown"
            )

        guess, guess_source = initial_guess(
            table,
            table_name,
            exposure["row"],
            [e["row"] for e in entries if e["row"] is not None],
            prepared["wcs"],
            prepared["centre"],
            prepared["pivot"],
            logger=logger,
        )

        def save(state):
            """Saving for the window, see ``save_alignment``."""
            return save_alignment(
                state, prepared, obs_name, manual_dir, header_entries, logger=logger
            )

        info = (
            f"Exposure {k + 1} of {len(exposures)}: pointing {pointing}, dither "
            f"{exposure['index'] + 1}.   {table_name} table: "
            f"{table_value(QUALITY_COLUMN, exposure['row'])} "
            f"({table_value(METHOD_COLUMN, exposure['row'])}).   "
            f"Left / right arrows or the buttons: previous / next."
        )

        return dict(
            reference=prepared["reference"],
            exposure=prepared["exposure"],
            guess=guess,
            guess_source=guess_source,
            obs_name=obs_name,
            save_fn=save,
            info=info,
        )

    start = min(max(args.start, 1), len(exposures)) - 1

    window = RunReviewWindow(
        load, len(exposures), start=start, logger=logger, grid=args.grid
    )
    window.show()


if __name__ == "__main__":
    main()
