.. _visual_check:

Checking the results by eye
===========================

Three interactive commands show the results of a finished run by blinking: two
images are shown in turn in the same place, so any offset between them shows as
a jump. They read the output of the run and never change its output tables.

.. list-table::
    :header-rows: 1

    * - Command
      - Shows
    * - :ref:`musealign-review <review>`
      - all exposures of a run, one after the other, each blinking against the
        reference
    * - :ref:`musealign-manual <manual>`
      - one exposure blinking against the reference
    * - :ref:`musealign-mosaic-blink <mosaic_blink>`
      - the mosaic of the whole observation blinking against the reference,
        with the original or the aligned WCS

They open a matplotlib window, so they need a display (on a cluster: X
forwarding, or copy the output directory to your own machine). The paths stored
in the run (``run_manifest.json``) are those of the machine the pipeline ran on;
on another machine give them with ``--input_dir`` and ``--ref_file_path``.

.. _review:

Reviewing a whole run
---------------------

.. code-block:: bash

    musealign-review OUTPUT_DIR CONFIG.json

``OUTPUT_DIR`` is the output directory of the run, ``CONFIG.json`` its
:ref:`configuration file <conf>`. Options:

* ``--input_dir``, ``--ref_file_path`` - the exposures and the reference, if not
  where the run had them.
* ``--table`` - the output table to start from (default: the first of
  ``Hybrid``, ``FFT``, ``OpticalFlow``, ``PointSources``, ``NoAlignment`` that
  exists in ``OUTPUT_DIR``).
* ``--start N`` - start at exposure ``N`` (in the order of the configuration
  file).
* ``--grid`` - start with the grid shown.
* ``--ref_filter``, ``--ref_unit``, ``--rotate_grid`` - as in the pipeline run.

Every exposure is prepared exactly as in the pipeline (reprojected to the frame
of the first exposure of its pointing, edges cropped, the reference reprojected
to that frame) and blinks against the reference, shifted by its result in the
output table. Exposures without a result start from the median of their
pointing. The line at the bottom gives the position in the run and the quality
and method of the result in the table.

.. figure:: pictures/visual_check_review.gif
    :width: 80%
    :alt: musealign-review window, blinking

    ``musealign-review`` on NGC1365 (exposure 1 of 56) with the grid on: the
    exposure, shifted by its result in the ``Hybrid`` table, blinks against the
    reference. Below the image: the sliders and value fields, the buttons, and
    the position in the run with the quality of the result.

The left / right arrow keys (or the buttons) go to the previous / next exposure.
The exposures of a pointing are prepared together the first time one of them is
shown (a second or two); flipping within a pointing is then immediate.
Exposures that have no data on the frame of their pointing (e.g. sky frames far
from the galaxy) are skipped, with a note at the bottom of the window.

The offsets of the shown exposure can be changed and saved as in the
:ref:`manual alignment <manual>`.

.. _manual:

Manual alignment of one exposure
--------------------------------

.. code-block:: bash

    musealign-manual EXPOSURE.fits --output_dir OUTPUT_DIR --config_file CONFIG.json

``EXPOSURE.fits`` is a path, or a file name in the input directory of the run.
The configuration file is needed to prepare the frame exactly as the pipeline
does (without it, the exposure is shown in its own frame). Further options:
``--input_dir``, ``--ref_file_path``, ``--table``, ``--grid`` as above, and
``--guess TX TY ROT`` to start from given values instead of the output table.

The window (the same as in ``musealign-review``) shows the exposure blinking
against the reference, shifted by the current values:

.. figure:: pictures/visual_check_manual.png
    :width: 80%
    :alt: musealign-manual window

    ``musealign-manual`` on dither 2 of NGC3596 pointing 4, started from the
    ``Hybrid`` table, with the grid on.


* The sliders set ``tx``, ``ty`` (pixels) and the rotation ``rot`` (degrees),
  in the internal :ref:`convention <rotation_convention>` of the pipeline. A
  value can also be typed into the field next to its slider (Enter to apply).
  The thin line on a slider marks the starting value.
* The title gives the current values and the normalised cross-correlation
  (NCC) of the two images, over the pixels both cover.
* **Reset** goes back to the starting values.
* **Save** writes, in ``OUTPUT_DIR/manual_alignment``,
  ``Manual_<exposure>_alignment_output_table.fits`` (the one exposure, in the
  format and the :ref:`offset convention <offset_convention>` of the output
  table, with ``ALIGNMENT_QUALITY`` = ``MANUAL`` and no errors; ``FLUX_SCALE``
  and ``BACKGROUND`` are fitted again if the run has them) and its difference
  image. The output tables of the run are not changed; to use the result, copy
  its values into the table.

The display is made for speed: the images are shifted with a simple (bilinear)
interpolation. The saved result and its difference image use the full frames, as
in the pipeline.

.. _mosaic_blink:

Blinking the mosaic of the whole observation
--------------------------------------------

.. code-block:: bash

    musealign-mosaic-blink OUTPUT_DIR

``OUTPUT_DIR`` is the output directory of the run (or give the
``mosaic_*.fits`` file itself, see :ref:`mosaic QA <mosaic_qa>`; with several,
the hybrid one is used). The window shows the reference and the mosaic in turn,
on the same display scale and on the flux scale of the mosaic, and only where
the mosaic has data. Switch between the mosaic with the original and with the
aligned WCS (``w`` or the buttons) to see the improvement; the title gives the
NCC with the reference for both. The view starts zoomed to the area with data;
zoom and pan with the toolbar. Nothing is written.

.. figure:: pictures/visual_check_mosaic.png
    :width: 100%
    :alt: musealign-mosaic-blink window

    ``musealign-mosaic-blink`` on the hybrid mosaic of NGC1365 (54 exposures):
    the start view, with the NCC for both WCSs in the title.

.. figure:: pictures/visual_check_mosaic_blink.gif
    :width: 100%
    :alt: musealign-mosaic-blink, original and aligned WCS

    The same, zoomed in on a spiral arm: first two blinks with the original
    WCS (the mosaic jumps against the reference), then two with the aligned WCS
    (it stays in place).

Keys
----

.. list-table::
    :header-rows: 1

    * - Key
      - Action
    * - space
      - pause / resume the blinking
    * - ``b``
      - show the other image (and pause)
    * - ``[`` / ``]``
      - blink slower / faster (from 0.5 s per image)
    * - ``g``
      - show / hide a grid over the images (also the check box, or ``--grid``
        to start with it); it follows the zoom and makes small shifts easier to
        see
    * - left / right
      - previous / next exposure (``musealign-review``)
    * - ``w``
      - original / aligned WCS (``musealign-mosaic-blink``)

While a value field is being edited, the keys go to the field.
