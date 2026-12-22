.. _api:

API reference
=============

The commands (``musealign-hybrid``, ``musealign-single``, ...) are the main way
to use the software. This page documents the classes and functions for using it
from Python, e.g. to run the pipeline from a script or to work with the output
tables. Internal helpers are left out.

Two conventions run through the API:

* **Internal alignment** ``(tx, ty, rot)``: rotate the input frame about its
  centre by ``rot`` degrees, then shift it by ``(tx, ty)`` pixels; see
  :ref:`rotation convention <rotation_convention>`.
* **Output table**: ``RA_OFFSET``, ``DEC_OFFSET`` and ``ROTANGLE`` in the
  convention of the ESO MUSE pipeline and pymusepipe; see
  :ref:`offset convention <offset_convention>`. The conversion between the two
  is in :ref:`api_table_convention`.

A minimal single method run from Python:

.. code-block:: python

    import json

    from musealign.methods import FFT
    from musealign.pipeline import AlignmentPipeline

    with open("NGC1365.json") as f:
        config = json.load(f)

    pipeline = AlignmentPipeline(
        config_dict=config,
        input_dir="MUSE/",
        reference_file="reference/NGC1365_reference.fits",
        output_dir="NGC1365_FFT",
        aligment_method=FFT,  # the class, not an instance
    )
    pipeline.run()


Pipeline
--------

.. autoclass:: musealign.pipeline.AlignmentPipeline
    :members: run


Alignment methods
-----------------

Every method is a subclass of ``AligmentMethod``. The pipeline creates it as
``Method(QA_path=..., logger=...)`` and calls ``run(input, reference, ...)``,
which returns ``((tx, ty), rotation, (tx_err, ty_err), rotation_err, success)``
in the internal convention. See :ref:`methods <methods>` for how they work.

.. autoclass:: musealign.methods.AligmentMethod
    :members: run, shift_image, plot_difference_image

.. autoclass:: musealign.methods.FFT
    :members: run
    :show-inheritance:

.. autoclass:: musealign.methods.OpticalFlow
    :members: run
    :show-inheritance:

.. autoclass:: musealign.methods.PointSources
    :members: run
    :show-inheritance:

.. autoclass:: musealign.methods.NoAlignment
    :members: run
    :show-inheritance:


Transformations
---------------

Alignments as 3 x 3 homogeneous matrices, to compose and invert them (as the
pipeline does for the dither alignments and the recovery of failed alignments).

.. autofunction:: musealign.geometry.transformation_matrix

.. autofunction:: musealign.geometry.matrix_to_parameters

.. autofunction:: musealign.geometry.compose_transformations

.. autofunction:: musealign.geometry.inverse_transformation


.. _api_table_convention:

Output table convention
-----------------------

.. autofunction:: musealign.geometry.alignment_to_table_offsets

.. autofunction:: musealign.geometry.table_offsets_to_alignment

.. autofunction:: musealign.geometry.table_offset_errors

.. autofunction:: musealign.geometry.pointing_pixel

.. autofunction:: musealign.IO.has_muse_offset_convention

.. autofunction:: musealign.mosaic.corrected_wcs


Reading and writing
-------------------

.. autofunction:: musealign.IO.read_fits_image

.. autofunction:: musealign.IO.extract_image_wcs

.. autofunction:: musealign.IO.write_final_results

.. autofunction:: musealign.hybrid_pipeline.read_results_table

.. autofunction:: musealign.hybrid_pipeline.merge_results


Reprojection
------------

.. autofunction:: musealign.geometry.reproject_image_to_target_wcs

.. autofunction:: musealign.geometry.reproject_dithers

.. autofunction:: musealign.geometry.remove_nan_edges_dithers


Flux normalisation
------------------

See :ref:`scale_ref <scale_ref>`.

.. autofunction:: musealign.flux.fit_flux_normalisation

.. autofunction:: musealign.flux.reference_conversion_factor

.. autofunction:: musealign.flux.pixel_area_factor

.. autoexception:: musealign.flux.FluxScaleError


Mosaic and checks by eye
------------------------

See :ref:`mosaic QA <mosaic_qa>` and :ref:`checking the results by eye
<visual_check>`.

.. autofunction:: musealign.mosaic.plot_mosaic_difference

.. autofunction:: musealign.manual_alignment.prepare_pointing

.. autofunction:: musealign.manual_alignment.prepare_frames


Logging
-------

.. autofunction:: musealign.logger.get_logger

.. autofunction:: musealign.logger.limit_cores
