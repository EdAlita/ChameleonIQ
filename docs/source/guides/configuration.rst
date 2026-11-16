Configuration Guide
===================

A YAML file describes your phantom and acquisition. You can generate it with
:doc:`roi_detector` or write it by hand. Any key you leave out keeps its default.

To see every option with its default value:

.. code-block:: bash

    chameleoniq_quant --show-config                # Print the defaults
    chameleoniq_quant --show-config > config.yaml  # Use them as a starting point

.. warning::

   The names ``PHANTHOM``, ``EMMISION_IMAGE_TIME_MINUTES`` and ``ROI_DEFINITIONS_MM`` are
   spelled and named this way in the code. Write them exactly like this. The
   ``center_yx`` values inside ``ROI_DEFINITIONS_MM`` are in **voxels**, not millimetres.

A Complete NU 2-2018 Example
----------------------------

.. code-block:: yaml

    ACQUISITION:
      EMMISION_IMAGE_TIME_MINUTES: 10    # Reports only

    ACTIVITY:
      HOT: 0.000765697                   # Reports only
      BACKGROUND: 0.0000772253           # Reports only
      UNITS: "mCi/mL"                    # Reports only
      RATIO: 9.915                       # Enters the contrast formula
      ACTIVITY_TOTAL: "29.24 MBq"        # Reports only

    PHANTHOM:
      ROI_DEFINITIONS_MM:
        - center_yx: [211, 171]          # Voxels: [y, x]
          diameter_mm: 37                # Must come first: it is the pivot
          color: "red"
          alpha: 0.18
          name: "hot_sphere_37mm"        # The name must contain "sphere"
        - center_yx: [187, 184]
          diameter_mm: 28
          color: "orange"
          alpha: 0.18
          name: "hot_sphere_28mm"
        # ... 22, 17, 13 and 10 mm in the same way

    ROIS:
      CENTRAL_SLICE: 172                 # Z index of the sphere centres
      SPACING: 2.0644                    # mm, used by lung, NU 4 and plots
      ORIENTATION_YX: [1, 1]             # Multiplies the background offsets
      BACKGROUND_OFFSET_YX:              # Voxels from the first ROI: [dy, dx]
        - [-16, -28]
        - [-33, -19]
        # ... 12 positions in total

    FILE:
      USER_PATTERN: "frame(\\d+)"        # Iteration number in the file name
      CASE: "Test"                       # Label in the iteration report

What Each Key Changes
---------------------

Keys that change the results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 12 58

   * - Key
     - Default
     - Effect
   * - ``ACTIVITY.RATIO``
     - 9.91
     - :math:`a_H/a_B` in the contrast formula. It must be greater than 1, or the analysis
       stops. It is not derived from ``HOT`` and ``BACKGROUND``: you must keep them consistent.
   * - ``PHANTHOM.ROI_DEFINITIONS_MM``
     - 5 example ROIs
     - Position, diameter and name of each ROI. Replace the defaults for your phantom.
   * - ``ROIS.CENTRAL_SLICE``
     - 90
     - Starting slice for the spheres and centre slice for the background. For NU 4-2008,
       the centre of the rod profiles.
   * - ``ROIS.BACKGROUND_OFFSET_YX``
     - 12 positions
     - Background positions relative to the first ROI, in voxels. They are not rescaled for
       your voxel size; only the ROI detector does that when it writes the file.
   * - ``ROIS.ORIENTATION_YX``
     - ``[1, 1]``
     - Multiplies the offsets, so ``-1`` mirrors an axis. In NU 4-2008 it also sets which
       side the air cylinder is on.
   * - ``ROIS.ORIENTATION_Z``
     - 1
     - NU 4-2008: direction of the uniform and air/water offsets along Z.
   * - ``ROIS.SPACING``
     - 2.0644
     - Voxel size in mm for the lung insert, the NU 4-2008 cylinders and the plot scales.
       It is separate from the voxel size used for sphere radii and background slices,
       which comes from the image or ``--spacing``.
   * - ``ROIS.INVERSE_AXES``
     - False
     - Swaps Y and X on load. Only ``chameleoniq_quant`` applies it.
   * - ``ROIS.UNIFORM_RADIUS_MM``, ``UNIFORM_HEIGHT_MM``
     - 11.25, 10
     - NU 4-2008 uniform cylinder.
   * - ``ROIS.AIR_RADIUS_MM``, ``AIR_HEIGHT_MM``, ``WATER_RADIUS_MM``, ``WATER_HEIGHT_MM``
     - 2, 7.5
     - NU 4-2008 air and water cylinders.
   * - ``ROIS.UNIFORM_OFFSET_MM``
     - 5
     - NU 4-2008: distance along Z from the phantom centre to the uniform cylinder.
   * - ``ROIS.AIRWATER_OFFSET_MM``, ``AIRWATER_SEPARATION_MM``
     - 10, 7.5
     - NU 4-2008: distance along Z to the air and water cylinders, and along Y from the axis.
   * - ``STATISTICS.MODE``
     - ``empirical``
     - ``empirical`` or ``poisson``. Changes the uncertainties, not the metrics.
   * - ``STATISTICS.SD_VARIANCE_MODEL``
     - ``gaussian``
     - ``gaussian`` or ``poisson``. Changes the uncertainty of :math:`N`.
   * - ``STATISTICS.EPSILON``
     - 1e-12
     - Below this value a denominator is treated as zero.

.. warning::

   Keep ``ROIS.SPACING`` equal to the voxel size of your image. On a real NU 4-2008 image with
   0.5 mm voxels, using ``SPACING: 1.0`` by mistake gave an air spill-over of 28.38 % instead of
   11.53 %, with no error or warning, because the cylinders ended up half the intended size.

Keys that only appear in reports and file names
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Key
     - Where it appears
   * - ``ACTIVITY.HOT``, ``BACKGROUND``, ``UNITS``, ``ACTIVITY_TOTAL``
     - NU 2-2018 and Dedicated IQ reports
   * - ``ACTIVITY.PHANTOM_ACTIVITY``, ``ACTIVITY_TIME``
     - NU 4-2008 reports
   * - ``RECONSTRUCTION.ALGORITHM``, ``FILTER``, ``ITERATIONS``
     - NU 4-2008 reports
   * - ``ACQUISITION.EMMISION_IMAGE_TIME_MINUTES``
     - Reports
   * - ``FILE.CASE``
     - Iteration report
   * - ``STYLE.*``
     - Colours and appearance of the figures. ``STYLE.COLORS`` is the palette,
       ``PLT_STYLE`` and ``RCPARAMS`` go to Matplotlib, and ``PLOT.DEFAULT`` and
       ``PLOT.ENHANCED`` style the lines in ``chameleoniq_merge``.

Keys for iteration folders
~~~~~~~~~~~~~~~~~~~~~~~~~~

``FILE.USER_PATTERN`` is a regular expression whose first group is the iteration number,
applied to each file name, ignoring case. The default ``frame(\d+)`` reads 9 from
``scan.frame09.subs05.nii``. Files that do not match are skipped. In YAML, write the
backslash twice: ``"frame(\\d+)"``.

Keys with no effect in this version
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The analysis does not read ``ROIS.PHANTOM_CENTER_METHOD``,
``ROIS.PHANTOM_CENTER_THRESHOLD_FRACTION``, ``STATISTICS.ESTIMATE_COVARIANCE`` or
``STATISTICS.FAST_ROI_SHIFT``. The phantom centre always comes from
``find_phantom_center_robust``, with its own defaults.

What the ROI Detector Writes
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - Section
     - ``NU_2_2018``
     - ``DEDICATED_IQ``
     - ``NU_4_2008``
   * - ``ACQUISITION``, ``ACTIVITY.HOT/BACKGROUND/RATIO/UNITS/TOTAL``
     - Yes
     - Yes
     - No
   * - ``RECONSTRUCTION``, ``ACTIVITY.PHANTOM_ACTIVITY/TIME``
     - No
     - No
     - Yes
   * - ``PHANTHOM.ROI_DEFINITIONS_MM``, ``ROIS.CENTRAL_SLICE``, ``ORIENTATION_YX``
     - Yes
     - Yes
     - Yes
   * - ``ROIS.BACKGROUND_OFFSET_YX``
     - Yes
     - Yes
     - No
   * - ``ROIS.SPACING``
     - **No**
     - Yes
     - Yes
   * - ``ROIS`` cylinders, ``ORIENTATION_Z``
     - No
     - No
     - Yes

Using a Configuration from Python
---------------------------------

.. code-block:: python

    from config.defaults import get_cfg_defaults

    cfg = get_cfg_defaults()               # An independent copy of the defaults
    cfg.merge_from_file("config.yaml")     # Your YAML on top
    cfg.ACTIVITY.RATIO = 4.0               # Changes in code on top of that

Ready-made templates are in ``src/config/``: ``nema_phantom_config.yaml`` for NU 2-2018
and ``nema_phantom_config_nu4_2008.yaml`` for NU 4-2008. Replace their positions with
those of your phantom.
