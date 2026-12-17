ROI Detector
============

``chameleoniq_roi_detector`` opens an image, proposes the ROI positions and lets you
correct them on screen. Its result is the YAML file that the analysis commands need.
It does not calculate any metric.

.. code-block:: bash

    chameleoniq_roi_detector image.nii                                     # NU 2-2018
    chameleoniq_roi_detector image.nii --standard DEDICATED_IQ --spacing 0.5
    chameleoniq_roi_detector image.nii --standard NU_4_2008

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 28 22 50

   * - Option
     - Default
     - Meaning
   * - ``input_image``
     - Required
     - Image in any supported format, or a DICOM series folder. See :doc:`input_formats`.
       Other files SimpleITK can read (for example ``.mhd``) also still open. ``--frame`` picks
       the frame of a 4D image, and RAW files take ``--raw-shape``, ``--raw-dtype`` and
       ``--raw-spacing X Y Z``.
   * - ``--standard``
     - ``NU_2_2018``
     - Also ``NU_4_2008`` or ``DEDICATED_IQ``. Selects the editor.
   * - ``--slice``
     - See below
     - Initial axial slice. ``NU_2_2018`` and ``DEDICATED_IQ`` start on the phantom centre.
       ``NU_4_2008`` starts on ``ROIS.CENTRAL_SLICE`` from the defaults.
   * - ``--threshold``
     - 0.41
     - Detection threshold as a **fraction of the slice maximum**, even though the help text
       calls it a percentile. ``NU_4_2008`` ignores it and always uses 0.25.
   * - ``--spacing``
     - See below
     - Voxel size in mm for drawing the ROIs. ``NU_4_2008`` reads it from the image. The other
       two use **2.0644** unless you set it, so set it if your voxels are different.
   * - ``--rotate-angle``
     - 0
     - ``NU_2_2018``: rotates the background positions around the 37 mm sphere, in degrees.
   * - ``--inverse-orientation``
     - Off
     - Swaps Y and X when loading the image.
   * - ``--center-method``, ``--center-threshold``
     - None
     - ``NU_4_2008``: values recorded in the YAML.

How the detection works
-----------------------

``_auto_detect_centers`` works on the current slice only:

1. It keeps voxels above ``threshold × slice maximum``.
2. It labels the connected regions and computes the centre of mass of each one.
3. It sorts them by size and assigns the centres to the ROIs.

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Editor
     - Threshold
     - Assignment
   * - ``NU_2_2018``
     - ``--threshold``
     - Six largest, in order 37 to 10 mm. Missing ones are placed at ``[100, 100]``.
   * - ``DEDICATED_IQ``
     - ``--threshold``
     - Six largest, in order 20 to 4.5 mm. With fewer than six, **all** centres use built-in
       default positions.
   * - ``NU_4_2008``
     - 0.25
     - Smallest first, in order 1 to 5 mm. Missing ones are placed at ``[100, 100]``.

Since size alone decides the assignment, a noisy image or a slice away from the centre
can swap two spheres. Always check the labels.

The NU 2-2018 Editor
--------------------

.. figure:: ../_static/gui_yaml_file.png
   :width: 100%
   :align: center
   :alt: The NU 2-2018 editor with numbered controls

   The editor on a real acquisition. Darker means more activity. The numbers are
   explained in the table below.

.. list-table::
   :header-rows: 1
   :widths: 6 28 66

   * - #
     - Control
     - What it does
   * - 1
     - Image
     - Shows the current slice with the sphere ROIs (solid) and background ROIs (dashed).
       Drag a sphere ROI to move it. Moving the 37 mm ROI moves all the background ROIs with
       it. The status bar shows the position and value under the cursor.
   * - 2
     - Histogram
     - Changes the display contrast only. It does not affect the analysis.
   * - 3
     - **Re-detect**
     - Repeats the detection on the current slice and **replaces** the centres, including any
       you moved by hand.
   * - 4
     - **Generate & Save YAML**
     - Opens a save dialog and writes the file, ``nema_config.yaml`` by default.
   * - 5
     - **ACTIVITY**
     - ``HOT``, ``BACKGROUND``, ``RATIO``, ``UNITS`` and ``TOTAL``. Changing the units converts
       the ``HOT`` and ``BACKGROUND`` values. ``RATIO`` is entered by hand, with two decimals.
   * - 6
     - **Slice**
     - Selects the slice. The slice showing here when you save becomes ``CENTRAL_SLICE``.
   * - 7
     - **Orientation**
     - Multiplies the background offsets by ±1 on each axis. **Rotate Background ROIs** swaps
       the two offset axes.
   * - 8
     - **ROI Centers**
     - The centre of each sphere in voxels. Stays in step with dragging.
   * - 9
     - **ACQUISITION**
     - Tick the box to edit the emission time. Only used in reports.
   * - 10
     - **Phantom Center**
     - Tick the box to edit the method and threshold. Changing them repeats the detection and
       replaces the centres. This editor does not write them to the YAML.

The Dedicated IQ Editor
-----------------------

.. figure:: ../_static/examples/editor_ded.jpg
   :width: 100%
   :align: center
   :alt: The dedicated IQ editor on a real acquisition

   Six spheres from 20 to 4.5 mm. The window title still says NU 2-2018; the sphere list
   shows which editor you are in.

The differences from the NU 2-2018 editor are:

- There are six default background positions, and you can drag each one on its own.
- **Reset Background ROIs** restores the default positions.
- It adds the units of the total activity.
- The offsets are rescaled from 0.5 mm voxels when written if ``--spacing`` is different.
- It writes ``ROIS.SPACING``.

If a detection looks wrong, move the slider to the slice with the sphere centres and press
**Re-detect**.

The NU 4-2008 Editor
--------------------

.. figure:: ../_static/examples/editor_nu4.jpg
   :width: 100%
   :align: center
   :alt: The NU 4-2008 editor showing rods and cylinders

   Top: axial slice with the rods. Bottom: sagittal slice with the uniform, air and water
   regions. The dashed line shows the current axial slice.

The differences from the NU 2-2018 editor are:

- It has two views. The **X (Sagittal)** slider selects the sagittal slice.
- **Orientation** has three values: Y, X and Z. Use them to line the cylinders up with the
  real chambers in the sagittal view.
- **Cylinder Parameters** sets the sizes and offsets of the regions.
- **RECONSTRUCTION** and the activity fields replace the NU 2-2018 activity group, and appear
  only in reports.
- **Recompute** repeats the detection of the rod centres.

See :doc:`how_it_works` for how these regions are used.
