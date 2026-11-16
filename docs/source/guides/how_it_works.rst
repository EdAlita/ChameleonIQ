How It Works
============

This page describes what the code does, in the order it does it. Function names
refer to ``src/nema_quant/analysis.py`` unless another file is given.

.. figure:: ../_static/diagrams/pipeline.svg
   :width: 100%
   :align: center
   :alt: Order in which a NU 2-2018 analysis runs

   A ``chameleoniq_quant`` run with ``NU_2_2018``. The highlighted steps produce the
   metrics. Plots run in worker processes, so they do not delay the calculations.

Common Steps
------------

Configuration
~~~~~~~~~~~~~

``load_configuration`` starts from the defaults in ``config/defaults.py`` and overlays
your YAML with ``merge_from_file``. A key you leave out keeps its default, and a key
that does not exist in the defaults raises an error.

Loading the image
~~~~~~~~~~~~~~~~~

``load_nii_image`` (``nema_quant/io.py``) reads the file with SimpleITK and returns a
``float32`` array indexed as **(z, y, x)**. Three options change the image or its
geometry:

- ``--outliner`` replaces every voxel equal to the maximum with the second-highest value.
- ``ROIS.INVERSE_AXES: True`` swaps the Y and X axes.
- ``--spacing`` replaces the voxel size read from the file.

The phantom model
~~~~~~~~~~~~~~~~~

``NemaPhantom`` (``nema_quant/phantom.py``) turns each entry of
``PHANTHOM.ROI_DEFINITIONS_MM`` into a ROI. ``center_yx`` is used as given, **in
voxels**, despite the name of the list. The radius is converted from millimetres using
the X voxel size. The first ROI in the list must be the largest sphere, because it is
the pivot for the background positions.

NU 2-2018 and Dedicated IQ
--------------------------

.. figure:: ../_static/diagrams/measurement.svg
   :width: 100%
   :align: center
   :alt: How sphere and background ROIs are placed

   How the two measurements are placed. The background positions are drawn to scale
   from the default ``BACKGROUND_OFFSET_YX``, with the 37 mm and 10 mm ROIs at each one.

Background
~~~~~~~~~~

``_calculate_background_stats`` works as follows:

1. It takes the centre of the first ROI as the pivot.
2. It adds each ``ROIS.BACKGROUND_OFFSET_YX`` to it, multiplied by
   ``ROIS.ORIENTATION_YX``. The offsets are in voxels.
3. At each position it draws one circular ROI per sphere diameter, all concentric.
4. It repeats this on each background slice and records the mean of every ROI.

With 12 positions and 5 slices, each diameter gets 60 ROI means. From those values:

- :math:`C_{B,j}` is their mean (``np.mean``).
- :math:`SD_{B,j}` is their standard deviation (``np.std``, which divides by
  :math:`K`, not :math:`K-1`).

The slices depend on the protocol:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Protocol
     - Background slices
   * - ``NU_2_2018``
     - ``CENTRAL_SLICE`` and ±10 mm, ±20 mm, converted with the Z voxel size and rounded.
   * - ``DEDICATED_IQ``
     - Consecutive slices around ``CENTRAL_SLICE``: 5 slices if it is even (``c-2`` to
       ``c+2``) and 6 if it is odd (``c-2`` to ``c+3``), because of how Python rounds
       half values. The distance in millimetres depends on the voxel size.

Hot spheres
~~~~~~~~~~~

``_calculate_hot_sphere_counts_offset_zxy`` handles each sphere as follows:

1. It builds a circular mask of the sphere's diameter.
2. It tries every position within ±10 voxels in Y and X and, for ``NU_2_2018``, within
   ±10 slices. That is :math:`21^3 = 9261` positions. ``DEDICATED_IQ`` stays on
   ``CENTRAL_SLICE``, which gives :math:`21^2 = 441`.
3. It skips positions whose mask would leave the image.
4. It keeps the position with the **highest mean**. That mean is :math:`C_{H,j}`.

So ``center_yx`` only needs to be approximately right. But the search has limits you
should know about:

- At 2.0644 mm, ±10 voxels is about ±21 mm, enough for the ROI to move far from a poor
  initial centre without any warning. Check ``rois_location.png``, keeping in mind that
  it shows the configured centres, not the positions the search selected.
- Choosing the maximum tends to raise the mean in noisy images, most noticeably in the
  smallest spheres.

Contrast and variability
~~~~~~~~~~~~~~~~~~~~~~~~

These are calculated in ``calculate_nema_metrics``:

.. math::

    Q_{H,j} = \frac{C_{H,j} / C_{B,j} - 1}{a_H / a_B - 1} \times 100

.. math::

    N_j = \frac{SD_{B,j}}{C_{B,j}} \times 100

:math:`a_H / a_B` is ``ACTIVITY.RATIO``. ``ACTIVITY.HOT`` and ``ACTIVITY.BACKGROUND``
appear in the reports but **do not enter these calculations**, so make sure the ratio
agrees with them.

Propagated uncertainty
~~~~~~~~~~~~~~~~~~~~~~

The ``±`` values come from the ``Estimator`` class (``nema_quant/statistics.py``), which
applies first-order error propagation and assumes :math:`C_H` and :math:`C_B` are
independent.

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - Quantity
     - Variance
     - Where
   * - :math:`C_{H,j}`
     - :math:`s_H^2 / n_H`, with :math:`s_H` and :math:`n_H` from the voxels of the chosen ROI
     - ``from_mean_std``
   * - :math:`C_{B,j}`
     - :math:`SD_B^2 / n_B`, with :math:`n_B` the number of ROI means
     - ``from_mean_std``
   * - :math:`SD_{B,j}`
     - :math:`SD_B^2 / (2 n_B)`
     - ``SD_VARIANCE_MODEL: gaussian``
   * - :math:`R = X / Y`
     - :math:`\frac{\sigma_X^2}{Y^2} + \frac{X^2 \sigma_Y^2}{Y^4}`
     - ``Estimator.ratio``
   * - :math:`Q_{H,j}`
     - :math:`\sigma_R^2 \left(\frac{100}{a_H/a_B - 1}\right)^2`
     - ``scale``

With ``STATISTICS.MODE: poisson``, the variance of a mean becomes
:math:`\text{mean} / n`. With ``SD_VARIANCE_MODEL: poisson``, the variance of
:math:`SD_B` becomes :math:`C_B / (2 n_B)`.

Lung insert (NU 2-2018 only)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

First ``find_phantom_center_robust`` (``nema_quant/utils.py``) finds the phantom:

1. It smooths the volume with a Gaussian of σ = 1 voxel and ignores a 2-voxel border.
2. It thresholds at 41 % of the 99th percentile.
3. It applies a morphological opening and keeps the largest connected object.
4. It takes the mean coordinate of its voxels as the centre. It warns if the object
   touches the border of the image.

Then ``extract_canny_mask`` finds the insert. Despite its name, it does not use a
Canny edge detector. On each slice within ±56 mm of the phantom centre:

1. It smooths with σ = 3 voxels, thresholds at 40 % of the slice maximum and fills holes.
2. It crops a ±30 mm box around the centre and erodes the phantom mask.
3. It keeps the coldest 15 % of the voxels left inside.
4. It scores each region of 50 to 2000 voxels as
   :math:`\text{circularity} / (1 + 0.1\,d)`, where :math:`d` is the distance from the
   centre of the box, and requires a circularity above 0.3.

It then discards detections more than 10 voxels from the median and uses the average
position on **all** slices. If nothing reliable is found, it logs a warning and places
the insert 15 mm from the centre along Y.

Finally, ``_calculate_lung_insert_counts`` measures a 30 mm diameter circle on each slice:

.. math::

    \Delta C_{lung,i} = \frac{C_{lung,i}}{C_{B,37}} \times 100

The terminal shows the average of these values as ``Average of Accuracy Corrections``.
This needs a 37 mm sphere and uses ``ROIS.SPACING``, not the voxel size of the image.

Weighted CBR (iterations)
~~~~~~~~~~~~~~~~~~~~~~~~~

``chameleoniq_quant_iter`` also computes a summary per iteration in
``calculate_weighted_cbr_from``:

.. math::

    CBR_j = \frac{Q_{H,j}}{N_j}, \qquad
    FOM_j = \frac{Q_{H,j}^2}{N_j}, \qquad
    w_j = \frac{1/d_j^2}{\sum_k 1/d_k^2}

The weighted values are :math:`\sum_j w_j\,CBR_j` and :math:`\sum_j w_j\,FOM_j`. Weights
of :math:`1/d^2` favour the small spheres.

NU 4-2008
---------

``calculate_nema_metrics_nu4_2008`` handles the small-animal phantom, which has rods
and no background ROIs.

.. figure:: ../_static/diagrams/nu4_geometry.svg
   :width: 100%
   :align: center
   :alt: Where the NU 4-2008 regions sit relative to the phantom centre

   The regions relative to the centre found by ``find_phantom_center_robust``, with
   ``ORIENTATION_Z`` and ``ORIENTATION_YX`` equal to 1. Changing their sign mirrors the
   offsets. The air and water distances are drawn to scale; the rods are not.

.. figure:: ../_static/examples/editor_nu4.jpg
   :width: 100%
   :align: center
   :alt: The NU 4-2008 editor showing the regions on real axial and sagittal views

   The same regions on a real acquisition, in the NU 4-2008 editor.

Uniformity
~~~~~~~~~~

The uniform cylinder has a radius of ``UNIFORM_RADIUS_MM`` and a height of
``UNIFORM_HEIGHT_MM``, with defaults of 11.25 and 10 mm. It reports the mean, maximum,
minimum and :math:`\%STD = 100 \cdot \sigma / \text{mean}`.

Recovery coefficients
~~~~~~~~~~~~~~~~~~~~~

``_calculate_crc_std`` handles each rod as follows:

1. It draws a circle with **twice the rod diameter** around ``center_yx``.
2. It takes the axial profile of every voxel inside, using slices ``CENTRAL_SLICE`` ± 10.
3. It keeps the profile with the highest mean.

.. math::

    RC = \frac{\overline{\text{profile}}}{\overline{\text{uniform}}} \times 100

.. math::

    \%STD_{RC} = 100\sqrt{\left(\frac{\sigma_{\text{profile}}}{\overline{\text{profile}}}\right)^2
    + \left(\frac{\sigma_{\text{uniform}}}{\overline{\text{uniform}}}\right)^2}

The ±10 slices are fixed in the code. They equal the standard's 10 mm length only with
0.5 mm voxels. RC is reported as a percentage, so 92.10 means 0.9210.

Spill-over
~~~~~~~~~~

``_calculate_spillover_ratio`` measures the air and water cylinders, with default
radius 2 mm and height 7.5 mm:

.. math::

    SOR = \frac{\overline{\text{region}}}{\overline{\text{uniform}}} \times 100

It reports :math:`\%STD` the same way as RC. This calculation also uses a percentage scale.

How the Protocols Differ
------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 24 24 24

   * -
     - ``NU_2_2018``
     - ``DEDICATED_IQ``
     - ``NU_4_2008``
   * - Metrics
     - Q, N, lung
     - Q, N
     - RC, SOR, uniformity
   * - ROIs in the YAML
     - 6 spheres, 37 to 10 mm
     - 6 spheres, 20 to 4.5 mm
     - 5 rods, 1 to 5 mm
   * - Z search
     - ±10 slices
     - None
     - Fixed profile, ±10 slices
   * - XY search
     - ±10 voxels
     - ±10 voxels
     - Inside twice the rod diameter
   * - Background
     - 12 positions × 5 slices
     - As many positions as the YAML lists, × 5 or 6 slices
     - Uniform cylinder
   * - Key YAML input
     - ``ACTIVITY.RATIO``
     - ``ACTIVITY.RATIO``
     - ``ROIS.*_MM`` cylinders

Advanced Metrics
----------------

``--advanced-metrics`` with ``--gt-image`` thresholds both images at 41 % of their own
maximum and compares the masks with ``nema_quant/metrics.py``. It writes Dice, Jaccard, the
Hausdorff distance (``HD``, in mm), ``ASSD`` and other metrics to ``csv/advanced_metrics.csv``.
