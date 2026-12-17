Troubleshooting
===============

Common Problems
---------------

The contrast looks too high or too low
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Check ``ACTIVITY.RATIO`` first. Contrast depends directly on it, and it is not calculated from
``ACTIVITY.HOT`` and ``ACTIVITY.BACKGROUND``. The text report prints the ratio it used.

ROIs are in the wrong place
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Open ``png/rois_location.png``, then check these in order:

1. ``ROIS.CENTRAL_SLICE``: is it the slice with the sphere centres?
2. ``center_yx``: is it ``[y, x]`` in voxels, not millimetres?
3. ``ROIS.ORIENTATION_YX``: do the background ROIs fall outside the phantom? Try changing a
   sign, or use **Rotate Background ROIs** in the editor.
4. ``ROIS.SPACING``: does it match your voxel size?

Use ``--log_level DEBUG`` to see the offset selected for each sphere, for example
``best offset (dz, dy, dx)``. Large offsets mean that the starting position was poor.

The detector swaps or misses spheres
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

It assigns spheres by size on one slice, so it is sensitive to the slice and to noise. Move to
the slice where the spheres look largest and press **Re-detect**. Try another ``--threshold``,
or drag the ROIs by hand.

The lung value looks wrong
~~~~~~~~~~~~~~~~~~~~~~~~~~

- Look for ``No reliable lung insert detection`` in the log. It means the fallback position was used.
- Check that ``ROIS.SPACING`` is in the YAML if your voxels are not 2.0644 mm.
- The YAML needs a sphere with ``diameter_mm: 37``, since the value is relative to its background.

``Activity ratio (a_H / a_B) must be greater than 1``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``ACTIVITY.RATIO`` above 1. It is required by ``NU_2_2018`` and ``DEDICATED_IQ``.

A YAML key raises an error
~~~~~~~~~~~~~~~~~~~~~~~~~~

Keys must already exist in the defaults, with the same spelling, such as ``PHANTHOM``. Compare
yours with ``chameleoniq_quant --show-config``.

``chameleoniq_quant_iter`` finds no files
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

It reads only supported images (see :doc:`input_formats`) whose names match
``FILE.USER_PATTERN``. RAW files need ``--raw-shape``. Check the pattern against your file
or folder names. Remember that iterations 1 and 2 never appear in the reports.

The PDF has no logo in the header
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The logo path ``data/logo.png`` is relative to the folder you run the command from. If it does not
exist there, the report simply omits it.

More Help
---------

- :doc:`configuration`
- :doc:`cli_reference`
- https://github.com/EdAlita/ChameleonIQ/issues
