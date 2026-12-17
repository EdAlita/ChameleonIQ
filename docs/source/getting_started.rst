Getting Started
===============

This page takes you from a reconstructed PET image to a NEMA report. Every
command and output below was run on real acquisitions with ChameleonIQ 3.0.2.

.. figure:: _static/diagrams/workflow.svg
   :width: 100%
   :align: center
   :alt: Workflow from a PET image to a comparison across experiments

   The whole workflow. The YAML configuration links the steps: you create it once
   per phantom setup, then reuse it for every image of that setup.

What You Need
-------------

- Python 3.11 or newer.
- A reconstructed PET image: NIfTI (``.nii``, ``.nii.gz``), DICOM (file or series folder),
  Analyze (``.hdr``/``.img``), ECAT7 (``.v``) or RAW. See :doc:`guides/input_formats`.
- The hot-to-background activity ratio of your phantom. It enters the contrast
  formula directly, so a wrong ratio gives a wrong contrast.
- The standard you are applying: ``NU_2_2018``, ``NU_4_2008`` or ``DEDICATED_IQ``.

Install
-------

.. code-block:: bash

    python -m venv chameleon_env
    source chameleon_env/bin/activate    # Windows: chameleon_env\Scripts\activate
    pip install ChameleonIQ
    chameleoniq_quant --version

The last command should print the installed version. See :doc:`installation` for
other options.

Your First Analysis
-------------------

The example uses the NU 2-2018 body phantom. For the other two phantoms the steps
are the same; :doc:`guides/roi_detector` shows what changes.

Step 1: Open the ROI detector
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The window opens on the slice at the centre of the phantom. You can correct it there,
or choose another one with ``--slice``:

.. code-block:: bash

    chameleoniq_roi_detector image.nii

The detector thresholds that slice at 41 % of its maximum, keeps the six largest
objects and assigns them to the spheres from 37 mm down to 10 mm.

Step 2: Check the ROIs and save the configuration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: _static/gui_yaml_file.png
   :width: 100%
   :align: center
   :alt: The NU 2-2018 editor with numbered controls

   The NU 2-2018 editor. :doc:`guides/roi_detector` explains each numbered control.

1. Move the **Z** slider until the spheres look largest and sharpest.
2. Press **Re-detect** to repeat the detection on that slice.
3. Check that each label sits on the right sphere. Drag any ROI that does not, or
   type its centre in **ROI Centers**.
4. Check that the dashed background ROIs stay inside the phantom, away from the
   spheres and the lung insert. If they fall outside, try **Rotate Background ROIs**
   or the **Orientation** values.
5. Enter your **RATIO**, **HOT** and **BACKGROUND** values. The window starts with
   example values, not yours. **RATIO** is not calculated from the other two.
6. Press **Generate & Save YAML** and save the file, for example as ``config.yaml``.

.. important::

   The NU 2-2018 editor does not write ``ROIS.SPACING``. If your voxels are not
   2.0644 mm, add it to the YAML by hand. It sets the size of the lung ROI and the
   plot scales. See :doc:`guides/configuration`.

Step 3: Run the analysis
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

    chameleoniq_quant image.nii --config config.yaml

Without ``--output``, the results go to ``./image_results/image_results.txt``. To choose
the place yourself, add ``--output results/analysis.txt``. The other files are written
next to it, using the same base name. If you always use the same config, set
``CHAMELEONIQ_CONFIG=config.yaml`` once and leave ``--config`` out. ``--standard`` defaults to ``NU_2_2018``. The terminal shows
the results as they are calculated:

.. code-block:: text

     mm  |    PC [%]     |    BV [%]
    ---- | ------------- | ------------
    37.0 | 77.78 ±  1.54 |  6.55 ± 0.60
    28.0 | 72.10 ±  2.11 |  6.79 ± 0.62
    22.0 | 72.42 ±  2.85 |  7.47 ± 0.69
    17.0 | 71.87 ±  3.62 |  8.29 ± 0.76
    13.0 | 55.21 ±  5.08 |  9.35 ± 0.86
    10.0 | 38.36 ±  3.84 | 10.21 ± 0.94
    Average of Accuracy Corrections: 31.274 %
    Elapsed:             5.35 s

Step 4: Review the results
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

    results/
    ├── analysis.txt                      # Configuration, results table, formulas
    ├── analysis.pdf                      # The same, with figures
    ├── csv/
    │   ├── analysis_results.csv          # One row per sphere, with uncertainties
    │   └── lung_results.csv              # One lung value per axial slice
    └── png/
        ├── analysis_plot.png             # Contrast and variability vs. diameter
        ├── boxplot_with_mean_std.png     # Lung values across slices
        ├── rois_location.png             # Axial view: check the ROI placement here
        ├── rois_location_coronal.png     # Coronal view of the ROIs
        ├── transverse_sphere.png         # Axial view of the spheres
        ├── coronal_sphere.png            # Coronal view of the spheres
        └── torso.png                     # Central slice of the phantom

    logs/<timestamp>.log                  # In the folder where you ran the command

Always look at ``rois_location.png`` first. The numbers can only be right if the
ROIs sit in the right place.

.. figure:: _static/examples/nu2_rois.jpg
   :width: 80%
   :align: center
   :alt: Axial slice with sphere and background ROIs drawn on top

   ``rois_location.png`` from a real acquisition. Crosses mark the expected sphere
   centres and dashed circles the 12 background positions.

.. figure:: _static/examples/nu2_plot.jpg
   :width: 100%
   :align: center
   :alt: Percent contrast and background variability against sphere diameter

   ``analysis_plot.png`` from the same run. Error bars are the propagated
   uncertainties.

See :doc:`guides/outputs` for every file and column.

Alternative: the Graphical Launcher
-----------------------------------

If you prefer not to type paths, run ``chameleoniq_gui`` from a terminal and fill in
the form. Check the **--standard** field: it starts on ``NU_4_2008``, unlike the
command line. See :doc:`guides/gui`.

Python API
----------

The same analysis from Python. This code was run on the acquisition above and
returned the same values.

.. code-block:: python

    from pathlib import Path

    import numpy as np

    from config.defaults import get_cfg_defaults
    from nema_quant.analysis import calculate_nema_metrics
    from nema_quant.cli import get_image_properties
    from nema_quant.io import load_nii_image
    from nema_quant.phantom import NemaPhantom

    cfg = get_cfg_defaults()
    cfg.merge_from_file("config.yaml")

    image, affine = load_nii_image(Path("image.nii"), return_affine=True)
    dims, spacing = get_image_properties(image, affine, None)
    phantom = NemaPhantom(cfg, dims, spacing)

    results, lung = calculate_nema_metrics(image, phantom, cfg, protocol="NU_2_2018")

    for r in results:
        print(r["diameter_mm"], r["percentaje_constrast_QH"], r["background_variability_N"])
    print("Lung:", np.mean(list(lung.values())))

The misspelled keys, such as ``percentaje_constrast_QH``, are the real names in the
code and in the CSV files.

Next Steps
----------

- :doc:`guides/roi_detector`: every control of the editor, for each phantom.
- :doc:`guides/configuration`: every YAML key and what it changes.
- :doc:`guides/cli_reference`: every command and option.
- :doc:`guides/batch_processing`: iterations and comparisons across experiments.
- :doc:`guides/how_it_works`: exactly how each number is calculated.
