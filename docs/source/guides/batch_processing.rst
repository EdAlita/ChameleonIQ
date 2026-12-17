Iterations and Comparisons
==========================

Several Iterations of One Reconstruction
----------------------------------------

Put the frames in one folder and point ``chameleoniq_quant_iter`` at it:

.. code-block:: bash

    chameleoniq_quant_iter frames/ --config config.yaml --output results/analysis.txt

How the files are selected:

- Every supported format is considered: ``.nii``, ``.nii.gz``, ``.hdr``/``.img`` (counted
  once), ``.v``, ``.dcm`` and DICOM files without extension. A **subfolder** holding a DICOM
  series counts as one iteration, and the pattern is matched against the folder name.
  RAW files (``.raw``, ``.bin``) are included only when ``--raw-shape`` is given. See
  :doc:`input_formats`.
- If two inputs give the same iteration number, a warning names both.
- ``FILE.USER_PATTERN`` extracts the iteration number from the name. By default
  ``frame(\d+)`` reads 9 from ``scan.frame09.subs05.nii``.
- Files without a match, such as an attenuation map in the same folder, are skipped.
- Files are processed in order of iteration number.

.. note::

   With ``NU_2_2018`` and ``DEDICATED_IQ``, **iterations 1 and 2 are left out of the reports,
   plots and CSV**. This is fixed in the code. The text report says so, for example ``Iterations analyzed: 3, 6, 9 (excluded 1, 2)``.

The terminal ends with a summary such as this one, from three iterations of a real run:

.. code-block:: text

    Iteration 6:       avg contrast: 60.9%, avg background varibility: 7.6% ,avg lung: 32.7%
    Iteration 9:       avg contrast: 64.6%, avg background varibility: 8.1% ,avg lung: 31.3%
    wCBR Analysis:
      - Peak wCBR: 6.172 at iteration 9
      - Improvement from start: +14.8%
      - Final vs peak: +0.0%

.. figure:: ../_static/examples/iter_bgpc.jpg
   :width: 80%
   :align: center
   :alt: Contrast against background variability for each sphere across iterations

   ``bg_vs_pc_plot.jpg``. Each line is a sphere and each point an iteration. More iterations
   raise the contrast and also the noise.

.. figure:: ../_static/examples/iter_wcbr.jpg
   :width: 80%
   :align: center
   :alt: Weighted CBR against iteration number

   ``weighted_cbr_convergence_analysis.jpg``. It marks the first iteration and the peak.
   This real run used only iterations 3, 6 and 9.

Comparing Experiments
---------------------

``chameleoniq_merge`` puts several finished analyses in the same figures. First run
``chameleoniq_quant`` for each experiment, then list the resulting CSV files in an XML file:

.. code-block:: xml

    <?xml version="1.0" encoding="UTF-8"?>
    <experiments>
      <experiment name="SCF 0.25"
                  path="analysis/0.25/csv/analysis_results.csv"
                  lung_path="analysis/0.25/csv/lung_results.csv"
                  plot_status="enhanced"/>
      <experiment name="SCF 0.5"
                  path="analysis/0.5/csv/analysis_results.csv"
                  lung_path="analysis/0.5/csv/lung_results.csv"
                  plot_status="enhanced"/>
      <experiment name="SCF 1.5"
                  path="analysis/1.5/csv/analysis_results.csv"
                  lung_path="analysis/1.5/csv/lung_results.csv"
                  plot_status="reference"/>
    </experiments>

.. code-block:: bash

    chameleoniq_merge experiments.xml --output merged/ --config config.yaml

.. list-table::
   :header-rows: 1
   :widths: 20 12 68

   * - Attribute
     - Required
     - Meaning
   * - ``name``
     - Yes
     - Label in the legend. Experiments keep the order of the file.
   * - ``path``
     - Yes
     - ``analysis_results.csv`` of that experiment.
   * - ``plot_status``
     - No
     - ``enhanced`` (the default) draws a highlighted line. Any other value draws a thin grey
       reference line without a legend entry.
   * - ``lung_path``
     - No
     - ``lung_results.csv``. Adds the lung comparison.
   * - ``dose``
     - No
     - A number. Adds the dose plots.
   * - ``advanced_path``
     - No
     - ``advanced_metrics.csv``. Adds the advanced metric plots and heat maps with t-tests and
       Bonferroni correction. Only these metrics get statistical tests.

.. figure:: ../_static/examples/merge_plot.jpg
   :width: 100%
   :align: center
   :alt: Contrast and variability against diameter for three experiments

   ``merge_analysis_plot.jpg`` for the XML above, on real analyses. SCF 1.5 is the thin grey
   reference line.

Many Independent Images
-----------------------

There is no option for processing several unrelated images at once. Use a shell loop:

.. code-block:: bash

    for image in images/*.nii; do
        name=$(basename "$image" .nii)
        chameleoniq_quant "$image" --config config.yaml --output "results/$name/$name.txt"
    done

Give each image its own output folder. ``csv/`` and ``png/`` have fixed file names, so a
shared folder would overwrite them.
