Output Files
============

``--output`` sets the folder and the base name of the reports. These lists come from real
runs of version 3.0.2.

chameleoniq_quant
-----------------

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15

   * - File
     - ``NU_2_2018``
     - ``DEDICATED_IQ``
     - ``NU_4_2008``
   * - ``NAME.txt``, ``NAME.pdf``
     - Yes
     - Yes
     - Yes
   * - ``csv/analysis_results.csv``, ``png/analysis_plot.png``
     - Yes
     - Yes
     - No
   * - ``csv/lung_results.csv``, ``png/boxplot_with_mean_std.png``
     - Yes
     - No
     - No
   * - ``png/rois_location.png``, ``rois_location_coronal.png``, ``torso.png``
     - Yes
     - Yes
     - No
   * - ``png/transverse_sphere.png``, ``coronal_sphere.png``
     - Yes
     - No
     - No
   * - ``csv/rc_results.csv``, ``png/rc_plot.png``
     - No
     - No
     - Yes
   * - ``csv/spillover_ratio.csv``, ``png/spillover_ratio.png``, ``png/iq_rois.png``
     - No
     - No
     - Yes

The log goes to ``logs/<timestamp>.log`` in the folder where you ran the command. With
``--advanced-metrics``, ``csv/advanced_metrics.csv`` is added.

With ``--save-visualizations``, the ``visualizations`` folder also receives
``hot_sphere_<d>mm_slice_<z>_visualization.png`` for each sphere, showing the image, the
mask and the masked region, and ``background_rois_slice_<z>.png``.

Columns of analysis_results.csv
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Column
     - Meaning
   * - ``diameter_mm``
     - Sphere diameter
   * - ``percentaje_constrast_QH``
     - Contrast :math:`Q_H` (%)
   * - ``percentaje_constrast_QH_error``
     - Propagated uncertainty of :math:`Q_H`
   * - ``percentaje_constrast_QH_%STD``
     - That uncertainty as a percentage of :math:`Q_H`
   * - ``background_variability_N``
     - Variability :math:`N` (%)
   * - ``background_variability_error``
     - Propagated uncertainty of :math:`N`
   * - ``background_variability_%STD``
     - That uncertainty as a percentage of :math:`N`
   * - ``avg_hot_counts_CH``
     - :math:`C_H`, in the units of the image
   * - ``avg_bkg_counts_CB``
     - :math:`C_B`, in the units of the image
   * - ``bkg_std_dev_SD``
     - :math:`SD_B`, in the units of the image

``lung_results.csv`` has one ``data`` column with one value per slice.

chameleoniq_quant_iter
----------------------

.. code-block:: text

    results/
    ├── NAME.txt, NAME.pdf
    ├── csv/results_data.csv
    ├── logs/NAME_<timestamp>.log
    └── png/
        ├── analysis_plot_iterations.jpg            # Q and N per iteration
        ├── bg_vs_pc_plot.jpg                       # Contrast against variability
        ├── cbr_convergence_analysis.jpg            # CBR of each sphere
        ├── lung_boxplot_iterations.jpg             # Lung values per iteration
        └── weighted_cbr_convergence_analysis.jpg   # Weighted CBR

``DEDICATED_IQ`` writes the same files except the lung plot. ``NU_4_2008`` writes ``NAME.txt``,
``NAME.pdf`` and, in ``png/``, ``crc_convergence_nu4_iter.jpg``, ``spillover_convergence_nu4_iter.jpg``
and ``uniformity_convergence_nu4_iter.jpg``, with no CSV.

``results_data.csv`` has one row per sphere and iteration. It holds ``diameter_mm``,
``percentaje_constrast_QH``, ``background_variability_N``, ``avg_hot_counts_CH``,
``avg_bkg_counts_CB``, ``bkg_std_dev_SD``, ``iteration``, ``weighted_CBR``, ``weighted_FOM``
and the CBR of each sphere (``37_CBR`` to ``10_CBR``).

chameleoniq_merge
-----------------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - File
     - Written when
   * - ``merge_analysis_plot.jpg``
     - Always
   * - ``merge_boxplot_analysis.jpg``
     - An experiment has ``lung_path``
   * - ``dose_merged_plot.jpg``, ``dose_10.0mm_sphere_plot.jpg``, ``dose_17.0mm_sphere_plot.jpg``
     - An experiment has a numeric ``dose``
   * - ``global_metrics_boxplot_*``, ``unified_statistical_heatmaps_advanced_basic.jpg``,
       ``statistical_summary_matrix.jpg``, ``statistical_summary_table.csv``
     - An experiment has ``advanced_path``
