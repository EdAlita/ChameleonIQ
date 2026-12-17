Architecture
============

Code Map
--------

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Module
     - Responsibility
   * - ``src/config/defaults.py``
     - All configuration keys and defaults (``get_cfg_defaults``).
   * - ``src/nema_quant/cli.py``
     - ``chameleoniq_quant``: arguments, logging and the order of the run (``run_analysis``).
   * - ``src/nema_quant/io.py``
     - Reading NIfTI files (``load_nii_image``) and saving masks and figures.
   * - ``src/nema_quant/readers/``
     - Reading every supported format (``load_image``), format detection and the reader
       registry. ``cli_support.py`` adds ``--frame`` and ``--raw-*`` to the programs.
   * - ``src/nema_quant/phantom.py``
     - ROIs in voxels (``NemaPhantom``).
   * - ``src/nema_quant/masks.py``
     - Circular and cylindrical masks.
   * - ``src/nema_quant/analysis.py``
     - The metrics: ``calculate_nema_metrics``, ``calculate_nema_metrics_nu4_2008``,
       ``calculate_weighted_cbr_from``.
   * - ``src/nema_quant/statistics.py``
     - Error propagation (``Estimator``).
   * - ``src/nema_quant/utils.py``
     - Phantom centre, lung insert and coordinate conversion (``chameleoniq_coord``).
   * - ``src/nema_quant/metrics.py``
     - Segmentation metrics for ``--advanced-metrics``.
   * - ``src/nema_quant/reporting.py``
     - Plots, CSV, text and PDF reports for one image.
   * - ``src/nema_quant/plot_pool.py``
     - Parallel plot rendering (``PlotPool``).
   * - ``src/nema_quant/interactive_roi_editor.py``
     - ``chameleoniq_roi_detector``: one editor class per standard.
   * - ``src/nema_quant_iter/``
     - ``chameleoniq_quant_iter``: its CLI and reports. Reuses the analysis functions above.
   * - ``src/nema_merge/``
     - ``chameleoniq_merge``: reads CSV files only and never opens an image.
   * - ``src/GUI/chameleon_iq.py``
     - ``chameleoniq_gui``: the ``COMMANDS`` table defines each form. Runs commands with
       ``subprocess``.
   * - ``tests/``
     - The ``pytest`` test suite.

Design Choices
--------------

- **Coordinates:** arrays are always indexed (z, y, x), and ROI lists use (y, x).
- **Parallel plots:** ``PlotPool`` writes the image once as a memory-mapped ``.npy`` file for
  all workers, rather than sending a copy with each task. Some CSV files are written by the
  plot functions, so they exist only after ``plot_pool.wait()``.
- **Lazy imports:** ``cli.py`` loads the analysis and reporting modules only when they are
  needed, so ``--help`` and ``--show-config`` start quickly.
- **Separated configuration:** ``NemaPhantom`` uses the voxel size of the image, while the lung
  insert, NU 4-2008 cylinders and plots use ``ROIS.SPACING``. Keep the two equal.

See :doc:`how_it_works` for the algorithms.
