Graphical Launcher
==================

``chameleoniq_gui`` is a form that builds and runs a command for you. It adds no analysis
of its own: pressing **Run Command** runs the same programs described in
:doc:`cli_reference`.

Start it from a terminal, because the progress and errors of the analysis appear there:

.. code-block:: bash

    chameleoniq_gui

.. figure:: ../_static/gui.png
   :width: 80%
   :align: center
   :alt: The command launcher with numbered controls

   The launcher with its first command selected.

.. list-table::
   :header-rows: 1
   :widths: 6 28 66

   * - #
     - Control
     - What it does
   * - 1
     - **Select Command**
     - Chooses the program. The form below changes to match it.
   * - 2
     - **Required Parameters**
     - The fields each program needs. **Browse** opens a file dialog, or you can type the path.
   * - 3
     - ``--standard``
     - Starts on ``NU_4_2008``, while the command line defaults to ``NU_2_2018``. Check it
       every time.
   * - 4
     - **Optional Parameters**
     - Tick boxes for flags and lists for choices.
   * - 5
     - **Run Command**
     - **Closes the window**, runs the command and waits for it to finish. It does not check
       the fields first, so a missing value shows up as an error in the terminal.
   * - 6
     - **Cancel**
     - Closes the window without running anything.

The Three Commands
------------------

.. list-table::
   :header-rows: 1
   :widths: 22 28 50

   * - In the list
     - Program it runs
     - Fields
   * - **Single Quant**
     - ``chameleoniq_quant``
     - ``input_image``, ``--output``, ``--config``, ``--standard``, ``--save-visualizations``,
       ``--advanced-metrics``, ``--gt-image``, ``--log_level``
   * - **Quant Iterations**
     - ``nema_quant_iter`` (the legacy alias of ``chameleoniq_quant_iter``)
     - ``input_path``, ``--output``, ``--config``, ``--standard``, ``--save-visualizations``,
       ``--log_level``, ``--verbose`` (ticked by default)
   * - **Merge**
     - ``chameleoniq_merge``
     - ``xml_config``, ``--output``, ``--config``, ``--log_level``

For example, this form:

.. code-block:: text

    input_image   /data/image.nii
    --output      /results/analysis.txt
    --config      /data/config.yaml
    --standard    NU_2_2018
    --log_level   INFO

runs exactly this command:

.. code-block:: bash

    chameleoniq_quant --output /results/analysis.txt --config /data/config.yaml \
        --standard NU_2_2018 --log_level INFO /data/image.nii

Limits
------

- **Options not in the form:** ``--spacing``, ``--outliner``, ``--jobs``, ``--att-map`` and
  ``--visualizations-dir``. Use the command line for these.
- **Folders:** **Browse** selects files only. Type or paste the folder path for ``input_path`` in
  **Quant Iterations** and for ``--output`` in **Merge**.
- **ROI detector:** it is not in the launcher. Create the YAML with
  ``chameleoniq_roi_detector`` first.
