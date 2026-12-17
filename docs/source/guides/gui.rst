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
       Image fields have **File** (filtered to the supported formats) and **Folder** (for a DICOM
       series) buttons.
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
       ``--advanced-metrics``, ``--gt-image``, ``--log_level``, and the input format options
   * - **Quant Iterations**
     - ``nema_quant_iter`` (the legacy alias of ``chameleoniq_quant_iter``)
     - ``input_path`` (a folder), ``--output``, ``--config``, ``--standard``,
       ``--save-visualizations``, ``--log_level``, ``--verbose`` (ticked by default), and the
       input format options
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

Input Format Options
--------------------

**Single Quant** and **Quant Iterations** have an **Input Format Options** group for
DICOM, ECAT and RAW inputs (see :doc:`input_formats`):

- ``--frame``: frame of a 4D image.
- ``--spacing``: three values, X Y Z, separated by spaces or commas. Required for RAW.
- ``--raw-shape``: three values, Z Y X.
- ``--raw-dtype`` and ``--raw-byteorder``: leave them empty unless the input is RAW.
- ``--raw-offset``: bytes to skip.

Empty fields aren't passed to the command.

Limits
------

- **Options not in the form:** ``--outliner``, ``--jobs``, ``--att-map`` and
  ``--visualizations-dir``. Use the command line for these.
- **Folders:** type or paste the folder path for ``--output`` in **Merge**.
- **ROI detector:** it is not in the launcher. Create the YAML with
  ``chameleoniq_roi_detector`` first.
