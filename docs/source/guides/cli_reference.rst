Command Reference
=================

All commands are installed with ChameleonIQ. The ``nema_quant``, ``nema_quant_iter``,
``nema_merge`` and ``nema_coord`` names are legacy aliases of the same programs.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Command
     - Use it to
   * - ``chameleoniq_roi_detector``
     - Create the YAML configuration on screen. See :doc:`roi_detector`.
   * - ``chameleoniq_quant``
     - Analyse one image.
   * - ``chameleoniq_quant_iter``
     - Analyse a folder of iterations of one reconstruction.
   * - ``chameleoniq_merge``
     - Compare several experiments in one set of figures.
   * - ``chameleoniq_coord``
     - Convert between millimetres and voxel indices.
   * - ``chameleoniq_gui``
     - Launch ``quant``, ``quant_iter`` or ``merge`` from a form. See :doc:`gui`.

chameleoniq_quant
-----------------

.. code-block:: bash

    chameleoniq_quant INPUT_IMAGE --config CONFIG.yaml --output RESULTS.txt [options]

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Option
     - Default
     - Meaning
   * - ``input_image``
     - Required
     - Image file. It must end in ``.nii`` or ``.gz``.
   * - ``--output``, ``-o``
     - Required
     - Text report. The ``.pdf``, ``csv/`` and ``png/`` go in the same folder, which is created
       if needed.
   * - ``--config``, ``-c``
     - Required
     - YAML configuration.
   * - ``--standard``
     - ``NU_2_2018``
     - ``NU_2_2018``, ``NU_4_2008`` or ``DEDICATED_IQ``.
   * - ``--spacing X Y Z``
     - From the image
     - Voxel size in mm for sphere radii and background slices. It does not change
       ``ROIS.SPACING``.
   * - ``--save-visualizations``
     - Off
     - Saves one debug figure per sphere and one of the background ROIs.
   * - ``--visualizations-dir``
     - ``visualizations``
     - Folder for those figures, relative to where you run the command.
   * - ``--att-map``
     - None
     - Attenuation map. Adds ``png/torso_att_map.png``. Not used by ``NU_4_2008``.
   * - ``--outliner``
     - Off
     - Replaces the voxels equal to the maximum with the second-highest value.
   * - ``--jobs``, ``-j``
     - See below
     - Worker processes for the plots. ``1`` renders them one after another. The default is
       ``$CHAMELEONIQ_JOBS`` or, without it, the smaller of 4 and the number of CPUs.
   * - ``--advanced-metrics``, ``-a``
     - Off
     - Compares with ``--gt-image`` and writes ``csv/advanced_metrics.csv``.
   * - ``--gt-image``
     - None
     - Reference image for ``--advanced-metrics``.
   * - ``--log_level``
     - ``INFO``
     - ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR`` or ``CRITICAL``. ``DEBUG`` also shows the
       position chosen for each sphere.
   * - ``--show-config``
     -
     - Prints all options with their defaults and exits. Needs no other arguments.
   * - ``--version``
     -
     - Prints the version.

The exit code is 0 on success, 1 on error and 130 if you interrupt the run.

chameleoniq_quant_iter
----------------------

.. code-block:: bash

    chameleoniq_quant_iter INPUT_FOLDER --config CONFIG.yaml --output RESULTS.txt [options]

The options ``--output``, ``--config``, ``--standard``, ``--spacing``,
``--save-visualizations``, ``--visualizations-dir`` and ``--log_level`` work as above. It
adds ``--verbose`` (``-v``), which prints the full error when an iteration fails. It does
not have ``--att-map``, ``--outliner``, ``--jobs`` or ``--advanced-metrics``. See
:doc:`batch_processing`.

chameleoniq_merge
-----------------

.. code-block:: bash

    chameleoniq_merge EXPERIMENTS.xml --output OUTPUT_FOLDER --config CONFIG.yaml

Here ``--output`` is a **folder**. The YAML is used for the figure style. See
:doc:`batch_processing`.

chameleoniq_coord
-----------------

Millimetres are measured from the centre of the volume.

.. code-block:: console

    $ chameleoniq_coord mm2vox 58.84 23.74 -30.97 --dims 391 391 346 --spacing 2.0644 2.0644 2.0644
    mm coordinates (58.84, 23.74, -30.97) -> voxel indices (z,y,x): (157, 206, 224)

    $ chameleoniq_coord vox2mm 158 207 158 --dims 391 391 346 --spacing 2.0644 2.0644 2.0644
    voxel indices (158, 207, 158) -> mm coordinates (x,y,z): (-76.38, 24.77, -29.93)

Arguments are given in X, Y, Z order. ``mm2vox`` returns indices in Z, Y, X order.
``vox2mm`` also takes X Y Z, although its message shows them as Z, Y, X.
