Input Formats
=============

Every ChameleonIQ program reads the same image formats. You don't have to convert to
NIfTI first.

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - Format
     - What to pass
     - Notes
   * - NIfTI
     - ``.nii`` or ``.nii.gz`` file
     - Read exactly as before (``load_nii_image``).
   * - DICOM
     - A ``.dcm`` file, a DICOM file without an extension, or a **folder** holding one series
     - Slices are ordered by ImagePositionPatient and ImageOrientationPatient, and
       RescaleSlope/RescaleIntercept are applied to each slice. If a folder holds several
       series, the one with the most files is loaded and a warning names the others.
       Enhanced (per-frame functional group) multi-frame DICOM isn't supported.
   * - Analyze 7.5
     - The ``.hdr`` **or** the ``.img`` of a pair
     - Both files must be in the same folder. SPM scale factors are applied.
   * - ECAT7
     - ``.v`` file
     - The per-frame scale factor is applied. The calibration factor and decay correction
       are **not** applied (see below).
   * - RAW
     - ``.raw`` or ``.bin`` file
     - No header: you must give the shape, data type and voxel size (see below).

Data you get back
-----------------

- Values are always ``float32``, after the format's scaling has been applied.
- Arrays are in ``(z, y, x)`` order, exactly as stored. Nothing is resampled or reoriented.
  The affine is in LPS millimetres, the same convention SimpleITK uses for NIfTI.
  Analyze and ECAT are read with nibabel and converted to this convention.
- Voxel spacing is the true voxel size (the length of each affine column), so it is also
  correct for oblique acquisitions.
- No patient data is kept. For DICOM, only Modality, Units, SeriesDescription,
  Manufacturer, ManufacturerModelName, SeriesType, DecayCorrection, SliceThickness and the
  rescale values are kept. For ECAT, patient, physician, operator and facility fields are
  never read into the metadata.

Dynamic (4D) images
-------------------

The analysis is 3D only, so one frame is analysed at a time. Choose it with ``--frame``
(counted from 0). If you leave it out, frame 0 is used and a warning is logged.

.. code-block:: bash

    chameleoniq_quant dynamic.v --frame 3 --config config.yaml --output results/frame3.txt

ECAT quantification
-------------------

ECAT files store a per-frame ``scale_factor`` and a global ``ecat_calibration_factor``.
ChameleonIQ applies only the scale factor, so values stay in the units the file was stored
in. The calibration factor, frame start and duration, the decay correction factor and the
isotope are available in the metadata (``meta.extra``) if you need them.

.. note::

    nibabel's own ``get_fdata()`` multiplies by the calibration factor as well, so its values
    can differ from ChameleonIQ's by that factor.

RAW files
---------

A RAW file is only bytes. Describe it on the command line:

.. code-block:: bash

    chameleoniq_quant scan.raw --raw-shape 47 128 128 --raw-dtype float32 \
        --spacing 2.0 2.0 3.27 --config config.yaml --output results/analysis.txt

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Option
     - Default
     - Meaning
   * - ``--raw-shape Z Y X``
     - Required
     - Number of slices, rows and columns.
   * - ``--raw-dtype``
     - Required
     - ``float32``, ``float64``, ``int16``, ``uint16``, ``int32``, ``uint8``, … (any NumPy type).
   * - ``--spacing X Y Z``
     - Required for RAW
     - Voxel size in mm. In ``chameleoniq_roi_detector``, whose ``--spacing`` takes a single
       value, use ``--raw-spacing X Y Z`` instead.
   * - ``--raw-byteorder``
     - ``little``
     - ``little`` or ``big`` endian.
   * - ``--raw-offset``
     - 0
     - Bytes to skip before the data (for example, a vendor header).

If the file size doesn't match shape × data type, the program stops with an error that
says how many bytes it expected.

Iterations
----------

``chameleoniq_quant_iter`` accepts a folder that mixes these formats. It also accepts
**one DICOM series subfolder per iteration** (``frames/frame01/``, ``frames/frame02/``, …).
See :doc:`batch_processing`.

Python
------

.. code-block:: python

    from nema_quant.readers import load_image

    image, meta = load_image("scan.nii.gz")
    image, meta = load_image("dicom_series/")
    image, meta = load_image("dynamic.v", frame=3)
    image, meta = load_image(
        "scan.raw", shape=(47, 128, 128), dtype="float32", spacing=(2.0, 2.0, 3.27)
    )

    meta.spacing    # (x, y, z) in mm
    meta.affine     # 4x4, same as load_nii_image(..., return_affine=True)
    meta.format     # "nifti", "dicom", "analyze", "ecat" or "raw"

``load_image`` raises ``FileNotFoundError`` for a missing path,
``UnsupportedFormatError`` if the format can't be identified, and
``MissingMetadataError`` if RAW options are missing. Both are subclasses of ``ValueError``.
Pass ``format="raw"`` (or another name) to skip detection. You can add a new format with
``nema_quant.readers.register_reader``. See :doc:`../api/nema_quant_readers`.
