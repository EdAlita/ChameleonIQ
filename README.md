<p align="center">
  <img
    alt="Logo Banner"
    src="https://raw.githubusercontent.com/EdAlita/nema_analysis_tool/main/data/banner.png"
  >
</p>

<p align="center">
  <a href="https://github.com/EdAlita/nema_analysis_tool/actions/workflows/tests.yml">
    <img alt="Tests" src="https://github.com/EdAlita/nema_analysis_tool/actions/workflows/tests.yml/badge.svg?branch=main">
  </a>
  <a href="https://github.com/psf/black">
    <img alt="Code style: black" src="https://img.shields.io/badge/code%20style-black-000000.svg">
  </a>
  <a href="https://github.com/EdAlita/nema_analysis_tool/blob/main/LICENSE">
    <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg">
  </a>
  <a>
    <img alt="Python" src="https://img.shields.io/badge/language-Python-blue?logo=python">
  </a>
  <a>
    <img alt="Git Download" src="https://img.shields.io/github/downloads/EdAlita/nema_analysis_tool/total">
  </a>
  <a>
    <img alt="Git Release" src="https://img.shields.io/github/v/release/EdAlita/ChameleonIQ">
  </a>
</p>


# ChameleonIQ: Nema-aware Image Quality Tool for Python

This project is a Python-based tool for the automated analysis of PET image quality under NEMA NU 2-2018 and NU 4-2008, and on dedicated IQ phantoms.

Full documentation: [chameleoniq.readthedocs.io](https://chameleoniq.readthedocs.io/en/latest/)

## Quick start

```bash
pip install ChameleonIQ
chameleoniq_roi_detector image.nii    # Check the ROIs, then press "Generate & Save YAML"
chameleoniq_quant image.nii --config config.yaml --output results/analysis.txt
```

ChameleonIQ reads NIfTI, DICOM, Analyze, ECAT7 and RAW images directly:

```bash
chameleoniq_quant scan.nii.gz   --config config.yaml --output results/nifti.txt
chameleoniq_quant dicom_series/ --config config.yaml --output results/dicom.txt   # folder with one series
chameleoniq_quant scan.hdr      --config config.yaml --output results/analyze.txt # .hdr or .img
chameleoniq_quant dynamic.v --frame 3 --config config.yaml --output results/ecat.txt
chameleoniq_quant scan.raw --raw-shape 47 128 128 --raw-dtype float32 --spacing 2 2 3.27 \
    --config config.yaml --output results/raw.txt
```

Results are written next to `--output`: `analysis.txt`, `analysis.pdf`, `csv/` and `png/`. To see which voxel size, activity ratio and other settings to check, read the [configuration guide](https://chameleoniq.readthedocs.io/en/latest/guides/configuration.html).

Please use this cite when using the sofware:

     Ulin-Briseno, E. (2026). ChameleonIQ (Version 3.1.0) [Computer software]. https://github.com/EdAlita/ChameleonIQ


## Features

*   Calculates Percent Contrast (Q_H,j), Percent Background Variability (N_j), and Accuracy of Corrections (ΔC_lung,i).
*   Utilizes 3D Regions of Interest (ROIs) based on the NEMA Body Phantom.
*   Reads NIfTI, DICOM, Analyze, ECAT7 and RAW images (see [Supported formats](#supported-formats)).
*   Lets you override the voxel spacing with `--spacing`.
*   Automatic postions of ROIs on given centers

## Supported formats

| Format | Input | Notes |
|---|---|---|
| NIfTI | `.nii`, `.nii.gz` | Read exactly as before. |
| DICOM | `.dcm`, files without extension, or a series folder | Slices sorted by ImagePositionPatient; RescaleSlope/Intercept applied. If a folder has several series, the largest is loaded. |
| Analyze 7.5 | `.hdr` or `.img` of a pair | Both files in the same folder. |
| ECAT7 | `.v` | Per-frame scale factor applied; calibration factor reported, not applied. 4D: pick with `--frame`. |
| RAW | `.raw`, `.bin` | Needs `--raw-shape Z Y X`, `--raw-dtype` and `--spacing X Y Z` (optional `--raw-byteorder`, `--raw-offset`). |

Images are loaded as `float32` arrays in `(z, y, x)` order without reorientation, and no patient data is kept. In Python:

```python
from nema_quant.readers import load_image

image, meta = load_image("dicom_series/")        # also .nii, .hdr, .v, ...
image, meta = load_image("scan.raw", shape=(47, 128, 128), dtype="float32", spacing=(2.0, 2.0, 3.27))
print(meta.spacing, meta.format)
```

Details: [input formats guide](https://chameleoniq.readthedocs.io/en/latest/guides/input_formats.html).

## How to get Started?
Read these:
- [**Installation instructions**](https://github.com/EdAlita/ChameleonIQ/wiki/Installation)
- [**Usage instructions**](https://github.com/EdAlita/ChameleonIQ/wiki/Usage)
- [**How it works?**](https://github.com/EdAlita/ChameleonIQ/wiki/How-it-works)

Additional information:
- [**What will change?**](https://github.com/EdAlita/ChameleonIQ/wiki/Changelog)

## License
This project is licensed under the Apache License 2.0 - see the [LICENSE.md](Lhttps://github.com/EdAlita/ChameleonIQ/blob/main/LICENSE.txt) file for details.

## Acknowledgements

<p align="center">
  <img
    alt="i3m logo"
    src="https://i3m.csic.upv.es/wp-content/uploads/2023/09/logo-web-i3m.png"
    width="800"
  >
</p>

ChameleonIQ is an open-source project developed as part of my research activities at the Institute for [Institute for Instrumentation in Molecular Imaging (i3M)](https://i3m.csic.upv.es/). I gratefully acknowledge the support of the [Detectors for Molecular Imaging Laboratory (DMIL)](https://i3m.csic.upv.es/research/stim/dmil/), i3M, and the Spanish National Research Council (CSIC). The i3M is a joint research center established in 2010 by the Universitat Politècnica de València (UPV) and CSIC, located on the Vera Campus in Valencia, Spain.

[//]: # (- [Ignore label]&#40;documentation/ignore_label.md&#41;)
