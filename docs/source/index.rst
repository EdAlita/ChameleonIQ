ChameleonIQ Documentation
==========================

.. image:: _static/banner.png
   :alt: ChameleonIQ Banner
   :align: center
   :width: 100%

.. image:: https://img.shields.io/badge/Python-3.11%2B-blue
   :alt: Python 3.11+
   :target: https://www.python.org/downloads/

.. image:: https://img.shields.io/badge/License-MIT%2FAPACHE%2FBSD-green
   :alt: License

Welcome to ChameleonIQ
~~~~~~~~~~~~~~~~~~~~~~

**ChameleonIQ** is a Python tool that automates PET image quality analysis under NEMA NU 2-2018 and NU 4-2008,
and on dedicated IQ phantoms. From a PET image (NIfTI, DICOM, Analyze, ECAT7 or RAW) and a YAML configuration, it calculates the metrics of each standard
with propagated uncertainty and writes text, CSV, figures and PDF reports.

New here? Start with :doc:`getting_started`. To understand each number, read :doc:`guides/how_it_works`.

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   getting_started
   installation

.. toctree::
   :maxdepth: 2
   :caption: Documentation

   guides/roi_detector
   guides/configuration
   guides/input_formats
   guides/cli_reference
   guides/gui
   guides/batch_processing
   guides/outputs
   guides/how_it_works
   guides/architecture
   guides/troubleshooting

.. toctree::
   :maxdepth: 1
   :caption: Python API

   api/config
   api/nema_quant
   api/nema_quant_iter
   api/nema_merge

.. toctree::
   :maxdepth: 1
   :caption: Additional Resources

   guides/changelog
   guides/license
   guides/contributing
   guides/future_work
   guides/faq

Key Features
~~~~~~~~~~~~

- **Three protocols**: ``NU_2_2018``, ``NU_4_2008`` and ``DEDICATED_IQ``
- **Metrics**: percent contrast, background variability, lung insert accuracy, recovery coefficient, spill-over ratio and uniformity, with propagated uncertainty
- **ROI detector**: proposes the ROI positions, lets you correct them on screen and saves the YAML
- **Graphical launcher**: runs the analyses from a form
- **Reports**: text, CSV, PNG/JPG figures and PDF
- **Iterations and comparisons**: convergence across iterations and figures across experiments
- **Configuration**: one YAML file per phantom setup

Installation
~~~~~~~~~~~~

Install the latest version::

    pip install ChameleonIQ

For development installation::

    git clone https://github.com/EdAlita/ChameleonIQ
    cd ChameleonIQ
    pip install -e .

Citation
~~~~~~~~

If you use ChameleonIQ in your research, please cite:

.. code-block:: bibtex

    @software{ulin2026chameleoniq,
        author = {Ulin-Briseno, Edwing Y.},
        title = {ChameleonIQ: NEMA Image Quality Analysis Tool},
        year = {2026},
        url = {https://github.com/EdAlita/ChameleonIQ}
    }

Support & Contribution
~~~~~~~~~~~~~~~~~~~~~~

- **Repository**: `GitHub <https://github.com/EdAlita/ChameleonIQ>`_
- **Issues**: `Report Bugs <https://github.com/EdAlita/ChameleonIQ/issues>`_
- **License**: MIT AND (Apache-2.0 OR BSD-2-Clause)

Acknowledgements
~~~~~~~~~~~~~~~~

ChameleonIQ is developed at the `Institute for Instrumentation in Molecular Imaging (i3M) <https://i3m.csic.upv.es/>`_,
a joint research center of the Universitat Politècnica de València (UPV) and the Spanish National Research Council (CSIC).

Copyright © 2026 Edwing Y. Ulin-Briseno

Built with `Sphinx <https://www.sphinx-doc.org/>`_ and `ReadTheDocs Theme <https://sphinx-rtd-theme.readthedocs.io/>`_
