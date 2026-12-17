"""
Shared ``--output`` / ``--config`` handling for the ChameleonIQ CLIs.

Kept free of heavy imports so ``chameleoniq_quant`` and
``chameleoniq_quant_iter`` can both use it without importing each other.
"""

import argparse
import os
from pathlib import Path

CONFIG_ENV_VAR = "CHAMELEONIQ_CONFIG"


def default_output_path(input_path: str) -> Path:
    """Results path used when ``--output`` is omitted.

    ``scan.nii.gz`` -> ``./scan_results/scan_results.txt``. A dedicated folder
    keeps the ``.pdf``, ``csv/``, ``png/`` and ``logs/`` written next to the
    report together, and the current directory avoids writing into the input's
    folder (which may be read-only or shared). Folders (DICOM series, iteration
    folders) use the folder name unchanged.
    """
    path = Path(input_path.rstrip("/\\"))
    name = path.name or "chameleoniq"
    if path.is_dir():
        stem = name
    elif name.lower().endswith(".nii.gz"):
        stem = name[: -len(".nii.gz")]
    else:
        stem = Path(name).stem
    run_name = f"{stem}_results"
    return Path.cwd() / run_name / f"{run_name}.txt"


def add_output_and_config_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the optional ``--output`` and the (env-defaultable) ``--config``."""
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Path to output file for results (default: "
        "./<input name>_results/<input name>_results.txt)",
    )

    # The config describes the acquisition (activities, ratio, spacing...), so
    # it is never guessed: it must be given per run, or the user can define
    # their own default once through the CHAMELEONIQ_CONFIG variable.
    env_config = os.environ.get(CONFIG_ENV_VAR) or None
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=env_config,
        required=env_config is None,
        help="Path to custom YAML configuration file. Required unless "
        f"${CONFIG_ENV_VAR} is set. Run `chameleoniq_quant --show-config` for "
        "every option and its default, or see the HOW IT WORKS section of "
        "the documentation.",
    )


def fill_default_output(args: argparse.Namespace, input_attr: str) -> None:
    """Derive ``args.output`` from the input when ``--output`` was omitted."""
    if args.output is None:
        args.output = str(default_output_path(getattr(args, input_attr)))
