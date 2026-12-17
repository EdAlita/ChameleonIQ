"""
Command Line Interface for NEMA Analysis Tool

This module provides the command-line interface functionality for the NEMA NU 2-2018 image quality analysis tool.

Author: Edwing Yair Ulin Briseño
Date: 2025-07-28
"""

import argparse
import datetime
import logging
import os
import re
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import numpy.typing as npt
import yacs.config
from rich.highlighter import Highlighter
from rich.logging import RichHandler

from config.defaults import get_cfg_defaults
from nema_quant.analysis import (
    calculate_nema_metrics,
    calculate_nema_metrics_nu4_2008,
    calculate_weighted_cbr_from,
)
from nema_quant.cli_defaults import add_output_and_config_arguments, fill_default_output
from nema_quant.io import load_nii_image
from nema_quant.phantom import NemaPhantom
from nema_quant.readers.base import spacing_from_affine
from nema_quant.readers.cli_support import add_reader_arguments, load_volume

from .reporting import (
    generate_boxplot_with_mean_std,
    generate_cbr_convergence_plot,
    generate_crc_convergence_plot_nu4_iter,
    generate_pc_vs_bg_plot,
    generate_plots,
    generate_reportlab_report,
    generate_reportlab_report_nu4_iter,
    generate_spillover_convergence_plot_nu4_iter,
    generate_uniformity_convergence_plot_nu4_iter,
    generate_wcbr_convergence_plot,
    save_results_to_txt,
    save_results_to_txt_nu4_iter,
)

is_headless = not os.environ.get("DISPLAY") and sys.platform != "win32"
if is_headless:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QT_LOGGING_RULES"] = "*.debug=false;qt.qpa.*=false"

matplotlib.use("Agg")  # Set non-interactive backend before importing pyplot


class NumberHighlighter(Highlighter):
    """Highlight numeric values in log messages without highlighting paths."""

    _number_pattern = re.compile(
        r"(?<![A-Za-z0-9_/.-])([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?%?)(?![A-Za-z0-9_/.-])"
    )

    def highlight(self, text: Any) -> None:
        for match in self._number_pattern.finditer(text.plain):
            text.stylize("bold cyan", match.start(1), match.end(1))


def create_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser."""
    parser = argparse.ArgumentParser(
        description="ChameleonIQ Quant Iterations Domain Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
    Examples:
    # Quickstart: only the folder and its config. Results go to
    # ./input_dir_results/input_dir_results.txt
    chameleoniq_quant_iter input_dir/ --config custom_config.yaml

    # Same, with your own default config set once in the environment
    export CHAMELEONIQ_CONFIG=~/configs/my_scanner.yaml
    chameleoniq_quant_iter input_dir/

    # Choose where the results are written
    chameleoniq_quant_iter input_dir/ --config custom_config.yaml --output results.txt

    # input_dir/ may mix NIfTI, Analyze (.hdr/.img), ECAT (.v) and DICOM files, and
    # DICOM series subfolders (e.g. input_dir/frame01/, input_dir/frame02/).
    # RAW files are included only when --raw-shape is given.
    """,
    )

    parser.add_argument(
        "input_path",
        type=str,
        help="Folder with one image per iteration (any supported format, or one DICOM "
        "series subfolder per iteration)",
    )

    add_output_and_config_arguments(parser)

    parser.add_argument(
        "--standard",
        choices=["NU_2_2018", "NU_4_2008", "DEDICATED_IQ"],
        default="NU_2_2018",
        help="NEMA standard to use for phantom definitions (default: NU_2_2018)",
    )

    # Optional arguments
    parser.add_argument(
        "--spacing", nargs=3, type=float, help="Voxel spacing in mm (x, y, z)"
    )

    parser.add_argument(
        "--save-visualizations",
        action="store_true",
        help="Save visualization images of ROI masks and analysis regions",
    )

    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level",
    )

    parser.add_argument(
        "--visualizations-dir",
        type=str,
        default="visualizations",
        help="Directory to save visualization images (default: visualizations)",
    )

    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose output"
    )

    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('ChameleonIQ')}"
    )

    add_reader_arguments(parser)

    return parser


def _log_section(title: str) -> None:
    logging.info(f"── {title} ──")


def _log_kv(key: str, value: Any, key_width: int = 20) -> None:
    logging.info(f"{key + ':':<{key_width}} {value}")


def setup_logging(log_level: int = 20, output_path: Optional[str] = None) -> None:
    """Configure logging for the application."""

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    if output_path:
        output_path_obj = Path(output_path)
        run_name = output_path_obj.stem
        log_filename = f"{run_name}_{timestamp}.log"
        log_dir = output_path_obj.parent / "logs"
    else:
        log_filename = f"{timestamp}.log"
        log_dir = Path("logs")

    log_dir.mkdir(parents=True, exist_ok=True)
    log_file_path = log_dir / log_filename

    logging.basicConfig(
        level=log_level,
        format="%(message)s",
        datefmt="[%H:%M:%S]",
        handlers=[
            logging.FileHandler(log_file_path, mode="w", encoding="utf-8"),
            RichHandler(
                rich_tracebacks=True,
                markup=True,
                show_path=False,
                highlighter=NumberHighlighter(),
                keywords=[
                    "Logging initialized. Log file:",
                    "Tool:",
                    "Input folder:",
                    "Output file:",
                    "Config file:",
                    "NEMA standard:",
                    "Number of ROIs defined:",
                    "Background offsets:",
                    "File pattern:",
                    "Number of image files found:",
                    "Processing file:",
                    "Average of Accuracy Corrections:",
                    "Weighted CBR:",
                ],
            ),
        ],
    )

    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("report_lab").setLevel(logging.WARNING)

    logging.info(f"Logging initialized. Log file: {log_file_path}")


def load_configuration(
    config_path: Optional[str], standard: str = "NU_2_2018"
) -> yacs.config.CfgNode:
    """Load configuration from file or use defaults."""
    cfg = get_cfg_defaults()

    if config_path:
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        cfg.merge_from_file(config_path)

    return cfg


def get_image_properties(
    image_data: npt.NDArray[Any],
    affine: Optional[npt.NDArray[Any]],
    spacing_override: Optional[Tuple[float, float, float]],
) -> Tuple[Tuple[int, int, int], Tuple[float, float, float]]:
    """Extract image dimensions and voxel spacing."""
    image_dims = (image_data.shape[0], image_data.shape[1], image_data.shape[2])

    if spacing_override:
        voxel_spacing = spacing_override
        logging.debug(f" Using provided voxel spacing: {voxel_spacing} mm")
    elif affine is not None:
        # Column norms: equal to abs(diagonal) for axis-aligned images, and
        # still the true voxel size for oblique ones.
        voxel_spacing = spacing_from_affine(affine)
        logging.debug(f" Extracted voxel spacing from image: {voxel_spacing} mm")
    else:
        # Default spacing
        voxel_spacing = (1.0, 1.0, 1.0)
        logging.warning(
            "No voxel spacing information available. Using default: (1.0, 1.0, 1.0) mm"
        )

    logging.debug(f" Image dimensions: {image_dims}")

    return image_dims, voxel_spacing


def get_nii_iterations(folder_path: Path, pattern: str) -> List[Dict[str, Any]]:
    r"""
    Finds .nii files in a directory and extracts iteration indices from filenames using a user-specified pattern.

    Scans the given folder for all files ending in '.nii' and applies a regular expression to their filenames,
    extracting the numeric iteration label according to the pattern (e.g., 'frame01', 'iter05'). Returns a list
    of dictionaries containing the file path and the extracted iteration number.

    Parameters
    ----------
    folder_path : str
        Path to the directory containing .nii files.
    pattern : str, optional
        Regular expression pattern containing a capturing group for the iteration number
        (default is r'frame(\d+)').

    Returns
    -------
    List[Dict[str, Any]]
        List of dictionaries for each .nii file matching the pattern, with:
            'path' : str
                Absolute path to the .nii file.
            'iteration' : int
                The extracted iteration number from the filename
    """
    iter_pattern = re.compile(pattern, re.IGNORECASE)
    nii_files = [f for f in os.listdir(folder_path) if f.endswith(".nii")]
    results: List[Dict[str, Any]] = []
    for fname in nii_files:
        match = iter_pattern.search(fname)
        if match:
            iteration = int(match.group(1))
            results.append(
                {"path": os.path.join(folder_path, fname), "iteration": iteration}
            )
    return sorted(results, key=lambda x: x["iteration"])


def get_image_iterations(
    folder_path: Path, pattern: str, include_raw: bool = False
) -> List[Dict[str, Any]]:
    r"""
    Find image files of any supported format and extract their iteration numbers.

    Like :func:`get_nii_iterations`, but matches every supported single-file
    format (``.nii``, ``.nii.gz``, ``.hdr``/``.img``, ``.v``, ``.dcm``, DICOM
    files without extension) and subfolders that contain a DICOM series. The
    regular expression is applied to the file or folder name. An Analyze pair
    is counted once (via its ``.hdr``). RAW files (``.raw``, ``.bin``) are only
    included when ``include_raw`` is True, because they need ``--raw-*`` options.

    Parameters
    ----------
    folder_path : pathlib.Path
        Directory to scan (not recursive beyond DICOM series subfolders).
    pattern : str
        Regular expression with one capturing group for the iteration number.
    include_raw : bool, optional
        Also match ``.raw``/``.bin`` files. Default is False.

    Returns
    -------
    list of dict
        ``{"path": str, "iteration": int}`` entries sorted by iteration.
    """
    from nema_quant.readers import UnsupportedFormatError, detect_format

    iter_pattern = re.compile(pattern, re.IGNORECASE)
    folder_path = Path(folder_path)
    results: List[Dict[str, Any]] = []
    for entry in sorted(folder_path.iterdir()):
        match = iter_pattern.search(entry.name)
        if not match:
            continue
        lower = entry.name.lower()
        if entry.is_file() and lower.endswith(".img"):
            if entry.with_suffix(".hdr").exists() or entry.with_suffix(".HDR").exists():
                continue  # counted through its .hdr
        try:
            fmt = detect_format(entry)
        except (UnsupportedFormatError, FileNotFoundError):
            continue
        if fmt == "raw" and not include_raw:
            logging.debug(" Skipping RAW file without --raw-shape: %s", entry.name)
            continue
        results.append({"path": str(entry), "iteration": int(match.group(1))})

    seen: Dict[int, str] = {}
    for item in results:
        if item["iteration"] in seen:
            logging.warning(
                " Iteration %d matches more than one input (%s, %s)",
                item["iteration"],
                Path(seen[item["iteration"]]).name,
                Path(item["path"]).name,
            )
        seen[item["iteration"]] = item["path"]
    return sorted(results, key=lambda x: x["iteration"])


def process_single_iteration(
    iteration_info: Dict[str, Any], cfg, args: argparse.Namespace
) -> Tuple[Optional[Any], Optional[Any], Optional[Any], Optional[str]]:
    """Process a single iteration image and return results based on standard."""
    iteration_num = iteration_info["iteration"]
    file_path = Path(iteration_info["path"])
    _log_kv("Processing file", file_path.name)

    try:
        image_data, affine = load_volume(file_path, args, load_nii_image)

        image_dims, voxel_spacing = get_image_properties(
            image_data, affine, args.spacing
        )

        phantom = NemaPhantom(cfg, image_dims, voxel_spacing)

        if args.standard == "NU_4_2008":
            logging.info("Running NU_4_2008 analysis path")
            crc_results, spillover_results, uniformity_results = (
                calculate_nema_metrics_nu4_2008(
                    image_data,
                    phantom,
                    cfg,
                    save_visualizations=args.save_visualizations,
                    visualizations_dir=args.visualizations_dir,
                )
            )
            return crc_results, spillover_results, uniformity_results, None
        else:
            results, lung_results = calculate_nema_metrics(
                image_data,
                phantom,
                cfg,
                save_visualizations=args.save_visualizations,
                visualizations_dir=args.visualizations_dir,
                protocol=args.standard,
            )

            values = list(lung_results.values())
            average = float(np.mean(values)) if values else 0.0
            if args.standard != "DEDICATED_IQ":
                _log_kv("Average of Accuracy Corrections", f"{average:.3f}%")

            return results, lung_results, None, None

    except Exception as e:
        error_msg = f" Failed to process iteration {iteration_num}: {e}"
        logging.error(error_msg)
        if args.verbose:
            import traceback

            logging.error(traceback.format_exc())
        return None, None, None, error_msg


def run_analysis(args: argparse.Namespace) -> int:
    """Run the NEMA analysis with the provided arguments"""
    try:
        numeric_level = getattr(logging, args.log_level.upper(), logging.INFO)
        setup_logging(numeric_level, args.output)
        _log_section("Run")
        _log_kv("Tool", "ChameleonIQ for Multiple Iterations")
        _log_kv("Input folder", args.input_path)
        _log_kv("Output file", args.output)
        _log_kv("Config file", args.config)
        _log_kv("NEMA standard", args.standard)

        try:
            cfg = load_configuration(args.config, args.standard)

            _log_section("Initialize")
            _log_kv("Number of ROIs defined", len(cfg.PHANTHOM.ROI_DEFINITIONS_MM))
            _log_kv("Background offsets", len(cfg.ROIS.BACKGROUND_OFFSET_YX))

        except Exception as e:
            logging.error(f"Failed to load configuration: {e}")
            if args.verbose:
                import traceback

                logging.error(traceback.format_exc())
            print(f"ERROR: Failed to load configuration: {e}")
            return 1

        input_path = Path(args.input_path)

        if not input_path.exists():
            error_msg = f" Input folder does not exist: {args.input_path}"
            logging.error(error_msg)
            print(f"ERROR: {error_msg}")
            return 1

        pattern = cfg.FILE.USER_PATTERN
        _log_kv("File pattern", pattern)
        nii_iterations = get_image_iterations(
            input_path,
            pattern,
            include_raw=getattr(args, "raw_shape", None) is not None,
        )

        if not nii_iterations:
            error_msg = f" No supported image files found matching pattern '{pattern}' in {input_path}"
            logging.error(error_msg)
            print(f"ERROR: {error_msg}")
            return 1

        _log_kv("Number of image files found", len(nii_iterations))

        all_results = []
        all_lung_results: Dict[int, Dict[int, float]] = {}
        all_crc_results: Dict[int, Any] = {}
        all_spillover_results: Dict[int, Any] = {}
        all_uniformity_results: Dict[int, Any] = {}
        failed_iterations: List[Tuple[int, str]] = []

        total_iterations = len(nii_iterations)
        for _i, iteration_info in enumerate(nii_iterations, 1):
            iteration_num = iteration_info["iteration"]

            _log_section(f"Processing Iteration {iteration_num}/{total_iterations}")

            result1, result2, result3, error = process_single_iteration(
                iteration_info, cfg, args
            )

            if args.standard == "NU_4_2008":
                # Handle NU_4_2008 results
                crc_results, spillover_results, uniformity_results = (
                    result1,
                    result2,
                    result3,
                )
                if error is None and crc_results is not None:
                    all_crc_results[iteration_num] = [
                        {"diameter_mm": diameter, **metrics}
                        for diameter, metrics in crc_results.items()
                    ]
                    all_spillover_results[iteration_num] = spillover_results
                    all_uniformity_results[iteration_num] = uniformity_results
                    logging.info(
                        f" Iteration {iteration_num}: NU_4_2008 analysis stored"
                    )
                else:
                    failed_iterations.append((iteration_num, error or "Unknown error"))
            else:
                # Handle NU_2_2018 results (default)
                results, lung_results = result1, result2
                metrics = calculate_weighted_cbr_from(results)
                _cbrs = [float(x) for x in metrics["CBRs"]] if metrics["CBRs"] else []
                logging.debug(f"With the diameters {metrics['diameters']}")
                logging.debug(f"With the CBRs {_cbrs}")
                _log_kv("Weighted CBR", f"{metrics['weighted_CBR']:.3f}")

                if error is None and results is not None and lung_results is not None:
                    for result in results:
                        all_results.append(
                            {
                                "diameter_mm": result["diameter_mm"],
                                "percentaje_constrast_QH": result[
                                    "percentaje_constrast_QH"
                                ],
                                "background_variability_N": result[
                                    "background_variability_N"
                                ],
                                "avg_hot_counts_CH": result["avg_hot_counts_CH"],
                                "avg_bkg_counts_CB": result["avg_bkg_counts_CB"],
                                "bkg_std_dev_SD": result["bkg_std_dev_SD"],
                                "iteration": iteration_num,
                                "weighted_CBR": metrics["weighted_CBR"],
                                "weighted_FOM": metrics["weighted_FOM"],
                                "37_CBR": _cbrs[0] if len(_cbrs) > 0 else 0.0,
                                "28_CBR": _cbrs[1] if len(_cbrs) > 1 else 0.0,
                                "22_CBR": _cbrs[2] if len(_cbrs) > 2 else 0.0,
                                "17_CBR": _cbrs[3] if len(_cbrs) > 3 else 0.0,
                                "13_CBR": _cbrs[4] if len(_cbrs) > 4 else 0.0,
                                "10_CBR": _cbrs[5] if len(_cbrs) > 5 else 0.0,
                            }
                        )
                    all_lung_results[iteration_num] = lung_results
                else:
                    failed_iterations.append((iteration_num, error or "Unknown error"))

        successful_iterations = (
            len(all_results)
            if args.standard == "NU_2_2018" or args.standard == "DEDICATED_IQ"
            else len(all_crc_results)
        )
        failed_count = len(failed_iterations)

        if args.standard in ("NU_2_2018", "DEDICATED_IQ"):
            iteration_metrics = {}
            for result in all_results:
                iter_num = result["iteration"]
                if iter_num not in iteration_metrics:
                    iteration_metrics[iter_num] = {
                        "weighted_CBR": result["weighted_CBR"],
                        "weighted_FOM": result["weighted_FOM"],
                    }

            best_cbr_iter_num, best_cbr_metrics = max(
                iteration_metrics.items(), key=lambda x: x[1]["weighted_CBR"]
            )
            best_fom_iter_num, best_fom_metrics = max(
                iteration_metrics.items(), key=lambda x: x[1]["weighted_FOM"]
            )

            _log_section("Data Summary")

            _log_kv("Iteration with highest weighted CBR", best_cbr_iter_num)
            _log_kv(
                "Processing complete",
                f"{successful_iterations // 6} successful, {failed_count // 6} failed",
            )

            if failed_iterations:
                _log_section("Failed iterations")
                for iteration_num, error in failed_iterations:
                    _log_kv(f"  Iteration {iteration_num}", error)

            if successful_iterations == 0:
                error_msg = "No iterations were processed successfully"
                logging.error(error_msg)
                print(f"ERROR: {error_msg}")
                return 1

            from collections import defaultdict

            results_by_iteration = defaultdict(list)
            for result in all_results:
                results_by_iteration[result["iteration"]].append(result)

            for iteration_num in sorted(results_by_iteration.keys()):
                sphere_results = results_by_iteration[iteration_num]
                lung_results = all_lung_results[iteration_num]

                contrasts = [r["percentaje_constrast_QH"] for r in sphere_results]
                background = [r["background_variability_N"] for r in sphere_results]
                avg_contrast = np.mean(contrasts) if contrasts else 0.0
                avg_background = np.mean(background) if background else 0.0

                lung_values = list(lung_results.values())
                avg_lung = float(np.mean(lung_values)) if lung_values else 0.0
                if args.standard == "DEDICATED_IQ":
                    _log_kv(
                        f"  Iteration {iteration_num}",
                        f"avg contrast: {avg_contrast:.1f}%, avg background varibility: {avg_background:.1f}%",
                    )
                else:
                    _log_kv(
                        f"  Iteration {iteration_num}",
                        f"avg contrast: {avg_contrast:.1f}%, avg background varibility: {avg_background:.1f}% ,avg lung: {avg_lung:.1f}%",
                    )

        else:
            _log_section("Data Summary")
            _log_kv(
                "NU_4_2008 Analysis Iterations", f"{len(all_crc_results)} successful"
            )

            if failed_iterations:
                logging.warning("Failed iterations:")
                for iteration_num, error in failed_iterations:
                    logging.warning(f"  Iteration {iteration_num}: {error}")

            if len(all_crc_results) == 0:
                error_msg = "No iterations were processed successfully"
                logging.error(error_msg)
                print(f"ERROR: {error_msg}")
                return 1

        _log_section("Plot Summary")
        try:
            output_path = Path(args.output)
            png_dir = output_path.parent / "png"
            png_dir.mkdir(parents=True, exist_ok=True)
            csv_dir = output_path.parent / "csv"
            csv_dir.mkdir(parents=True, exist_ok=True)

            if args.standard == "NU_4_2008":
                logging.info("Generating NU_4_2008 iteration analysis plots...")
                try:
                    crc_plot = generate_crc_convergence_plot_nu4_iter(
                        all_crc_results, png_dir, cfg
                    )
                    spillover_plot = generate_spillover_convergence_plot_nu4_iter(
                        all_spillover_results, png_dir, cfg
                    )
                    uniformity_plot = generate_uniformity_convergence_plot_nu4_iter(
                        all_uniformity_results, png_dir, cfg
                    )
                    logging.info("NU_4_2008 iteration plots generated successfully")
                except Exception as e:
                    logging.error(f"Failed to generate NU_4_2008 plots: {e}")
                    crc_plot = None
                    spillover_plot = None
                    uniformity_plot = None
                    if args.verbose:
                        import traceback

                        logging.error(traceback.format_exc())
            else:
                generate_plots(all_results, png_dir, cfg)
                generate_pc_vs_bg_plot(all_results, png_dir, cfg)
                if args.standard == "NU_2_2018":
                    generate_boxplot_with_mean_std(all_lung_results, png_dir, cfg)
                generate_wcbr_convergence_plot(all_results, png_dir, cfg)
                generate_cbr_convergence_plot(all_results, png_dir, cfg)
        except Exception as e:
            logging.error(f"Failed to generate plots: {e}")
            if args.verbose:
                import traceback

                logging.error(traceback.format_exc())
            print(f"WARNING: Failed to generate plots: {e}")

        _log_kv("Plots saved to", png_dir)
        try:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            if args.standard == "NU_4_2008":
                logging.info("Saving NU_4_2008 iteration results...")
                try:
                    # Save text results
                    save_results_to_txt_nu4_iter(
                        all_crc_results,
                        all_spillover_results,
                        all_uniformity_results,
                        output_path,
                        cfg,
                        input_path,
                        (cfg.ROIS.SPACING, cfg.ROIS.SPACING, cfg.ROIS.SPACING),
                    )
                    logging.info("NU_4_2008 text results saved successfully")

                    # Generate PDF report
                    pdf_output_path = output_path.with_suffix(".pdf")
                    logging.info(f"Generating NU_4_2008 PDF report: {pdf_output_path}")

                    crc_plot_path = None
                    spillover_plot_path = None
                    uniformity_plot_path = None

                    if "crc_plot" in locals() and crc_plot:
                        crc_plot_path = png_dir / "crc_convergence_nu4_iter.jpg"
                    if "spillover_plot" in locals() and spillover_plot:
                        spillover_plot_path = (
                            png_dir / "spillover_convergence_nu4_iter.jpg"
                        )
                    if "uniformity_plot" in locals() and uniformity_plot:
                        uniformity_plot_path = (
                            png_dir / "uniformity_convergence_nu4_iter.jpg"
                        )

                    generate_reportlab_report_nu4_iter(
                        all_crc_results,
                        all_spillover_results,
                        all_uniformity_results,
                        pdf_output_path,
                        cfg,
                        input_path,
                        (cfg.ROIS.SPACING, cfg.ROIS.SPACING, cfg.ROIS.SPACING),
                        crc_plot_path,
                        spillover_plot_path,
                        uniformity_plot_path,
                    )
                    logging.info("NU_4_2008 PDF report saved successfully")
                except Exception as e:
                    logging.error(f"Failed to save NU_4_2008 results: {e}")
                    if args.verbose:
                        import traceback

                        logging.error(traceback.format_exc())
                    print(f"WARNING: Failed to save NU_4_2008 results: {e}")
            else:
                plot_path = output_path.parent / "png" / "analysis_plot_iterations.jpg"
                rois_loc_path = output_path.parent / "png" / "rois_location.png"
                pc_vs_bg_path = output_path.parent / "png" / "bg_vs_pc_plot.jpg"
                boxplot_path = (
                    output_path.parent / "png" / "lung_boxplot_iterations.jpg"
                )
                wcbr_conv_path = (
                    output_path.parent / "png" / "weighted_cbr_convergence_analysis.jpg"
                )
                cbr_conv_path = (
                    output_path.parent / "png" / "cbr_convergence_analysis.jpg"
                )

                save_results_to_txt(
                    all_results,
                    all_lung_results,
                    output_path,
                    cfg,
                    input_path,
                    (cfg.ROIS.SPACING, cfg.ROIS.SPACING, cfg.ROIS.SPACING),
                    args.standard,
                )
                logging.debug("Text results saved successfully")

                try:
                    pdf_output_path = output_path.with_suffix(".pdf")
                    _log_kv("Generating PDF report", pdf_output_path)
                    generate_reportlab_report(
                        all_results,
                        all_lung_results,
                        pdf_output_path,
                        cfg,
                        input_path,
                        (cfg.ROIS.SPACING, cfg.ROIS.SPACING, cfg.ROIS.SPACING),
                        plot_path,
                        pc_vs_bg_path,
                        rois_loc_path,
                        boxplot_path,
                        cbr_conv_path,
                        wcbr_conv_path,
                        args.standard,
                    )
                    logging.debug("PDF report saved successfully")
                except Exception as e:
                    logging.error(f"Failed to generate PDF report: {e}")
                    if args.verbose:
                        import traceback

                        logging.error(traceback.format_exc())
                    print(f"WARNING: Failed to generate PDF report: {e}")

        except Exception as e:
            logging.error(f"Failed to save results: {e}")
            if args.verbose:
                import traceback

                logging.error(traceback.format_exc())
            print(f"ERROR: Failed to save results: {e}")
            return 1

        return 0

    except KeyboardInterrupt:
        logging.info("Analysis interrupted by user")
        print("\nINFO: Analysis interrupted by user")
        return 130
    except FileNotFoundError as e:
        logging.error(f"File not found: {e}")
        print(f"ERROR: File not found: {e}")
        return 2
    except PermissionError as e:
        logging.error(f"Permission denied: {e}")
        print(f"ERROR: Permission denied: {e}")
        return 13
    except MemoryError as e:
        logging.error(f"Out of memory: {e}")
        print(
            "ERROR: Out of memory. Try processing fewer iterations or reducing image size."
        )
        return 3
    except ValueError as e:
        logging.error(f"Invalid value: {e}")
        print(f"ERROR: Invalid value: {e}")
        return 4
    except Exception as e:
        logging.error("Unexpected error:")
        logging.exception(e)
        return 1


def main(cli_args: Optional[List[str]] = None) -> int:
    """Main entry point for the CLI."""
    parser = create_parser()
    args = parser.parse_args(cli_args)
    fill_default_output(args, "input_path")
    return run_analysis(args)


if __name__ == "__main__":
    sys.exit(main())
