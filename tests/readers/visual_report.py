"""
Visual end-to-end check of every input format.

Converts one reference NIfTI into each supported format, reloads every copy
through ``nema_quant.readers.load_image`` and (optionally) runs the full
``chameleoniq_quant`` analysis on it, then writes a self-contained HTML report
with slices, difference maps, geometry checks and NEMA metrics side by side.

Run from the repo root::

    .venv/bin/python -m tests.readers.visual_report
    .venv/bin/python -m tests.readers.visual_report --reference my.nii --skip-quant

The exit code is 0 only if every check passes, so it can gate a push.
Converted files go to a temporary folder and are deleted afterwards unless
``--keep-files`` is given. Nothing here is collected by pytest.
"""

from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import html
import io
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402
import SimpleITK as sitk  # noqa: E402

from nema_quant.io import load_nii_image  # noqa: E402
from nema_quant.readers import load_image  # noqa: E402

from .synth import write_analyze, write_dicom_series, write_ecat  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = (
    REPO / "data" / "EARL_TORSO_CTstudy.2400s.DOI.EQZ.att_yes.frame02.subs05.nii"
)
DEFAULT_CONFIG = REPO / "src" / "config" / "nema_phantom_config.yaml"
DEFAULT_OUT = REPO / "reports" / "input_format_validation.html"

# Categorical slots in fixed order (one per format, never cycled).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
MARKERS = ["o", "s", "D", "^", "v", "P"]
INT16_MAX = 32000.0

Array = npt.NDArray[Any]


@dataclass
class Variant:
    key: str
    label: str
    note: str
    path: Path
    options: Dict[str, Any]
    expected: Array  # what load_image should return
    tol: float  # max |delta| allowed (0 = bit-exact)
    geometry: str  # "full" (affine must match) or "spacing" (format stores no origin)
    cli_args: Optional[List[str]] = None  # None = no quant run
    quant_tol: float = 1e-9
    extra_check: Optional[Callable[[], Tuple[bool, str]]] = None
    result: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Building the copies
# --------------------------------------------------------------------------- #
def build_variants(ref_path: Path, work: Path) -> Tuple[List[Variant], Dict[str, Any]]:
    img = sitk.ReadImage(str(ref_path))
    ref = sitk.GetArrayFromImage(img).astype(np.float32)
    spacing = tuple(float(v) for v in img.GetSpacing())
    origin = tuple(float(v) for v in img.GetOrigin())
    direction = tuple(float(v) for v in img.GetDirection())
    nz, ny, nx = ref.shape
    shape_args = ["--raw-shape", str(nz), str(ny), str(nx)]
    spacing_args = ["--spacing", *[repr(s) for s in spacing]]
    vmax = float(np.abs(ref).max()) or 1.0
    variants: List[Variant] = []

    variants.append(
        Variant(
            "nifti",
            "NIfTI (original file)",
            "load_image() against the legacy load_nii_image() on the untouched file.",
            ref_path,
            {},
            load_nii_image(ref_path)[0],
            0.0,
            "full",
            cli_args=[],
        )
    )

    gz = work / "copy.nii.gz"
    sitk.WriteImage(img, str(gz))
    variants.append(
        Variant(
            "nifti_gz",
            "NIfTI compressed (.nii.gz)",
            "Re-saved with SimpleITK.",
            gz,
            {},
            ref,
            0.0,
            "full",
        )
    )

    raw = work / "copy.raw"
    ref.astype("<f4").tofile(raw)
    variants.append(
        Variant(
            "raw",
            "RAW float32 (.raw)",
            "Little-endian float32, described with --raw-shape/--raw-dtype/--spacing.",
            raw,
            {"shape": ref.shape, "dtype": "float32", "spacing": spacing},
            ref,
            0.0,
            "spacing",
            cli_args=[*shape_args, "--raw-dtype", "float32", *spacing_args],
        )
    )

    raw_scale = vmax / INT16_MAX
    stored = np.rint(ref / raw_scale)
    bin_path = work / "copy_be_int16.bin"
    with open(bin_path, "wb") as fh:
        fh.write(b"\xab" * 1024)  # fake vendor header
        fh.write(stored.astype(">i2").tobytes())
    variants.append(
        Variant(
            "raw_i16",
            "RAW int16 big-endian + 1 KiB header (.bin)",
            "Exercises --raw-byteorder big and --raw-offset 1024. RAW has no scale, "
            "so the stored integers are compared.",
            bin_path,
            {
                "shape": ref.shape,
                "dtype": "int16",
                "byteorder": "big",
                "offset": 1024,
                "spacing": spacing,
            },
            stored.astype(np.float32),
            0.0,
            "spacing",
        )
    )

    # Analyze needs a RAS affine; the reference geometry is LPS.
    lps = np.eye(4)
    lps[:3, :3] = np.reshape(direction, (3, 3)) * np.asarray(spacing)
    lps[:3, 3] = origin
    hdr = write_analyze(work / "copy.img", ref, np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps)
    variants.append(
        Variant(
            "analyze",
            "Analyze 7.5 (.hdr + .img)",
            "Analyze 7.5 stores voxel size only. Orientation/origin come from "
            "nibabel's default (radiological), so only spacing is compared.",
            hdr.with_suffix(".hdr"),
            {},
            ref,
            0.0,
            "spacing",
            cli_args=[],
        )
    )

    slopes = [max(float(np.abs(s).max()), 1e-6) / INT16_MAX for s in ref]
    rng = np.random.default_rng(0)
    order = list(rng.permutation(nz))
    dcm = work / "dicom_series"
    write_dicom_series(
        dcm,
        ref,
        spacing=spacing,
        origin=origin,
        direction=direction,
        slopes=slopes,
        intercept=0.0,
        file_order=order,
    )
    variants.append(
        Variant(
            "dicom",
            "DICOM series (folder)",
            f"{nz} single-slice int16 files with shuffled names and a different "
            "RescaleSlope per slice: ordering must come from ImagePositionPatient.",
            dcm,
            {},
            ref,
            max(slopes) / 2 + 1e-6,
            "full",
            cli_args=[],
            quant_tol=0.05,
        )
    )

    zc = nz // 2
    single_dir = work / "dicom_single"
    single = write_dicom_series(
        single_dir,
        ref[zc : zc + 1],
        spacing=spacing,
        origin=tuple(
            o + n * spacing[2] * zc
            for o, n in zip(origin, np.reshape(direction, (3, 3))[:, 2])
        ),
        direction=direction,
        slopes=[slopes[zc]],
        intercept=0.0,
        extension=".dcm",
    )[0]
    variants.append(
        Variant(
            "dicom_single",
            "DICOM single file (.dcm)",
            f"Slice {zc} as one file, opened by file path instead of folder.",
            single,
            {},
            ref[zc : zc + 1],
            slopes[zc] / 2 + 1e-6,
            "full",
        )
    )

    ecat_scale = vmax / INT16_MAX
    decoy = ref * 0.25
    ecat_path = work / "copy.v"
    write_ecat(
        ecat_path,
        [decoy, ref],
        scale_factors=[ecat_scale, ecat_scale],
        pixel_size_cm=tuple(s / 10 for s in spacing),
    )

    def ecat_frame0() -> Tuple[bool, str]:
        f0, m0 = load_image(ecat_path, frame=0)
        d = float(np.abs(f0 - decoy).max())
        ok = d <= ecat_scale / 2 + 1e-6 and m0.frame_index == 0
        return ok, f"frame 0 (decoy = 0.25 x image) max |delta| {d:.3g}"

    variants.append(
        Variant(
            "ecat",
            "ECAT7 dynamic, frame 1 (.v)",
            "Two int16 frames; frame 0 is a decoy at 25% intensity, so loading the "
            "wrong frame is obvious. Read with --frame 1.",
            ecat_path,
            {"frame": 1},
            ref,
            ecat_scale / 2 + 1e-6,
            "spacing",
            cli_args=["--frame", "1"],
            quant_tol=0.05,
            extra_check=ecat_frame0,
        )
    )

    info = {
        "shape": ref.shape,
        "spacing": spacing,
        "origin": origin,
        "direction": direction,
        "affine": lps,
        "image": ref,
    }
    return variants, info


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def world_com(image: Array, affine: Array) -> Array:
    """Centre of mass of the hottest voxels, in world millimetres."""
    mask = image > 0.5 * image.max()
    zyx = np.argwhere(mask).mean(axis=0)
    world: Array = (affine @ np.array([zyx[2], zyx[1], zyx[0], 1.0]))[:3]
    return world


def check_variant(v: Variant, info: Dict[str, Any], fault: bool = False) -> None:
    checks: List[Tuple[str, bool, str]] = []
    t0 = time.perf_counter()
    try:
        image, meta = load_image(v.path, **v.options)
        if fault and v.key == "dicom":  # simulate a reader that mirrors x
            image = np.ascontiguousarray(image[:, :, ::-1])
    except Exception as exc:  # report, don't crash the whole run
        v.result = {"checks": [("Loads", False, f"{type(exc).__name__}: {exc}")]}
        return
    seconds = time.perf_counter() - t0
    checks.append(("Loads", True, f"{seconds:.2f} s, detected as '{meta.format}'"))

    ok = image.shape == v.expected.shape
    checks.append(("Shape (z, y, x)", ok, f"{image.shape} vs {v.expected.shape}"))
    checks.append(("dtype", image.dtype == np.float32, str(image.dtype)))

    delta = image.astype(np.float64) - v.expected if ok else None
    if delta is not None:
        dmax = float(np.abs(delta).max())
        tol_txt = "bit-exact" if v.tol == 0 else f"tol {v.tol:.3g} (int16 step / 2)"
        checks.append(
            ("Voxel values", dmax <= v.tol, f"max |delta| {dmax:.3g}, {tol_txt}")
        )

    sp_ok = np.allclose(meta.spacing, info["spacing"], rtol=1e-5)
    checks.append(("Spacing (mm)", sp_ok, ", ".join(f"{s:.4f}" for s in meta.spacing)))

    if v.geometry == "full":
        if v.key == "dicom_single":
            ref_affine = info["affine"].copy()
            zc = info["shape"][0] // 2
            ref_affine[:3, 3] = ref_affine[:3, :3] @ [0, 0, zc] + ref_affine[:3, 3]
        else:
            ref_affine = info["affine"]
        aff_ok = np.allclose(meta.affine, ref_affine, atol=1e-3)
        checks.append(
            (
                "Affine / orientation",
                aff_ok,
                "matches reference" if aff_ok else f"got\n{np.round(meta.affine, 3)}",
            )
        )
        if ok and v.key != "dicom_single":
            com = world_com(image, meta.affine)
            ref_com = world_com(info["image"], info["affine"])
            dist = float(np.linalg.norm(com - ref_com))
            checks.append(
                (
                    "Phantom centre (world)",
                    dist < 0.5 * min(info["spacing"]),
                    f"({com[0]:.1f}, {com[1]:.1f}, {com[2]:.1f}) mm, off by {dist:.3f}",
                )
            )
    else:
        checks.append(
            ("Affine / orientation", True, "not stored by this format (info only)")
        )

    if v.extra_check is not None:
        ok2, msg = v.extra_check()
        checks.append(("Frame selection", ok2, msg))

    v.result = {"checks": checks, "image": image, "delta": delta, "meta": meta}


# --------------------------------------------------------------------------- #
# Quantification through the real CLI
# --------------------------------------------------------------------------- #
def read_csv(path: Path) -> Dict[str, List[float]]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {k: [float(r[k]) for r in rows] for k in rows[0]} if rows else {}


def run_quant(v: Variant, config: Path, work: Path) -> None:
    assert v.cli_args is not None
    out = work / f"quant_{v.key}"
    out.mkdir(exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "nema_quant",
        str(v.path),
        "-c",
        str(config),
        "-o",
        str(out / "report.txt"),
        "-j",
        "1",
        "--log_level",
        "WARNING",
        *v.cli_args,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
    v.result["quant_seconds"] = time.perf_counter() - t0
    v.result["quant_cmd"] = "chameleoniq_quant " + " ".join(
        c if " " not in c else f'"{c}"' for c in cmd[4:]
    )
    if proc.returncode != 0:
        v.result["quant_error"] = (proc.stdout + proc.stderr)[-2000:]
        return
    v.result["quant"] = read_csv(out / "csv" / "analysis_results.csv")
    lung = out / "csv" / "lung_results.csv"
    if lung.exists():
        v.result["lung"] = read_csv(lung)


QUANT_COLUMNS = [
    ("percentaje_constrast_QH", "Contrast Q_H (%)"),
    ("background_variability_N", "Background variability N (%)"),
]


def compare_quant(variants: List[Variant]) -> None:
    base = variants[0].result.get("quant")
    for v in variants:
        if v.cli_args is None:
            continue
        if "quant_error" in v.result or base is None or "quant" not in v.result:
            v.result["quant_ok"] = False
            continue
        deltas = {}
        for col, _ in QUANT_COLUMNS:
            a, b = np.asarray(v.result["quant"][col]), np.asarray(base[col])
            deltas[col] = float(np.abs(a - b).max()) if a.shape == b.shape else np.inf
        lung_v, lung_b = v.result.get("lung"), variants[0].result.get("lung")
        if lung_v and lung_b:
            col = next(iter(lung_b))
            a, b = np.asarray(lung_v[col]), np.asarray(lung_b[col])
            deltas["lung"] = (
                float(np.abs(a - b).max()) if a.shape == b.shape else np.inf
            )
        v.result["quant_delta"] = deltas
        v.result["quant_ok"] = all(d <= v.quant_tol for d in deltas.values())


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def png(fig: Any) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


DIFF_RANGE = 0.01  # difference maps span +/- 1 % of the image maximum


def display_view(ref: Array) -> Dict[str, Any]:
    """Slice indices through the brightest sphere, a crop to the phantom and the
    grey window, shared by every figure so all formats look the same."""
    from scipy.ndimage import gaussian_filter

    smooth = gaussian_filter(ref.astype(np.float32), 2.0)
    z, y, x = np.unravel_index(int(np.argmax(smooth)), ref.shape)
    body = np.argwhere(smooth > 0.05 * smooth.max())
    lo = np.maximum(body.min(axis=0) - 8, 0)
    hi = np.minimum(body.max(axis=0) + 9, ref.shape)
    return {
        "idx": (int(z), int(y), int(x)),
        "crop": tuple(slice(int(a), int(b)) for a, b in zip(lo, hi)),
        "vmax": float(ref.max()),
    }


def views(vol: Array, view: Dict[str, Any]) -> List[Tuple[str, Array, str]]:
    """(title, 2D slice, imshow origin). Axial is shown as stored (row 0 at the
    top); coronal and sagittal put z upwards."""
    z, y, x = view["idx"]
    cz, cy, cx = view["crop"]
    if vol.shape[0] == 1:
        return [("Axial (single slice)", vol[0][cy, cx], "upper")]
    return [
        (f"Axial z={z}", vol[z][cy, cx], "upper"),
        (f"Coronal y={y}", vol[cz, y, cx], "lower"),
        (f"Sagittal x={x}", vol[cz, cy, x], "lower"),
    ]


def slice_figure(v: Variant, view: Dict[str, Any]) -> str:
    image, delta = v.result["image"], v.result["delta"]
    vmax = view["vmax"]
    if v.key == "raw_i16":  # stored integers; rescale only for display
        image = image * (vmax / float(np.abs(image).max()))
        if delta is not None:
            delta = delta * (vmax / float(np.abs(v.expected).max()))
    panels = views(image, view)
    rows = 2 if delta is not None else 1
    fig, axes = plt.subplots(
        rows, len(panels), figsize=(3.1 * len(panels), 3.0 * rows), squeeze=False
    )
    for c, (title, sl, org) in enumerate(panels):
        ax = axes[0][c]
        ax.imshow(sl, cmap="gray_r", vmin=0, vmax=vmax, origin=org)
        ax.set_title(title, fontsize=9)
        ax.set_axis_off()
    if delta is not None:
        rel = 100.0 * delta / vmax
        worst = float(np.abs(rel).max())
        label = "identical" if worst == 0 else f"max {worst:.2g} %"
        for c, (_, sl, org) in enumerate(views(rel, view)):
            ax = axes[1][c]
            im = ax.imshow(
                sl,
                cmap="RdBu_r",
                vmin=-100 * DIFF_RANGE,
                vmax=100 * DIFF_RANGE,
                origin=org,
            )
            ax.set_title("difference", fontsize=9)
            ax.set_axis_off()
        fig.colorbar(
            im,
            ax=axes[1].tolist(),
            shrink=0.8,
            label=f"difference, % of max\n({label})",
        )
    return png(fig)


def reference_figure(ref: Array, view: Dict[str, Any]) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(9.3, 3.0))
    for ax, (title, sl, org) in zip(axes, views(ref, view)):
        ax.imshow(sl, cmap="gray_r", vmin=0, vmax=view["vmax"], origin=org)
        ax.set_title(title, fontsize=9)
        ax.set_axis_off()
    return png(fig)


def quant_figure(variants: List[Variant]) -> Optional[str]:
    runs = [v for v in variants if "quant" in v.result]
    if not runs:
        return None
    base = runs[0].result["quant"]
    diam = base["diameter_mm"]
    fig, axes = plt.subplots(
        2, 2, figsize=(11, 7), gridspec_kw={"height_ratios": [3, 2]}
    )
    for c, (col, title) in enumerate(QUANT_COLUMNS):
        top, bottom = axes[0][c], axes[1][c]
        top.plot(
            diam, base[col], color="#8a8985", lw=6, alpha=0.35, label="NIfTI reference"
        )
        for i, v in enumerate(runs):
            q = v.result["quant"]
            top.plot(
                q["diameter_mm"],
                q[col],
                ls="none",
                marker=MARKERS[i],
                ms=8,
                mfc="none",
                mew=2,
                color=SERIES[i],
                label=v.label,
            )
            d = np.asarray(q[col]) - np.asarray(base[col])
            bottom.plot(
                np.asarray(q["diameter_mm"]) + (i - len(runs) / 2) * 0.35,
                d,
                ls="none",
                marker=MARKERS[i],
                ms=8,
                color=SERIES[i],
            )
        top.set_title(title, fontsize=10)
        top.set_xlabel("Sphere diameter (mm)")
        bottom.axhline(0, color="#8a8985", lw=1)
        tol = max(v.quant_tol for v in runs)
        bottom.axhspan(-tol, tol, color="#1baf7a", alpha=0.12, lw=0)
        bottom.set_ylim(-tol * 1.6, tol * 1.6)
        bottom.set_title("Difference from NIfTI (shaded = tolerance)", fontsize=10)
        bottom.set_xlabel("Sphere diameter (mm)")
        for ax in (top, bottom):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.25)
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return png(fig)


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
CSS = """
:root{--bg:#f9f9f7;--card:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e4e3de;
--good:#0a7f0a;--goodbg:#e3f4e3;--bad:#b42323;--badbg:#fbe5e5;--code:#f0efec}
@media (prefers-color-scheme:dark){:root{--bg:#0d0d0d;--card:#1a1a19;--ink:#f0efec;
--ink2:#c3c2b7;--line:#383835;--good:#5fd35f;--goodbg:#173017;--bad:#ff8a8a;
--badbg:#3a1717;--code:#262624}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:40px 0 12px}
h3{font-size:16px;margin:0}.muted{color:var(--ink2)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:16px;margin:12px 0}
.banner{padding:16px;border-radius:10px;font-weight:600;font-size:17px;margin:16px 0}
.banner.ok{background:var(--goodbg);color:var(--good)}
.banner.fail{background:var(--badbg);color:var(--bad)}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--ink2);font-weight:600}
.pill{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;font-weight:700}
.pass{background:var(--goodbg);color:var(--good)}.fail{background:var(--badbg);color:var(--bad)}
.skip{background:var(--code);color:var(--ink2)}
img{max-width:100%;height:auto;background:#fff;border-radius:6px;display:block;margin-top:10px}
code,pre{background:var(--code);border-radius:4px;font-size:12.5px}
code{padding:1px 4px}pre{padding:8px;overflow-x:auto;white-space:pre-wrap}
.head{display:flex;justify-content:space-between;gap:12px;align-items:baseline;flex-wrap:wrap}
.scroll{overflow-x:auto}
"""


def pill(ok: Optional[bool]) -> str:
    if ok is None:
        return '<span class="pill skip">n/a</span>'
    return (
        '<span class="pill pass">PASS</span>'
        if ok
        else '<span class="pill fail">FAIL</span>'
    )


def variant_ok(v: Variant) -> bool:
    ok = all(c[1] for c in v.result.get("checks", []))
    if v.cli_args is not None and "quant_ok" in v.result:
        ok = ok and v.result["quant_ok"]
    return ok


def render(
    variants: List[Variant], info: Dict[str, Any], ref_path: Path, quant_ran: bool
) -> str:
    ref = info["image"]
    view = display_view(ref)
    all_ok = all(variant_ok(v) for v in variants)
    e = html.escape

    summary_rows = []
    for v in variants:
        checks = v.result.get("checks", [])
        load_ok = all(c[1] for c in checks)
        q = None if v.cli_args is None or not quant_ran else v.result.get("quant_ok")
        summary_rows.append(
            f"<tr><td><a href='#{v.key}'>{e(v.label)}</a></td><td>{pill(load_ok)}</td>"
            f"<td>{pill(q)}</td><td>{pill(variant_ok(v))}</td></tr>"
        )

    cards = []
    for v in variants:
        rows = "".join(
            (
                f"<tr><td>{e(name)}</td><td>{pill(ok)}</td><td><pre>{e(msg)}</pre></td></tr>"
                if "\n" in msg
                else f"<tr><td>{e(name)}</td><td>{pill(ok)}</td><td>{e(msg)}</td></tr>"
            )
            for name, ok, msg in v.result.get("checks", [])
        )
        if "quant_delta" in v.result:
            d = v.result["quant_delta"]
            txt = ", ".join(f"{k.split('_')[-1]} {val:.3g}" for k, val in d.items())
            rows += (
                f"<tr><td>NEMA metrics vs NIfTI</td><td>{pill(v.result['quant_ok'])}</td>"
                f"<td>max |delta| {e(txt)} (tol {v.quant_tol:g}), "
                f"{v.result['quant_seconds']:.0f} s</td></tr>"
            )
        if "quant_error" in v.result:
            rows += (
                f"<tr><td>chameleoniq_quant</td><td>{pill(False)}</td>"
                f"<td><pre>{e(v.result['quant_error'])}</pre></td></tr>"
            )
        cmd = (
            f"<p class='muted'>CLI: <code>{e(v.result['quant_cmd'])}</code></p>"
            if "quant_cmd" in v.result
            else ""
        )
        fig = (
            f"<img alt='Slices and difference maps for {e(v.label)}' "
            f"src='data:image/png;base64,{slice_figure(v, view)}'>"
            if "image" in v.result
            else ""
        )
        cards.append(
            f"<section class='card' id='{v.key}'><div class='head'><h3>{e(v.label)}</h3>"
            f"{pill(variant_ok(v))}</div><p class='muted'>{e(v.note)}</p>"
            f"<div class='scroll'><table><tr><th>Check</th><th></th><th>Result</th></tr>"
            f"{rows}</table></div>{cmd}{fig}</section>"
        )

    qfig = quant_figure(variants) if quant_ran else None
    quant_html = (
        "<h2>NEMA analysis on every format</h2><div class='card'>"
        "<p class='muted'>Each copy was run through <code>chameleoniq_quant</code> with the "
        "same config. Lossless formats must match the NIfTI run exactly; int16 formats "
        "(DICOM, ECAT) may differ by rounding.</p>"
        f"<img alt='NEMA metrics per format' src='data:image/png;base64,{qfig}'></div>"
        if qfig
        else "<h2>NEMA analysis</h2><p class='muted'>Skipped (--skip-quant).</p>"
    )

    sp = ", ".join(f"{s:.4f}" for s in info["spacing"])
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Input Format Validation</title><style>{CSS}</style></head><body><main>
<h1>Input format validation</h1>
<p class="muted">Generated {dt.datetime.now():%Y-%m-%d %H:%M} from <code>{e(ref_path.name)}</code>
&middot; shape {info['shape']} &middot; spacing {sp} mm</p>
<div class="banner {'ok' if all_ok else 'fail'}">{'All checks passed' if all_ok else 'Some checks failed'}
 &mdash; {sum(variant_ok(v) for v in variants)} of {len(variants)} formats OK</div>
<div class="card scroll"><table><tr><th>Format</th><th>Load &amp; geometry</th>
<th>NEMA metrics</th><th>Overall</th></tr>{''.join(summary_rows)}</table></div>
<h2>Reference image</h2><div class="card"><p class="muted">Every slice below uses the
same window and orientation, centred on the brightest sphere, so a flipped or
shuffled axis would be visible at a glance. Difference maps show loaded minus expected
on a fixed &plusmn;1&nbsp;% scale: int16 rounding stays white, a real error saturates.</p>
<img alt="Reference slices" src="data:image/png;base64,{reference_figure(ref, view)}"></div>
{quant_html}
<h2>Per-format details</h2>{''.join(cards)}
</main></body></html>"""


# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    p.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    p.add_argument("--skip-quant", action="store_true", help="only load the files")
    p.add_argument("--jobs", type=int, default=4, help="parallel quant runs")
    p.add_argument("--keep-files", action="store_true", help="keep converted files")
    p.add_argument(
        "--inject-fault",
        action="store_true",
        help="mirror the loaded DICOM image to show what a failure looks like",
    )
    args = p.parse_args(argv)

    work = Path(tempfile.mkdtemp(prefix="chameleoniq_formats_"))
    try:
        print(f"Converting {args.reference.name} into every format in {work} ...")
        variants, info = build_variants(args.reference.resolve(), work)
        for v in variants:
            check_variant(v, info, args.inject_fault)
            status = "PASS" if all(c[1] for c in v.result["checks"]) else "FAIL"
            print(f"  load  {status}  {v.label}")
        if not args.skip_quant:
            todo = [v for v in variants if v.cli_args is not None]
            print(f"Running chameleoniq_quant on {len(todo)} formats ...")
            with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
                list(
                    pool.map(lambda v: run_quant(v, args.config.resolve(), work), todo)
                )
            compare_quant(variants)
            for v in todo:
                print(
                    f"  quant {'PASS' if v.result.get('quant_ok') else 'FAIL'}  {v.label}"
                )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            render(variants, info, args.reference, not args.skip_quant),
            encoding="utf-8",
        )
    finally:
        if args.keep_files:
            print(f"Converted files kept in {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)

    ok = all(variant_ok(v) for v in variants)
    print(f"{'ALL PASS' if ok else 'FAILURES'} - report: {args.output}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
