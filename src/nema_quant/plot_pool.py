"""
Parallel plot generation for the CLI.

Plots are independent of each other, so they are rendered in worker processes
while the main process keeps computing metrics. Images are shared with the
workers through memory-mapped ``.npy`` files instead of being pickled per task.

Author: Edwing Ulin-Briseno
Date: 2026-10-29
"""

import logging
import multiprocessing
import os
import shutil
import tempfile
import threading
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt
import yacs.config

JOBS_ENV_VAR = "CHAMELEONIQ_JOBS"
MAX_DEFAULT_JOBS = 4

# Worker-side cache of memory-mapped images, keyed by file path
_worker_images: Dict[str, npt.NDArray[Any]] = {}


def default_jobs() -> int:
    """Number of plot workers from ``CHAMELEONIQ_JOBS`` or the CPU count."""
    env_value = os.environ.get(JOBS_ENV_VAR)
    if env_value:
        return max(1, int(env_value))
    return max(1, min(MAX_DEFAULT_JOBS, os.cpu_count() or 1))


def apply_plot_style(plt_style: str, rcparams: List[Any]) -> None:
    """Apply the configured matplotlib style, as every plot expects it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use(plt_style)
    plt.rcParams.update(dict(rcparams))
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


def _run_plot(
    func: Callable[..., Any], image_path: Optional[str], kwargs: Dict[str, Any]
) -> None:
    if image_path is not None:
        image = _worker_images.get(image_path)
        if image is None:
            # Copy-on-write so a plot that modifies its input cannot touch the file
            image = np.load(image_path, mmap_mode="c")
            _worker_images[image_path] = image
        kwargs["image"] = image
    func(**kwargs)


class PlotPool:
    """Run plot functions in worker processes, or in-process when ``jobs`` is 1.

    In-process mode defers every plot until :meth:`wait`, so plots still run
    after the analysis, in submission order.
    """

    def __init__(self, jobs: int, cfg: yacs.config.CfgNode) -> None:
        self._style = (cfg.STYLE.PLT_STYLE, list(cfg.STYLE.RCPARAMS))
        self._executor: Optional[ProcessPoolExecutor] = None
        self._tmp_dir: Optional[Path] = None
        self._image_files: Dict[int, Tuple[npt.NDArray[Any], str]] = {}
        self._futures: List[Future[None]] = []
        self._deferred: List[Tuple[Callable[..., Any], Dict[str, Any]]] = []
        self._warm_up: Optional[threading.Thread] = None

        if jobs > 1:
            # spawn/forkserver avoid forking a process that already runs
            # SimpleITK/BLAS threads, and behave the same on every platform
            methods = multiprocessing.get_all_start_methods()
            method = "forkserver" if "forkserver" in methods else "spawn"
            mp_context = multiprocessing.get_context(method)
            if method == "forkserver":
                # Import the plotting stack once in the server, not per worker
                mp_context.set_forkserver_preload([f"{__package__}.reporting"])
            self._executor = ProcessPoolExecutor(
                max_workers=jobs,
                mp_context=mp_context,
                initializer=apply_plot_style,
                initargs=self._style,
            )
            self._tmp_dir = Path(tempfile.mkdtemp(prefix="chameleoniq_plots_"))
            # Starting the first worker blocks until the plotting stack is
            # imported; do it in the background while the caller loads data
            self._warm_up = threading.Thread(
                target=self._executor.submit, args=(int,), daemon=True
            )
            self._warm_up.start()

    def submit(
        self,
        func: Callable[..., Any],
        image: Optional[npt.NDArray[Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Schedule ``func(**kwargs)``, passing ``image`` as ``image=`` if given."""
        if self._executor is None:
            if image is not None:
                kwargs["image"] = image
            self._deferred.append((func, kwargs))
            return

        image_path = self._share_image(image) if image is not None else None
        self._futures.append(self._executor.submit(_run_plot, func, image_path, kwargs))

    def wait(self) -> None:
        """Block until every plot is written; re-raises the first failure."""
        if self._deferred:
            apply_plot_style(*self._style)
            deferred, self._deferred = self._deferred, []
            for func, kwargs in deferred:
                func(**kwargs)

        futures, self._futures = self._futures, []
        for future in futures:
            future.result()

    def close(self) -> None:
        """Stop the workers and remove the shared image files."""
        if self._warm_up is not None:
            self._warm_up.join()
            self._warm_up = None
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        if self._tmp_dir is not None:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None
        self._image_files.clear()

    def _share_image(self, image: npt.NDArray[Any]) -> str:
        # Keep a reference to the array so its id() cannot be reused
        entry = self._image_files.get(id(image))
        if entry is None:
            assert self._tmp_dir is not None
            path = str(self._tmp_dir / f"image_{len(self._image_files)}.npy")
            np.save(path, np.ascontiguousarray(image))
            entry = (image, path)
            self._image_files[id(image)] = entry
        return entry[1]
