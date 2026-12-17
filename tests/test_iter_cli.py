"""--output / --config defaults for chameleoniq_quant_iter."""

from pathlib import Path
from unittest.mock import patch

import pytest

from nema_quant_iter.cli import create_parser, main


def test_iter_config_required_without_env(monkeypatch):
    monkeypatch.delenv("CHAMELEONIQ_CONFIG", raising=False)
    parser = create_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["iterations/", "--output", "out.txt"])

    args = parser.parse_args(["iterations/", "--config", "config.yaml"])
    assert args.output is None


def test_iter_config_default_from_env(monkeypatch):
    monkeypatch.setenv("CHAMELEONIQ_CONFIG", "mine.yaml")

    assert create_parser().parse_args(["iterations/"]).config == "mine.yaml"
    args = create_parser().parse_args(["iterations/", "-c", "other.yaml"])
    assert args.config == "other.yaml"


@patch("nema_quant_iter.cli.run_analysis", return_value=0)
def test_iter_main_only_input_path(mock_run, tmp_path, monkeypatch):
    """Quickstart: only the iterations folder (config from the env default)."""
    (tmp_path / "recon.v1").mkdir()  # dots in folder names are kept
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CHAMELEONIQ_CONFIG", "config.yaml")

    assert main(["recon.v1/"]) == 0

    args = mock_run.call_args.args[0]
    assert args.config == "config.yaml"
    expected = tmp_path / "recon.v1_results" / "recon.v1_results.txt"
    assert Path(args.output) == expected
