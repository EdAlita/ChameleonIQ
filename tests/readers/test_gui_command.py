"""GUI command assembly for the new input format options (offscreen Qt)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PyQt5")

from PyQt5.QtWidgets import QApplication  # noqa: E402

from GUI.chameleon_iq import COMMANDS, CommandLauncher  # noqa: E402


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance


def _launcher(app, command: str) -> CommandLauncher:
    win = CommandLauncher()
    win.command_box.setCurrentText(command)
    win.build_form(command)
    return win


def test_reader_options_present_for_image_tools():
    for command in ("Single Quant", "Quant Iterations"):
        names = {a["name"] for a in COMMANDS[command]["args"]}
        assert {"--frame", "--spacing", "--raw-shape", "--raw-dtype"} <= names
    assert {a["name"]: a["type"] for a in COMMANDS["Quant Iterations"]["args"]}[
        "input_path"
    ] == "folder"


def test_defaults_add_no_reader_flags(app):
    win = _launcher(app, "Single Quant")
    win.widgets["input_image"].setText("/data/dicom_series")
    win.widgets["--output"].setText("/out/r.txt")
    win.widgets["--config"].setText("/cfg.yaml")
    cmd = win.build_command()
    assert cmd[0] == "chameleoniq_quant" and cmd[-1] == "/data/dicom_series"
    for flag in (
        "--frame",
        "--spacing",
        "--raw-shape",
        "--raw-dtype",
        "--raw-byteorder",
        "--raw-offset",
    ):
        assert flag not in cmd


def test_raw_options_are_split_into_values(app):
    win = _launcher(app, "Single Quant")
    win.widgets["input_image"].setText("/data/vol.raw")
    win.widgets["--output"].setText("/out/r.txt")
    win.widgets["--config"].setText("/cfg.yaml")
    win.widgets["--raw-shape"].setText("47 128 128")
    win.widgets["--spacing"].setText("2.0, 2.0, 3.27")
    win.widgets["--raw-dtype"].setCurrentText("float32")
    win.widgets["--raw-byteorder"].setCurrentText("big")
    win.widgets["--frame"].setText("2")
    cmd = win.build_command()

    def after(flag, n):
        i = cmd.index(flag)
        return cmd[i + 1 : i + 1 + n]

    assert after("--raw-shape", 3) == ["47", "128", "128"]
    assert after("--spacing", 3) == ["2.0", "2.0", "3.27"]
    assert after("--raw-dtype", 1) == ["float32"]
    assert after("--raw-byteorder", 1) == ["big"]
    assert after("--frame", 1) == ["2"]

    from nema_quant.cli import create_parser

    args = create_parser().parse_args(cmd[1:])
    assert args.raw_shape == [47, 128, 128] and args.spacing == [2.0, 2.0, 3.27]
