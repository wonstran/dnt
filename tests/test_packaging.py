import importlib.metadata
import tomllib
from pathlib import Path

import dnt

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]


def test_version_consistent():
    assert dnt.__version__ == PROJECT["version"] == "0.3.5"
    assert importlib.metadata.version("dnt") == dnt.__version__


def test_metadata_constraints():
    assert PROJECT["requires-python"] == ">=3.11,<3.13"  # boxmot 16.0.11 needs Python < 3.13
    deps = PROJECT["dependencies"]
    assert "boxmot==16.0.11" in deps
    assert "ultralytics>=8.4.14,<9" in deps
    assert not any(d.startswith(("opencv-contrib-python", "faiss", "torchaudio", "thop")) for d in deps)
    assert PROJECT["license"] == "MIT"


def test_trt_extra_matches_what_engines_need():
    from dnt.detect.yolo._engine import MIN_ULTRALYTICS

    extra = PROJECT["optional-dependencies"]["trt"]
    assert f"ultralytics>={MIN_ULTRALYTICS},<9" in extra
    # RT-DETR in FP16 is wrong with 10.16. There are no packages for macOS.
    assert "tensorrt-cu12==10.12.0.36; sys_platform != 'darwin'" in extra


def test_requirements_install_tensorrt():
    assert (ROOT / "requirements.txt").read_text().split() == ["-e", ".[dev,trt]"]
