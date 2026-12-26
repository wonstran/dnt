"""TensorRT engine files: what they were exported for, and what they need to run."""

import warnings
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np
import torch
from ultralytics import __version__ as ULTRALYTICS_VERSION
from ultralytics.utils import ASSETS
from ultralytics.utils.checks import check_version

#: The first version that pads a batch that is not full; before, a static engine rejects it.
MIN_ULTRALYTICS = "8.4.168"

#: RT-DETR in FP16 is right with TensorRT 10.12 and wrong with 10.16; between them is not tested.
UNTESTED_FP16_RTDETR = "10.13"


class EngineInfo(NamedTuple):
    """The settings an engine was exported with. They cannot be changed afterwards."""

    #: Frames per forward pass; for a dynamic engine, the most it takes.
    batch: int
    #: Longest side of the input image in pixels.
    imgsz: int
    #: Whether it runs in FP16.
    half: bool
    #: Whether it takes other image sizes and batches than those above.
    dynamic: bool
    #: Whether the model is an RT-DETR; its output is read differently from YOLO's.
    rtdetr: bool


def is_engine(path: str | Path) -> bool:
    """Return whether `path` names a TensorRT engine."""
    return Path(path).suffix.lower() == ".engine"


def require_tensorrt() -> None:
    """Raise ImportError unless TensorRT and a recent enough Ultralytics are installed."""
    if find_spec("tensorrt") is None:
        msg = 'TensorRT engines need the tensorrt package: pip install "dnt[trt]"'
        raise ImportError(msg)
    if not check_version(ULTRALYTICS_VERSION, f">={MIN_ULTRALYTICS}"):
        msg = (
            f"TensorRT engines need ultralytics>={MIN_ULTRALYTICS}, but {ULTRALYTICS_VERSION} is "
            'installed: pip install -U "dnt[trt]"'
        )
        raise ImportError(msg)


def require_cuda(device: str) -> None:
    """Raise ValueError unless the resolved `device` is a CUDA GPU."""
    if not device.startswith("cuda"):
        msg = f"TensorRT needs CUDA, but the device is {device!r}."
        raise ValueError(msg)


def tensorrt_version() -> str:
    """Return the version of the installed TensorRT."""
    import tensorrt  # deferred: optional

    return tensorrt.__version__


def fp16_rtdetr_works() -> bool:
    """Return whether RT-DETR is known to be right in FP16 with the installed TensorRT."""
    return not check_version(tensorrt_version(), f">={UNTESTED_FP16_RTDETR}")


def warn_fp16_rtdetr(engine: EngineInfo) -> None:
    """Warn about an RT-DETR engine in FP16 with a TensorRT version that may give wrong boxes.

    The engine then runs without an error, but finds few of the objects or none. Only the
    TensorRT version matters: engines built from one ONNX file are right with 10.12 and wrong
    with 10.16. `Detector.export_engine()` checks its engines; those made otherwise are not.
    """
    if engine.rtdetr and engine.half and not fp16_rtdetr_works():
        msg = (
            f"RT-DETR engines in FP16 can give wrong boxes with TensorRT {tensorrt_version()}. "
            "Compare the result with the .pt weights, or use Detector.export_engine(), which "
            "checks the engine."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=3)


def read_engine_info(path: str | Path) -> EngineInfo:
    """Read the settings that Ultralytics stores in the engines it exports."""
    # deferred: older Ultralytics versions, which require_tensorrt() rejects, do not have it
    from ultralytics.nn.backends.base import BaseBackend

    if not Path(path).is_file():
        msg = f"No such engine: {path}. Detector.export_engine() makes one from .pt weights."
        raise FileNotFoundError(msg)
    meta = BaseBackend.read_metadata(path)
    if not meta:
        msg = f"{path} has no Ultralytics metadata. Export it with Detector.export_engine()."
        raise ValueError(msg)
    args = meta["args"]
    return EngineInfo(
        batch=int(meta["batch"]),
        imgsz=max(meta["imgsz"]),
        half=args.get("quantize") == 16,
        dynamic=bool(args.get("dynamic")),
        rtdetr="RTDETR" in meta["head"],
    )


def engine_runs(path: str | Path, device: str) -> bool:
    """Return whether the installed TensorRT can run this engine on `device`.

    It cannot if the engine was built for another GPU model, TensorRT version or operating system.
    """
    import tensorrt  # deferred: optional

    with open(path, "rb") as file:
        file.seek(4 + int.from_bytes(file.read(4), "little"))  # skip Ultralytics' metadata
        plan = file.read()
    with torch.cuda.device(device):
        runtime = tensorrt.Runtime(tensorrt.Logger(tensorrt.Logger.INTERNAL_ERROR))
        return runtime.deserialize_cuda_engine(plan) is not None


def compare_boxes(
    weights: Callable[[np.ndarray], Any], engine: Callable[[np.ndarray], Any]
) -> tuple[int, int]:
    """Compare what two models find in the photos that come with Ultralytics.

    Both take a BGR image and return Ultralytics `Boxes`. Returns how many of the boxes that
    `weights` finds with a confidence of 0.5 or more `engine` finds too, and how many there are.
    """
    photos = [cv2.imread(str(ASSETS / name)) for name in ("bus.jpg", "zidane.jpg")]
    photos += [cv2.flip(photo, 1) for photo in photos]
    same = total = 0
    for photo in photos:
        found = _rows(engine(photo))
        for box in _rows(weights(photo)):
            if box[4] < 0.5:
                continue
            total += 1
            close = (found[:, 5] == box[5]) & (np.abs(found[:, 4] - box[4]) <= 0.1)
            same += bool((close & (_iou(box, found) >= 0.8)).any())
    return same, total


def _rows(boxes: Any) -> np.ndarray:
    """Return `(N, 6)` rows `x1, y1, x2, y2, conf, class`."""
    columns = (boxes.xyxy, boxes.conf, boxes.cls)
    return np.column_stack([column.cpu().numpy() for column in columns])


def _iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    sides = np.minimum(box[2:4], others[:, 2:4]) - np.maximum(box[:2], others[:, :2])
    overlap = np.clip(sides, 0, None).prod(axis=1)
    areas = (others[:, 2:4] - others[:, :2]).prod(axis=1)
    return overlap / ((box[2:4] - box[:2]).prod() + areas - overlap)
