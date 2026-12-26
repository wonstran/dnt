"""TensorRT engines in Detector: checks at load time and export_engine()."""

import json
import os
import shutil
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from fake_ultralytics import FakeModel, _Boxes, _Result

from dnt import _device
from dnt.detect.yolo import _engine
from dnt.detect.yolo import detector as det_mod


class FakeYOLO(FakeModel):
    """Also exports: writes an engine file next to the weights, as Ultralytics does."""

    exports: list = []  # noqa: RUF012
    engine_box = FakeModel.BOX  # what an exported engine finds
    conf = 0.876

    def predict(self, source=None, **kwargs):
        box = self.engine_box if self.path.endswith(".engine") else self.BOX
        return [_Result(_Boxes([box], [self.conf], [2]))]

    def export(self, **kwargs):
        self.exports.append((self.path, kwargs))
        out = Path(self.path).with_suffix(".engine")
        out.with_suffix(".onnx").write_bytes(b"onnx")
        write_engine(out, batch=kwargs["batch"], imgsz=kwargs["imgsz"])
        return str(out)


class FakeRTDETR(FakeYOLO):
    pass


def write_engine(path, batch=8, imgsz=640, head="Detect", quantize=16, dynamic=False):
    """Write a file with the metadata header of an Ultralytics .engine export, and no engine."""
    size = [imgsz, imgsz] if isinstance(imgsz, int) else imgsz
    meta = {"task": "detect", "head": head, "batch": batch, "imgsz": size,
            "args": {"batch": batch, "quantize": quantize, "dynamic": dynamic}}
    header = json.dumps(meta).encode()
    Path(path).write_bytes(len(header).to_bytes(4, "little") + header + b"\x00engine")
    return str(path)


@pytest.fixture
def gpu(monkeypatch):
    """A host with CUDA and TensorRT, and fake models."""
    monkeypatch.setattr(det_mod, "YOLO", FakeYOLO)
    monkeypatch.setattr(det_mod, "RTDETR", FakeRTDETR)
    monkeypatch.setattr(FakeYOLO, "exports", [])
    monkeypatch.setattr(_device, "_available", lambda b: b in ("cuda", "cpu"))
    monkeypatch.setattr(_engine, "find_spec", lambda name: object())
    monkeypatch.setattr(_engine, "ULTRALYTICS_VERSION", _engine.MIN_ULTRALYTICS)
    monkeypatch.setattr(_engine, "tensorrt_version", lambda: "10.12.0.36", raising=False)
    monkeypatch.setattr(det_mod, "engine_runs", lambda path, device: True)


@pytest.fixture
def weights(tmp_path):
    path = tmp_path / "best.pt"
    path.write_bytes(b"weights")
    return path


# --- loading an engine ---


def test_engine_sets_batch_imgsz_and_half(gpu, tmp_path):
    d = det_mod.Detector(weights=write_engine(tmp_path / "a.engine", batch=4, imgsz=960))
    assert (d.batch, d.imgsz, d.half) == (4, 960, True)


def test_fp32_engine_sets_half_false(gpu, tmp_path):
    d = det_mod.Detector(weights=write_engine(tmp_path / "a.engine", quantize=None), half=True)
    assert d.half is False


def test_non_square_engine_uses_longest_side(gpu, tmp_path):
    assert det_mod.Detector(weights=write_engine(tmp_path / "a.engine", imgsz=[384, 960])).imgsz == 960


@pytest.mark.parametrize(("head", "cls"), [("RTDETRDecoder", FakeRTDETR), ("Detect", FakeYOLO)])
@pytest.mark.parametrize("model", ["yolo26x", "rtdetr-x"])
def test_engine_family_comes_from_its_metadata(gpu, tmp_path, head, cls, model):
    d = det_mod.Detector(model=model, weights=write_engine(tmp_path / "best.engine", head=head, quantize=None))
    assert type(d.model) is cls


@pytest.mark.parametrize("version", ["10.13.0.35", "10.16.1.11"])
def test_fp16_rtdetr_engine_warns_with_newer_tensorrt(gpu, tmp_path, monkeypatch, version):
    monkeypatch.setattr(_engine, "tensorrt_version", lambda: version)
    with pytest.warns(RuntimeWarning, match=rf"RT-DETR.*FP16.*{version}"):
        det_mod.Detector(weights=write_engine(tmp_path / "a.engine", head="RTDETRDecoder"))


@pytest.mark.parametrize(("version", "head", "quantize"), [
    ("10.12.0.36", "RTDETRDecoder", 16), ("10.16.1.11", "RTDETRDecoder", None), ("10.16.1.11", "Detect", 16),
])
def test_other_engines_load_without_a_warning(gpu, tmp_path, monkeypatch, version, head, quantize):
    monkeypatch.setattr(_engine, "tensorrt_version", lambda: version)
    engine = write_engine(tmp_path / "a.engine", head=head, quantize=quantize)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        det_mod.Detector(weights=engine)


def test_batch_larger_than_engine_raises(gpu, tmp_path):
    engine = write_engine(tmp_path / "a.engine", batch=8)
    with pytest.raises(ValueError, match=r"batch=16.*at most 8"):
        det_mod.Detector(weights=engine, batch=16)
    with pytest.raises(ValueError, match=r"batch=16.*at most 8"):
        det_mod.Detector(weights=engine).detect_fast("no_such_file.mp4", batch=16)


def test_smaller_batch_is_kept(gpu, tmp_path):
    assert det_mod.Detector(weights=write_engine(tmp_path / "a.engine", batch=8), batch=2).batch == 2


def test_other_imgsz_raises_for_static_engine(gpu, tmp_path):
    with pytest.raises(ValueError, match=r"imgsz=640.*960"):
        det_mod.Detector(weights=write_engine(tmp_path / "a.engine", imgsz=960), imgsz=640)


def test_other_imgsz_allowed_for_dynamic_engine(gpu, tmp_path):
    engine = write_engine(tmp_path / "a.engine", dynamic=True)
    assert det_mod.Detector(weights=engine, imgsz=960).imgsz == 960


def test_engine_on_cpu_raises(gpu, tmp_path):
    with pytest.raises(ValueError, match="needs CUDA"):
        det_mod.Detector(weights=write_engine(tmp_path / "a.engine"), device="cpu")


def test_engine_with_embed_raises(gpu, tmp_path):
    with pytest.raises(ValueError, match="embed"):
        det_mod.Detector(weights=write_engine(tmp_path / "a.engine"), embed=[10])


def test_missing_engine_raises(gpu, tmp_path):
    with pytest.raises(FileNotFoundError, match=r"nope\.engine"):
        det_mod.Detector(weights=str(tmp_path / "nope.engine"))


def test_engine_without_metadata_raises(gpu, tmp_path):
    (tmp_path / "raw.engine").write_bytes(b"\x00" * 64)
    with pytest.raises(ValueError, match="no Ultralytics metadata"):
        det_mod.Detector(weights=str(tmp_path / "raw.engine"))


def test_missing_tensorrt_names_the_extra(gpu, tmp_path, monkeypatch):
    monkeypatch.setattr(_engine, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"dnt\[trt\]"):
        det_mod.Detector(weights=write_engine(tmp_path / "a.engine"))


def test_old_ultralytics_raises(gpu, tmp_path, monkeypatch):
    """Before 8.4.168 a static engine fails on a batch that is not full."""
    monkeypatch.setattr(_engine, "ULTRALYTICS_VERSION", "8.4.167")
    with pytest.raises(ImportError, match=r"8\.4\.168"):
        det_mod.Detector(weights=write_engine(tmp_path / "a.engine"))


def test_pt_weights_need_no_tensorrt(gpu, weights, monkeypatch):
    monkeypatch.setattr(_engine, "find_spec", lambda name: None)
    d = det_mod.Detector(weights=str(weights))
    assert (d.batch, d.imgsz) == (8, 640)


# --- export_engine() ---


def test_export_names_the_settings_and_leaves_nothing_else(gpu, weights):
    out = det_mod.Detector(weights=str(weights)).export_engine(batch=4, imgsz=960)
    assert out == str(weights.with_name("best-fp16-960-b4.engine"))
    assert sorted(p.name for p in weights.parent.iterdir()) == ["best-fp16-960-b4.engine", "best.pt"]


def test_export_defaults_to_the_detectors_settings(gpu, weights):
    d = det_mod.Detector(weights=str(weights), batch=2, imgsz=320, device="cuda:0")
    d.export_engine()
    _, kwargs = FakeYOLO.exports[0]
    assert (kwargs["batch"], kwargs["imgsz"], kwargs["device"]) == (2, 320, "cuda:0")
    assert (kwargs["format"], kwargs["quantize"], kwargs["dynamic"]) == ("engine", 16, False)


def test_export_fp32_dynamic(gpu, weights):
    out = det_mod.Detector(weights=str(weights)).export_engine(half=False, dynamic=True)
    assert Path(out).name == "best-fp32-640-b8-dynamic.engine"
    assert FakeYOLO.exports[0][1]["quantize"] is None


@pytest.mark.parametrize(("version", "precision"), [("10.12.0.36", "fp16"), ("10.16.1.11", "fp32")])
def test_export_rtdetr_defaults_to_fp16_if_tensorrt_can(gpu, weights, monkeypatch, version, precision):
    monkeypatch.setattr(_engine, "tensorrt_version", lambda: version)
    out = det_mod.Detector(model="rtdetr-x", weights=str(weights.rename(weights.with_name("rtdetr-a.pt")))).export_engine()
    assert Path(out).name == f"rtdetr-a-{precision}-640-b8.engine"


def test_export_yolo_defaults_to_fp16_with_any_tensorrt(gpu, weights, monkeypatch):
    monkeypatch.setattr(_engine, "tensorrt_version", lambda: "10.16.1.11")
    assert Path(det_mod.Detector(weights=str(weights)).export_engine()).name == "best-fp16-640-b8.engine"


def test_export_rtdetr_in_either_precision_on_request(gpu, weights, monkeypatch):
    monkeypatch.setattr(_engine, "tensorrt_version", lambda: "10.16.1.11")
    d = det_mod.Detector(model="rtdetr-x", weights=str(weights.rename(weights.with_name("rtdetr-a.pt"))))
    assert type(d.model) is FakeRTDETR
    assert Path(d.export_engine(half=False)).name == "rtdetr-a-fp32-640-b8.engine"
    assert Path(d.export_engine(half=True)).name == "rtdetr-a-fp16-640-b8.engine"


def test_export_discards_an_engine_with_other_boxes(gpu, weights, monkeypatch):
    monkeypatch.setattr(FakeYOLO, "engine_box", (100.0, 100.0, 140.0, 150.0))
    with pytest.raises(RuntimeError, match=r"0 of 4 .*half=False"):
        det_mod.Detector(weights=str(weights)).export_engine()
    assert [p.name for p in weights.parent.iterdir()] == ["best.pt"]


def test_export_keeps_an_engine_with_nearly_the_same_boxes(gpu, weights, monkeypatch):
    monkeypatch.setattr(FakeYOLO, "engine_box", (11.0, 20.0, 51.0, 70.0))
    assert Path(det_mod.Detector(weights=str(weights)).export_engine()).exists()


def test_export_warns_if_the_weights_find_nothing_to_compare(gpu, weights, monkeypatch):
    monkeypatch.setattr(FakeYOLO, "conf", 0.2)
    with pytest.warns(RuntimeWarning, match="could not be checked"):
        assert Path(det_mod.Detector(weights=str(weights)).export_engine()).exists()


def test_exported_engine_loads(gpu, weights):
    out = det_mod.Detector(weights=str(weights)).export_engine(batch=4)
    assert det_mod.Detector(weights=out).batch == 4


def test_export_reuses_an_existing_engine(gpu, weights):
    d = det_mod.Detector(weights=str(weights))
    assert d.export_engine() == d.export_engine()
    assert len(FakeYOLO.exports) == 1


def test_export_rebuilds_on_request(gpu, weights):
    d = det_mod.Detector(weights=str(weights))
    d.export_engine()
    d.export_engine(is_overwrite=True)
    assert len(FakeYOLO.exports) == 2


def test_export_rebuilds_when_the_weights_are_newer(gpu, weights):
    d = det_mod.Detector(weights=str(weights))
    built = os.stat(d.export_engine()).st_mtime
    os.utime(weights, (built + 10, built + 10))
    d.export_engine()
    assert len(FakeYOLO.exports) == 2


def test_export_rebuilds_an_engine_of_another_gpu_or_tensorrt(gpu, weights, monkeypatch):
    d = det_mod.Detector(weights=str(weights))
    engine = d.export_engine()
    asked = []
    monkeypatch.setattr(det_mod, "engine_runs", lambda *args: asked.append(args))
    d.export_engine()
    assert asked == [(Path(engine), "cuda")]
    assert len(FakeYOLO.exports) == 2


def test_failed_export_leaves_no_files(gpu, weights, monkeypatch):
    def fail(self, **kwargs):
        Path(self.path).with_suffix(".onnx").write_bytes(b"onnx")
        raise RuntimeError("no memory")

    monkeypatch.setattr(FakeYOLO, "export", fail)
    with pytest.raises(RuntimeError, match="no memory"):
        det_mod.Detector(weights=str(weights)).export_engine()
    assert [p.name for p in weights.parent.iterdir()] == ["best.pt"]


@pytest.mark.parametrize(("kwargs", "match"), [({"batch": 0}, "batch"), ({"imgsz": 650}, "multiple of 32")])
def test_export_rejects_bad_settings(gpu, weights, kwargs, match):
    with pytest.raises(ValueError, match=match):
        det_mod.Detector(weights=str(weights)).export_engine(**kwargs)


def test_export_on_cpu_raises(gpu, weights):
    with pytest.raises(ValueError, match="needs CUDA"):
        det_mod.Detector(weights=str(weights), device="cpu").export_engine()


def test_export_from_an_engine_raises(gpu, tmp_path):
    d = det_mod.Detector(weights=write_engine(tmp_path / "a.engine"))
    with pytest.raises(ValueError, match="already"):
        d.export_engine()


def test_export_without_tensorrt_raises(gpu, weights, monkeypatch):
    d = det_mod.Detector(weights=str(weights))
    monkeypatch.setattr(_engine, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"dnt\[trt\]"):
        d.export_engine()


# --- device="tensorrt" ---


def test_tensorrt_device_builds_the_engine_and_uses_it(gpu, weights):
    d = det_mod.Detector(weights=str(weights), device="tensorrt")
    engine = weights.with_name("best-fp16-640-b8.engine")
    assert engine.exists()
    assert d.model.path == str(engine)
    assert (d.device, d.batch, d.imgsz, d.half) == ("cuda", 8, 640, True)


def test_tensorrt_device_uses_an_existing_engine(gpu, weights):
    det_mod.Detector(weights=str(weights), device="tensorrt")
    det_mod.Detector(weights=str(weights), device="tensorrt")
    assert len(FakeYOLO.exports) == 1


def test_tensorrt_device_exports_the_requested_settings(gpu, weights):
    d = det_mod.Detector(weights=str(weights), device="TensorRT:1", batch=2, imgsz=320)
    _, kwargs = FakeYOLO.exports[0]
    assert (kwargs["batch"], kwargs["imgsz"], kwargs["device"]) == (2, 320, "cuda:1")
    assert (d.device, d.batch, d.imgsz) == ("cuda:1", 2, 320)


def test_tensorrt_device_keeps_the_model_family(gpu, weights):
    rtdetr = weights.rename(weights.with_name("rtdetr-a.pt"))
    det_mod.Detector(model="rtdetr-x", weights=str(rtdetr), device="tensorrt")
    assert (rtdetr.with_name("rtdetr-a-fp16-640-b8.engine")).exists()


def test_tensorrt_device_loads_a_given_engine(gpu, tmp_path):
    d = det_mod.Detector(weights=write_engine(tmp_path / "a.engine", batch=4), device="tensorrt")
    assert (d.device, d.batch) == ("cuda", 4)
    assert FakeYOLO.exports == []


def test_no_device_still_means_auto(gpu, weights):
    assert det_mod.Detector(weights=str(weights), device=None).device == "cuda"


def test_tensorrt_device_without_cuda_raises(gpu, weights, monkeypatch):
    """It must not fall back to the CPU, as "cuda" does."""
    monkeypatch.setattr(_device, "_available", lambda b: b == "cpu")
    with pytest.raises(ValueError, match="needs CUDA"):
        det_mod.Detector(weights=str(weights), device="tensorrt")


def test_tensorrt_device_without_tensorrt_raises(gpu, weights, monkeypatch):
    monkeypatch.setattr(_engine, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"dnt\[trt\]"):
        det_mod.Detector(weights=str(weights), device="tensorrt")


@pytest.mark.parametrize(("kwargs", "match"), [
    ({"embed": [10]}, "embed"), ({"class_names": ["no such class"]}, "class name"), ({"batch": 0}, "batch"),
])
def test_tensorrt_device_rejects_bad_settings_before_it_builds(gpu, weights, kwargs, match):
    with pytest.raises(ValueError, match=match):
        det_mod.Detector(weights=str(weights), device="tensorrt", **kwargs)
    assert FakeYOLO.exports == []


# --- a real engine ---


@pytest.fixture
def bus_video(tmp_path):
    """Five different frames with real objects: a photo that moves to the left."""
    from ultralytics.utils import ASSETS

    photo = cv2.resize(cv2.imread(str(ASSETS / "bus.jpg")), (480, 640))
    path = tmp_path / "bus.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (480, 640))
    for i in range(5):
        writer.write(np.roll(photo, -12 * i, axis=1))
    writer.release()
    return str(path)


@pytest.mark.model
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize(("model", "conf", "half"), [
    ("yolo26n", 0.6, None), ("rtdetr-x", 0.8, None), ("rtdetr-x", 0.8, True),
])
def test_real_engine_matches_pytorch(bus_video, tmp_path, monkeypatch, model, conf, half):
    pytest.importorskip("tensorrt")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "false")
    weights = tmp_path / f"{model}.pt"
    shutil.copyfile(det_mod.Detector(model=model).model.ckpt_path, weights)
    pt = det_mod.Detector(model=model, weights=str(weights), half=True, batch=2, conf=conf)
    try:
        path = pt.export_engine(half=half)
    except RuntimeError as exc:  # RT-DETR in FP16 depends on the TensorRT version
        assert half and "not usable" in str(exc)
        pytest.skip(str(exc))
    assert _engine.engine_runs(path, "cuda")
    if half is None:  # device="tensorrt" finds this engine; it must not build another one
        monkeypatch.setattr(type(pt.model), "export", None)
        engine = det_mod.Detector(model=model, weights=str(weights), device="tensorrt", batch=2, conf=conf)
        assert engine._weights_path == Path(path)
    else:
        engine = det_mod.Detector(weights=path, conf=conf)

    def detect(d, **kwargs):  # five frames, batch 2: the last batch is not full
        return d.detect(bus_video, verbose=False, **kwargs)

    expected, found = _by_position(detect(pt)), _by_position(detect(engine))
    assert set(expected["frame"]) == {0, 1, 2, 3, 4}
    assert list(found["class"]) == list(expected["class"])
    assert (found[["x", "y", "w", "h"]] - expected[["x", "y", "w", "h"]]).abs().max().max() <= 3
    assert (found["conf"] - expected["conf"]).abs().max() <= 0.03

    # The engine reuses its output memory: the next batch must not overwrite this one's boxes.
    predictor = engine._ensure_predictor()
    one_by_one = engine._run_batched(
        bus_video, lambda: lambda im0s: engine._predict_arrays(predictor, im0s, bus_video), batch=2, verbose=False
    )
    pd.testing.assert_frame_equal(detect(engine), one_by_one)


def _by_position(df):
    return df.sort_values(["frame", "class", "x", "y"]).reset_index(drop=True)
