"""Every reader that starts at, or jumps to, a frame gets that frame, also from an MPEG-TS file."""

import cv2
import numpy as np
import pandas as pd
import pytest
from fake_ultralytics import FakeModel, _Boxes, _Result
from numbered_video import DATA, FRAMES, SECOND_KEYFRAME, number_in

from dnt._video import FrameSeeker
from dnt.detect.yolo import detector as det_mod
from dnt.detect.yolo import segmentor as seg_mod
from dnt.label import labeler as lab
from dnt.refine.crops import FrameReader
from dnt.track import ByteTrackConfig, Tracker

STARTS = [0, 1, 10, SECOND_KEYFRAME, SECOND_KEYFRAME + 1, 50]
JUMPS = [50, 10, 0, SECOND_KEYFRAME, 1, 11, 79, 2]


@pytest.fixture(params=["ts", "mp4"])
def video(request):
    return str(DATA / f"numbered.{request.param}")


def test_the_ts_file_shows_the_problem():
    cap = cv2.VideoCapture(str(DATA / "numbered.ts"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if number_in(cap.read()[1]) == 0:
        pytest.skip("this OpenCV seeks correctly, so the other tests here prove nothing about FrameSeeker")


def test_seek_reaches_every_frame_from_a_new_capture(video):
    for frame in range(FRAMES):
        cap = cv2.VideoCapture(video)
        FrameSeeker(video).seek(cap, frame)
        assert int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == frame
        assert number_in(cap.read()[1]) == frame


def test_seek_reaches_every_frame_from_anywhere(video):
    cap, seeker = cv2.VideoCapture(video), FrameSeeker(video)
    for frame in np.random.default_rng(0).permutation(FRAMES):
        seeker.seek(cap, frame)
        assert [number_in(cap.read()[1]) for _ in range(min(2, FRAMES - frame))] == [frame, frame + 1][: FRAMES - frame]


def test_seek_past_the_end_reads_nothing(video):
    cap = cv2.VideoCapture(video)
    FrameSeeker(video).seek(cap, FRAMES + 50)
    cap.read()  # OpenCV goes to the end; what matters is that this returns at once and does not raise


def test_starting_at_the_first_frame_does_not_seek_or_reopen(video, monkeypatch):
    cap = cv2.VideoCapture(video)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: pytest.fail("opened the video again"))
    FrameSeeker(video).seek(cap, 0)
    assert number_in(cap.read()[1]) == 0


# --- the readers ---


def _numbers_as_boxes(images):
    return [np.array([[n, 0, n + 5, 5, 0.9, 2]], np.float32) for n in map(number_in, images)]


class NumberModel(FakeModel):
    """Detects one box whose x is the number the frame shows."""

    def predict(self, source=None, **kwargs):
        n = number_in(source)
        return [_Result(_Boxes([(n, 0, n + 5, 5)], [0.9], [2]))]


@pytest.fixture
def detector(monkeypatch):
    monkeypatch.setattr(det_mod, "YOLO", NumberModel)
    d = det_mod.Detector(model="yolo26n", device="cpu")
    monkeypatch.setattr(d, "_ensure_predictor", object)
    monkeypatch.setattr(d, "_predict_arrays", lambda predictor, im0s, path: _numbers_as_boxes(im0s))
    return d


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("start", STARTS)
def test_detect(detector, video, fast, start):
    detector.fast = fast
    df = detector.detect(video, start_frame=start, verbose=False)
    assert list(df["frame"]) == list(df["x"]) == list(range(start, FRAMES))


def test_detect_frames(detector, video):
    df = detector.detect_frames(video, JUMPS, verbose=False)
    assert list(df["frame"]) == list(df["x"]) == JUMPS


@pytest.fixture
def segmentor(monkeypatch):
    monkeypatch.setattr(seg_mod, "YOLO", FakeModel)
    s = seg_mod.Segmentor(model="yolo26n-seg", device="cpu")

    class Predictor:
        def preprocess(self, images):
            return images

        inference = preprocess

        def postprocess(self, preds, im, images):
            return images

    monkeypatch.setattr(s, "_ensure_predictor", Predictor)
    monkeypatch.setattr(s, "_result_to_dict", lambda image, frame: {"frame": frame, "shows": number_in(image)})
    monkeypatch.setattr(s, "_predict", lambda image: [image])
    return s


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("start", STARTS)
def test_segment(segmentor, video, fast, start):
    segmentor.fast = fast
    results = segmentor.segment(video, start_frame=start, verbose=False)
    assert [(r["frame"], r["shows"]) for r in results] == [(i, i) for i in range(start, FRAMES)]


def test_segment_frames(segmentor, video):
    results = segmentor.segment_frames(video, JUMPS, verbose=False)
    assert [(r["frame"], r["shows"]) for r in results] == [(i, i) for i in JUMPS]


@pytest.mark.parametrize("frame", STARTS)
def test_segment_crop(segmentor, video, frame, monkeypatch):
    seen = []
    monkeypatch.setattr(segmentor, "_predict", lambda image: seen.append(number_in(image)) or [])
    segmentor.segment_crop(video, frame, [0, 0, 64, 64])
    assert seen == [frame]


@pytest.mark.parametrize("start", STARTS)
def test_track(video, start, monkeypatch, tmp_path):
    seen = []

    class Recorder:
        def update(self, dets, frame):
            seen.append((int(dets[0][0]), number_in(frame)))
            return np.empty((0, 7))

    monkeypatch.setattr(Tracker, "_build_boxmot_tracker", staticmethod(lambda *a, **k: Recorder()))
    det_file = tmp_path / "n_iou.txt"
    pd.DataFrame([[i, -1, i, 0, 5, 5, 0.9, 2] for i in range(start, FRAMES)]).to_csv(det_file, index=False, header=False)
    Tracker(config=ByteTrackConfig(), device="cpu").track(str(det_file), "", video, verbose=False)
    assert seen == [(i, i) for i in range(start, FRAMES)]


def _shown(path):
    cap, numbers = cv2.VideoCapture(str(path)), []
    while (frame := cap.read())[0]:
        numbers.append(number_in(frame[1]))
    return numbers


@pytest.mark.parametrize("start", STARTS)
def test_labeler_clip(video, start, tmp_path):
    out = tmp_path / "clip.mp4"
    lab.Labeler(method="opencv").clip(video, str(out), start_frame=start, end_frame=60)
    assert _shown(out) == list(range(start, 61))


@pytest.mark.parametrize("start", STARTS)
def test_labeler_draw(video, start, tmp_path):
    out = tmp_path / "drawn.mp4"
    draws = pd.DataFrame([], columns=["frame", "type", "coords", "color", "size", "thick", "desc"])
    lab.Labeler(method="opencv").draw(video, str(out), draws=draws, start_frame=start, end_frame=60, verbose=False)
    assert _shown(out) == list(range(start, 61))


def test_labeler_export_frames(video, tmp_path):
    lab.Labeler.export_frames(video, JUMPS, str(tmp_path))
    assert {int(p.stem): number_in(cv2.imread(str(p))) for p in tmp_path.glob("*.jpg")} == {i: i for i in JUMPS}


def test_labeler_export_track_frames(video, tmp_path):
    tracks = pd.DataFrame([[i, 1, 0, 0, 5, 5, 0.9, 2, -1, -1] for i in JUMPS])
    lab.Labeler.export_track_frames(video, tracks, str(tmp_path), bbox=False)
    shown = {int(float(p.stem.split("_")[1])): number_in(cv2.imread(str(p))) for p in tmp_path.glob("*.jpg")}
    assert shown == {i: i for i in JUMPS}


def test_refine_frame_reader(video):
    with FrameReader(video) as reader:
        for frame in JUMPS:
            assert [(i, number_in(image)) for i, image in reader.frames([frame])] == [(frame, frame)]


def test_timestamps(video):
    timestamp = pytest.importorskip("dnt.detect.timestamp")
    extractor = object.__new__(timestamp.TimestampExtractor)  # no OCR model
    extractor.extract_timestamp = lambda image, gray=False: f"frame {number_in(image)}"
    assert [extractor.extract_timestamp_video(video, i) for i in JUMPS] == [f"frame {i}" for i in JUMPS]
    assert extractor.extract_timestamp_video_auto(video) == ("frame 0", 0)
