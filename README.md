# DNT: Dedection and Tracking

Python package for video-based traffic analysis: detection, tracking, labeling, and post-processing.
Surrogate safety measures (SSMs) can be generated using the **Traffic Surrogate Safety Analysis (TSSA)** package.

## Features

- Object detection (`dnt.detect.Detector`, YOLO/RT-DETR backend).
- Multi-object tracking (`dnt.track.Tracker`, BoxMOT backend).
- Video labeling/visualization (`dnt.label.Labeler`).
- Track post-processing:
  - RTS interpolation for trajectory gaps.
  - Tracklet linking (stitching broken IDs).

## Requirements

- OS: Ubuntu 20.04+ (or compatible Linux).
- Python: 3.11+.
- CUDA GPU recommended for detection/tracking speed.

Install dependencies from:
- `requirements.txt`
- `pyproject.toml`

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install dnt

```

`requirements.txt` includes TensorRT 10.12, a download of about 3 GB. Without an NVIDIA GPU, leave it out with
`pip install -e ".[dev]"` instead. To use it, see
[Faster detection with TensorRT](#faster-detection-with-tensorrt).

## API Manual

https://wonstran.github.io/dnt/

## Quick Workflow

### 1) Detection

```python
from dnt.detect import Detector

detector = Detector(device="auto")
dets = detector.detect(
    input_video="/path/to/video.mp4",
    iou_file="/path/to/dets.txt",
    verbose=True,
)
```

For long videos, pass `return_df=False` to only write `iou_file` (rows are streamed to disk
batch by batch, and an interrupted run resumes from `/path/to/dets.txt.part` on the next call).

### 2) Tracking

```python
from dnt.track import ByteTrackConfig, Tracker

config = ByteTrackConfig()
tracker = Tracker(config=config, device="auto")
tracks = tracker.track(
    det_file="/path/to/dets.txt",
    out_file="/path/to/tracks.txt",
    video_file="/path/to/video.mp4",
)
```

**Tuning trackers.** Every tuning field defaults to `None`, meaning BoxMOT's own default. Set only what you
want to change, e.g. `ByteTrackConfig(track_thresh=0.5)`. Settings that a tracker ignores raise
`ValueError`. See BoxMOT's documentation for parameter meanings: https://github.com/mikel-brostrom/boxmot

### 3) RTS interpolation (post-process)

```python
from dnt.track.post_process import interpolate_tracks_rts

tracks_interp = interpolate_tracks_rts(
    track_file="/path/to/tracks.txt",
    output_file="/path/to/tracks_interp.txt",
    max_gap=30,        # max consecutive missing frames to fill
    interp_col="interp",
    verbose=True,
)
```

Notes:
- `interp == 1` means interpolated frame.
- Real detections are treated as `interp != 1` (supports legacy `interp=-1` files).
- Output file is written in track-file format (no CSV header), compatible with `Labeler.draw_tracks`.

### 4) Tracklet linking (ID stitching)

```python
from dnt.track.post_process import link_tracklets

tracks_linked = link_tracklets(
    track_file="/path/to/tracks_interp.txt",
    output_file="/path/to/tracks_linked.txt",
    max_gap=20,        # candidate end-start frame gap
    verbose=True,
)
```

`link_tracklets` uses:
- hard gates (time/class/size/motion/IoU),
- cost matrix scoring,
- global 1-to-1 assignment (Hungarian),
- union-find chain merge and ID remap.

### 5) Labeling

```python
from dnt.label import Labeler

labeler = Labeler()
labeler.draw_tracks(
    input_video="/path/to/video.mp4",
    output_video="/path/to/output_labeled.mp4",
    track_file="/path/to/tracks_linked.txt",
    verbose=True,
)
```

## Faster detection with TensorRT

On an NVIDIA GPU, use `device="tensorrt"`:

```python
from dnt.detect import Detector, DetectorModel

detector = Detector(model=DetectorModel.RTDETRx, device="tensorrt")
detector.detect(input_video="/path/to/video.mp4", iou_file="/path/to/dets.txt")
```

The first time, `Detector` converts the model to a TensorRT engine, which takes about 5 to 15 minutes. After
that it finds the engine and starts at once. On an RTX 5070 Ti (720p video, `batch=8`, FP16), RT-DETR-x went
from 113 to 282 frames per second.

### 1) Install

You need an NVIDIA GPU with a working driver (`nvidia-smi` lists the GPU). You do not need to install the
CUDA toolkit. In a checkout of this repository, the requirements include TensorRT 10.12:

```bash
pip install -r requirements.txt
```

With the package from PyPI, add the `trt` extra. It needs a version newer than 0.3.5: with older ones, pip
only warns about the extra and installs dnt without TensorRT.

```bash
pip install "dnt[trt]"
```

If TensorRT for CUDA 13 is installed, remove it before you do this. Both packages use the same folders:

```bash
pip uninstall tensorrt-cu13 tensorrt-cu13-libs tensorrt-cu13-bindings
```

Check the installation. This prints `10.12.0.36 True`:

```bash
python -c "import tensorrt, torch; print(tensorrt.__version__, torch.cuda.is_available())"
```

### 2) Choose the settings

An engine is made for one `batch` and `imgsz`. `Detector` makes a new one when you ask for others:

```python
detector = Detector(
    model=DetectorModel.RTDETRx,
    weights="/path/to/best.pt",  # your own model; leave it out for the built-in weights
    device="tensorrt",           # "tensorrt:1" for the second GPU
    batch=8,                     # most frames per pass; 1 for detect_frames() and detect_image()
    imgsz=640,                   # a multiple of 32
)
```

`conf`, `nms` and `classes` are not part of the engine, so you can change them at any time. `half` has no
effect: the engine runs in FP16. For FP32, or for an engine that takes several image sizes, make it yourself
and pass the file as `weights`:

```python
engine = Detector(model=DetectorModel.RTDETRx).export_engine(half=False)  # or dynamic=True
detector = Detector(weights=engine)
```

### Good to know

- The engine is next to the weights and named after its settings, such as `rtdetr-x-fp16-640-b8.engine`.
- **An engine works only with the GPU model and the TensorRT version it was built with.** After you change
  either, or the weights, `device="tensorrt"` builds it again. Copy the `.pt` weights to another computer, not
  the engine.
- **Keep TensorRT 10.12 for RT-DETR.** In FP16, RT-DETR gives wrong boxes with TensorRT 10.16. With 10.13 or
  newer, dnt therefore uses FP32 for RT-DETR, which is slower.
- `Detector` compares each new engine with its weights on test photos. If they find different
  objects, it raises `RuntimeError` and does not keep the engine.

More details are in the [Quick Start](https://wonstran.github.io/dnt/quickstart/).

## Modules

- `dnt.detect`
- `dnt.track`
- `dnt.label`
- `dnt.track.post_process`

## Author

Zhenyu Wang ([wonstran@hotmail.com](mailto:wonstran@hotmail.com))

## License

MIT License. See `LICENSE.md`.
