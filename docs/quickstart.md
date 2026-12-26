# Quickstart

## Detect and track a video

```python
from dnt.detect import Detector, DetectorModel
from dnt.track import Tracker, BoTSORTConfig

det = Detector(model=DetectorModel.YOLO26x, conf=0.25, device="auto")
det.detect("cam1.mp4", iou_file="cam1_det.txt")        # detections, 8 columns

tracker = Tracker(config=BoTSORTConfig())              # the config picks the BoxMOT backend
tracks = tracker.track("cam1_det.txt", "cam1_track.txt", video_file="cam1.mp4")
```

Weights download on first use into `src/dnt/detect/yolo/models/`. A custom `weights=` path is
relative to that directory unless it is absolute.

### Faster detection with TensorRT

On an NVIDIA GPU, use `device="tensorrt"`:

```python
det = Detector(model=DetectorModel.YOLO26x, device="tensorrt", batch=8)
det.detect("cam1.mp4", iou_file="cam1_det.txt")
```

The first time, this converts the weights to a TensorRT engine for this `batch` and `imgsz`, next to the
weights (`yolo26x-fp16-640-b8.engine`). Later it uses that engine. To choose the precision or a dynamic
engine, make it with `export_engine()` and pass the file as `weights`:

```python
engine = Detector(model=DetectorModel.YOLO26x).export_engine(half=False)
det = Detector(weights=engine, conf=0.25)
```

This needs TensorRT 10.12, which `pip install "dnt[trt]"` or the `requirements.txt` of a checkout
installs. Building an engine takes about 5 to 15 minutes. If another TensorRT is installed, such as
`tensorrt-cu13`, uninstall it with its `-libs` and `-bindings` packages first: they use the same folders.

- An engine works only with the GPU model and the TensorRT version it was built with. After changing
  either, `device="tensorrt"` and `export_engine()` build it again.
- Precision, image size and the largest batch are fixed when you export. `Detector` takes them from
  the engine, and raises an error for an `imgsz` or `batch` that does not fit. `half` has no effect.
  `conf`, `nms` and `classes` work as usual.
- `export_engine()` compares each new engine with its weights on two photos and does not keep one that
  finds other objects.
- Engines run in FP16 by default. **RT-DETR in FP16 depends on the TensorRT version**: with 10.12 its
  boxes match those of the weights, with 10.16 they are wrong. With 10.13 or newer, RT-DETR is
  therefore exported in FP32, and `Detector` warns when it loads an RT-DETR engine in FP16.
- `dynamic=True` makes an engine that also takes other image sizes, but needs more GPU memory.
- `detect_frames()`, `detect_image()` and `ReClass` run one frame at a time. Use an engine
  with `batch=1` for them: a larger static engine does the work of a full batch every time.
- Confidences and boxes differ slightly from those of the `.pt` weights.

### Choosing methods

- **Detector model**: pick a `DetectorModel` member (`YOLO26x` is the default; `n` and `s`
  sizes are faster). `classes=[...]` keeps only the classes you need.
- **Truncated videos**: a video that ends before its last declared frame gives a warning and the
  detections up to there. `det.detect(..., strict=True)` raises an error instead. One
  missing frame at the very end is ignored. Some intact files (some MKV files, clips
  cut without re-encoding) declare several frames too many and do this too.
- **Tracking backend**: pass one of `BoTSORTConfig`, `ByteTrackConfig`, `OCSORTConfig`,
  `StrongSORTConfig`, `DeepOCSORTConfig`, `HybridSORTConfig`, `BoostTrackConfig` or
  `SFSORTConfig`. Motion-only backends (ByteTrack, OC-SORT) need no ReID weights.
- **Several videos**: `Detector.detect_batch` and `Tracker.track_batch` take lists of files.
- **Saved settings**: `config.export_yaml(path)` writes a config and
  `Tracker(config_yaml=path)` reads it back.

### Reading the output

| Columns | Meaning |
|---|---|
| `frame` | Frame number in the source video |
| `track` | Track ID (detections have `res` instead, the detector's resolution field) |
| `x, y, w, h` | Box top-left corner, width and height, in pixels |
| `conf` / `score` | Detector confidence / tracker score |
| `class` / `cls` | Class index from the detector's class list |
| `r3, r4` | Reserved |

## Refine the tracks

```python
from dnt.refine import RefineConfig, TrackRefiner

cfg = RefineConfig.defaults("vehicle")                 # or "person"
cfg.encoder.kind = "none"                              # motion only; no extra install
refiner = TrackRefiner(config=cfg)
refiner.refine("cam1_track.txt", "cam1_refined.txt", video_file="cam1.mp4")
```

The refiner splits tracks that reverse or switch IDs, drops false tracks, merges duplicates,
links broken tracks and fills gaps. Every edit lands in a JSONL ledger next to the output.
From a shell: `dnt-refine run cam1_track.txt --fps 10 --config refine.yaml --out clean.csv`.
Appearance encoders and VLM verification are described under
[Track Refinement](api/refine/index.md).

## Re-classify, filter and label

```python
from dnt.track import ReClass
from dnt.filter import Filter
from dnt.label import Labeler

# cars, buses and trucks; kind="ped" and kind="twowheel" are the other two
tracks = ReClass(kind="veh").re_classify("cam1_refined.txt", "cam1.mp4",
                                         out_file="cam1_veh.txt")

# keep the tracks that cross a zone (shapely polygons in pixel coordinates)
inside = Filter.filter_tracks_by_zones(tracks, zones=[zone_polygon])

Labeler().draw_tracks("cam1.mp4", "cam1_labeled.mp4", tracks=inside, tail_length=30)
```

- `Filter` also filters detections (`filter_iou`, `deduplicate_boxes`) and tracks by lines
  (`filter_tracks_by_lines`).
- `Labeler` also cuts clips (`clip`, `clip_by_time`) and exports frames
  (`export_frames`, `export_track_frames`).
- `VehReClass` and `PedReClass` can ask a vision-language model about hard cases when you give
  them a `vlm=` setting; see [Re-classification](api/track/re_class.md).

## Working with the files directly

The stage files are plain headerless CSV. `dnt.shared.files` holds the readers and writers, so
you can load any stage into pandas without the stage classes, and `dnt.engine` has the box
helpers (IoU, IoB, interpolation) used throughout. Browse the
[API Reference](api/index.md) for every class and function.
