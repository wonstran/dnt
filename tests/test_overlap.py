"""The read-ahead loop behind Detector.detect_fast() on CUDA; plain functions stand in for the model."""

import signal
import sys
import threading
import time

import pytest

from dnt.detect.yolo._overlap import Stages, overlapped

WAIT = 10  # seconds before a test that would otherwise hang gives up


def _batches(n, log=None):
    for i in range(n):
        if log is not None:
            log.append(i)
        yield [2 * i, 2 * i + 1], [f"f{2 * i}", f"f{2 * i + 1}"]


def _reader_threads():
    return [t for t in threading.enumerate() if t.name == "dnt-read-ahead"]


def _stages(log=None):
    log = [] if log is None else log
    return Stages(
        load=lambda frames: [f.upper() for f in frames],
        start=lambda loaded: log.append(("start", loaded[0])) or loaded,
        finish=lambda started: log.append(("finish", started[0])) or [s + "!" for s in started],
    )


@pytest.mark.parametrize("n", [0, 1, 2, 9])
def test_yields_every_batch_in_order(n):
    out = list(overlapped(_batches(n), _stages()))
    assert out == [([2 * i, 2 * i + 1], [f"F{2 * i}!", f"F{2 * i + 1}!"]) for i in range(n)]
    assert not _reader_threads()


def test_next_batch_is_loaded_while_the_model_runs():
    second_loaded = threading.Event()

    def load(frames):
        if frames[0] == "f2":
            second_loaded.set()
        return frames

    def start(loaded):
        if loaded[0] == "f0":
            assert second_loaded.wait(WAIT), "the second batch was not loaded during the first forward pass"
        return loaded

    assert len(list(overlapped(_batches(2), Stages(load, start, lambda s: s)))) == 2


def test_next_batch_is_started_before_the_previous_one_is_finished():
    log = []
    list(overlapped(_batches(3), _stages(log)))
    assert log == [("start", "F0"), ("start", "F2"), ("finish", "F0"),
                   ("start", "F4"), ("finish", "F2"), ("finish", "F4")]


def test_reading_ahead_is_bounded():
    read = []
    results = overlapped(_batches(50, read), _stages(), ahead=3)
    next(results)
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        time.sleep(0.02)
    results.close()
    # two batches started, three queued, one waiting for room in the queue
    assert len(read) <= 6


def test_reader_error_is_raised_after_the_batches_read_before_it():
    def broken():
        yield from _batches(3)
        raise OSError("disk gone")

    got = []
    with pytest.raises(OSError, match="disk gone"):
        for ids, _ in overlapped(broken(), _stages()):
            got.append(ids[0])
    assert got == [0, 2, 4]
    assert not _reader_threads()


def test_reader_stops_when_the_consumer_gives_up():
    read = []
    results = overlapped(_batches(10_000, read), _stages(), ahead=2)
    next(results)
    assert _reader_threads()
    results.close()
    assert not _reader_threads()
    assert len(read) < 10


def test_reader_stops_when_the_model_fails():
    def start(loaded):
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        list(overlapped(_batches(10_000), Stages(lambda f: f, start, lambda s: s), ahead=2))
    assert not _reader_threads()


def test_stages_can_be_called_like_a_plain_function():
    # what code that knows only `infer(frames)` does with them
    assert _stages()(["a", "b"]) == ["A!", "B!"]


@pytest.mark.skipif(sys.platform == "win32", reason="needs pthread_kill")
def test_ctrl_c_while_stopping_still_waits_for_the_reader():
    reading, go_on, closed = threading.Event(), threading.Event(), []

    def slow():
        try:
            yield from _batches(1)
            reading.set()
            go_on.wait(WAIT)  # a read that takes long
            yield from _batches(1)
        finally:
            closed.append(threading.current_thread().name)

    def interrupt():
        for _ in range(3):
            time.sleep(0.1)
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        time.sleep(0.1)
        go_on.set()

    def start(loaded):
        assert reading.wait(WAIT)
        threading.Thread(target=interrupt).start()
        raise RuntimeError("out of memory")

    with pytest.raises(KeyboardInterrupt):
        list(overlapped(slow(), Stages(lambda f: f, start, lambda s: s)))
    assert go_on.is_set()  # it did not return while the reader was still reading
    assert closed == ["dnt-read-ahead"]
    assert not _reader_threads()
