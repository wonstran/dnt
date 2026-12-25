"""Overlap reading frames, running the model and collecting its results.

Done one after the other, these steps leave the GPU waiting for the CPU. `overlapped()` reads
and prepares the next batches in a thread meanwhile, and collects the results of a batch only
once the next one has been started. It knows nothing about video files or models: the caller
passes the batches and the three steps in.
"""

import queue
import threading
from collections.abc import Callable, Generator
from contextlib import closing
from typing import Any, NamedTuple

AHEAD = 4  # batches prepared in advance


class Stages(NamedTuple):
    """The steps that turn a batch of frames into its results."""

    #: Prepares a batch of frames for the model. Runs in the reader thread.
    load: Callable[[list], Any]
    #: Starts the model on a loaded batch; need not wait for it.
    start: Callable[[Any], Any]
    #: Waits for a started batch and returns its results, one per frame.
    finish: Callable[[Any], list]

    def __call__(self, frames: list) -> list:
        """Run the three steps one after the other."""
        return self.finish(self.start(self.load(frames)))


Batches = Generator[tuple[list[int], list], None, None]


def sequential(batches: Batches, infer: Callable[[list], list]) -> Batches:
    """Yield `(frame_ids, infer(frames))` for each `(frame_ids, frames)`; then close `batches`."""
    with closing(batches):
        for ids, frames in batches:
            yield ids, infer(frames)


def overlapped(batches: Batches, stages: Stages, ahead: int = AHEAD) -> Batches:
    """Yield `(frame_ids, results)` for each `(frame_ids, frames)` of `batches`, in order.

    `batches` is consumed in a separate thread, at most `ahead` prepared batches in advance. An
    error there is raised here, after the results of the batches before it. Close this generator
    (`contextlib.closing`) if you may stop early; that ends the thread.

    Only that thread uses `batches`, and closes it at the end, so `batches` itself should release
    what it reads from (in a `finally`): then that cannot happen during a read.
    """
    loaded: queue.Queue = queue.Queue(maxsize=ahead)
    stop, ended = threading.Event(), threading.Event()

    def put(item: Any) -> bool:
        """Queue `item`; return False if the consumer has stopped instead of making room."""
        while not stop.is_set():
            try:
                loaded.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def read() -> None:
        try:
            with closing(batches):
                for ids, frames in batches:
                    if not put((ids, stages.load(frames))):
                        return
            put(None)
        except BaseException as exc:  # handed over to the consumer, which raises it
            put(exc)
        finally:
            ended.set()

    reader = threading.Thread(target=read, name="dnt-read-ahead", daemon=True)
    try:
        reader.start()
        started = None
        while isinstance(item := loaded.get(), tuple):
            ids, batch = item
            previous, started = started, (ids, stages.start(batch))
            if previous is not None:
                yield previous[0], stages.finish(previous[1])
        if started is not None:
            yield started[0], stages.finish(started[1])
        if item is not None:
            raise item
    finally:
        stop.set()
        if reader.is_alive():
            _wait_through_interrupts(ended)
            reader.join()


def _wait_through_interrupts(event: threading.Event) -> None:
    """Wait for `event`; raise a Ctrl-C that comes meanwhile only afterwards.

    An interrupted `Thread.join()` can take a running thread for ended (Python 3.11 and 3.12),
    hence the event.
    """
    interrupt = None
    while not event.is_set():
        try:
            event.wait()
        except KeyboardInterrupt as exc:
            interrupt = exc
    if interrupt is not None:
        raise interrupt
