"""Go to a frame of a video, also where OpenCV goes to a wrong one."""

import os

import cv2


class FrameSeeker:
    """Moves captures of one video to a frame.

    In some MPEG-TS files (those with B-frames), OpenCV cannot go to a frame before the second
    keyframe: it lands on that keyframe instead. It may still report the position it was asked
    for, so the frames that follow would get wrong numbers. Beyond that keyframe seeking works.

    So one seek near the start, in a capture of its own, shows from where on this video can be
    trusted to seek; frames before that are reached by reading from the start.

    Parameters
    ----------
    video : str or os.PathLike
        The video that the captures passed to `seek()` read.

    """

    def __init__(self, video: str | os.PathLike):
        """Remember the video; nothing is opened yet."""
        self._video = str(video)
        self._landing: int | None = None

    def seek(self, cap: cv2.VideoCapture, frame: int) -> None:
        """Make `frame` the next one that `cap` reads.

        Like OpenCV's own seeking, this reports no error; past the end of the video the next
        read fails or returns the last frame.
        """
        frame = int(frame)
        if frame > 2 and frame > self._first_landing():
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            return
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != 0:
            cap.open(self._video)
        for _ in range(frame):
            if not cap.grab():
                return

    def _first_landing(self) -> int:
        """Return the frame where OpenCV lands when it is told to go to frame 2."""
        if self._landing is None:
            probe = cv2.VideoCapture(self._video)
            probe.set(cv2.CAP_PROP_POS_FRAMES, 2)
            self._landing = int(probe.get(cv2.CAP_PROP_POS_FRAMES))
            probe.release()
        return self._landing
