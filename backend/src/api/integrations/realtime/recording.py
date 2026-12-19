"""Opt-in room-side stereo PCM capture. Left is the caller and right is the agent."""

import os
import tempfile
import time
import wave
from pathlib import Path
from uuid import UUID
from .speech import RATE


class Capture:
    def __init__(self, clock=time.monotonic):
        self.start = clock()
        self.clock = clock
        self.tracks = (bytearray(), bytearray())

    def add(self, side, pcm):
        if not pcm or len(pcm) % 2:
            return
        track = self.tracks[side]
        offset = int((self.clock() - self.start) * RATE) * 2
        cap = RATE * 2 * 260
        if offset >= cap or len(track) >= cap:
            return
        if offset - len(track) > RATE // 5:
            track.extend(b"\0" * (offset - len(track)))
        track.extend(pcm[: cap - len(track)])

    def write(self, key):
        key = str(UUID(key))
        n = max(map(len, self.tracks))
        if not n:
            return None
        stereo = bytearray(n * 2)
        for side, track in enumerate(self.tracks):
            for byte in (0, 1):
                start = 2 * side + byte
                stereo[start : start + len(track) * 2 : 4] = track[byte::2]
        folder = Path(os.getenv("RECORDING_OUTPUT_DIR") or "data/audio")
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / (key + ".wav")
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            try:
                with wave.open(tmp, "wb") as f:
                    f.setparams((2, 2, RATE, 0, "NONE", "NONE"))
                    f.writeframes(stereo)
                tmp.flush()
                os.replace(tmp.name, output)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        return str(output)
