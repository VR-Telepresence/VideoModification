import threading
import time
from collections import deque
from dataclasses import dataclass
import torch


@dataclass(frozen=True, slots=True)
class CudaFrameTracker:
    start: torch.cuda.Event
    end: torch.cuda.Event
    created_at: float



class CudaJobTracking:
    def __init__(self):
        self.__pending: dict[int, CudaFrameTracker] = {}
        self.__lock = threading.Lock()
        self.__history: deque[float] = deque(maxlen=10)

        self.__last_ms = float("inf")

    @property
    def last_ms(self) -> float:
        with self.__lock:
            return self.__last_ms

    @property
    def avg_ms(self) -> float:
        with self.__lock:
            if not self.__history:
                return float("inf")

            return sum(self.__history) / len(self.__history)

    def add(self, frame_nr: int, start: torch.cuda.Event,
            end: torch.cuda.Event):

        now = time.perf_counter()

        with self.__lock:
            self.__pending[frame_nr] = CudaFrameTracker(
                start, end, now
            )

            self.__remove_old_measurements(now)

    def __remove_old_measurements(self, now: float):
        while self.__pending:
            oldest_key = next(iter(self.__pending))
            oldest = self.__pending[oldest_key]

            if (
                now - oldest.created_at <= 2.0
                and len(self.__pending) <= 500
            ):
                break

            self.__pending.pop(oldest_key)

    def collect(self):
        with self.__lock:
            pending = list(self.__pending.items())

        completed = []

        for frame_nr, measurement in pending:
            if measurement.end.query():
                duration = measurement.start.elapsed_time(
                    measurement.end
                )

                completed.append(
                    (frame_nr, measurement, duration)
                )

        with self.__lock:
            for frame_nr, measurement, duration in completed:
                if self.__pending.get(frame_nr) is not measurement:
                    continue

                self.__pending.pop(frame_nr)
                self.__history.append(duration)
                self.__last_ms = duration

            self.__remove_old_measurements(time.perf_counter())