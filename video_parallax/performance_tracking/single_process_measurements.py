from dataclasses import dataclass
from datetime import datetime

from video_parallax.performance_tracking.time_measuring import LatencyMeasuring, FPSMeasuring, LatencyAverager


@dataclass(frozen=True, slots=True)
class FrameCompletion:
    frame_nr: int
    read_time: float
    end_time: float

    @property
    def accumulated_latency(self) -> float:
        return self.end_time - self.read_time


class SingleProcessMeasurements:
    def __init__(self):

        self.avg_fps = 0
        self.fps = 0
        self.avg_latency = float('inf')
        self.latency = float('inf')

        self.__latency_acc = float('inf')

        self.__latency_measurer = LatencyMeasuring()
        self.__fps_measurer = FPSMeasuring()
        self.__latency_averager = LatencyAverager()

    def start_of_loop(self):
        self.__latency_measurer.start()

    def end_of_loop(self, read_time: datetime|None):
        self.latency = self.__latency_measurer.timediff_seconds()
        self.__latency_averager.add_number(self.latency)
        self.avg_latency = self.__latency_averager.average()

        self.__fps_measurer.result_created()
        self.fps = self.__fps_measurer.get_fps()
        self.avg_fps = self.__fps_measurer.avg_fps()
        if read_time is not None:
            self.__latency_acc = (read_time - datetime.now()).total_seconds()

    def accumulated_latency(self) -> float:
        return self.__latency_acc
