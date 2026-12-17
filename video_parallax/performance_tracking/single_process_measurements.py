from dataclasses import dataclass
from datetime import datetime

from video_parallax.performance_tracking.gpu_tracking import CudaJobTracking
from video_parallax.performance_tracking.latency_measuring import LatencyMeasuring
from video_parallax.performance_tracking.fps_measuring import FPSMeasuring
from video_parallax.performance_tracking.latency_averager import LatencyAverager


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
        self.accumulated_latency = float('inf')

        self.__latency_measurer = LatencyMeasuring()
        self.__fps_measurer = FPSMeasuring()
        self.__latency_averager = LatencyAverager()

        self.cuda = CudaJobTracking()

    def start_of_loop(self):
        self.__latency_measurer.start()

    def end_of_loop(self, read_time: datetime|None = None):
        self.latency = self.__latency_measurer.timediff_seconds()
        self.__latency_averager.add_number(self.latency)
        self.avg_latency = self.__latency_averager.average()

        self.__fps_measurer.result_created()
        self.fps = self.__fps_measurer.get_fps()
        self.avg_fps = self.__fps_measurer.avg_fps()
        if read_time is not None:
            self.accumulated_latency = (datetime.now() - read_time).total_seconds()

