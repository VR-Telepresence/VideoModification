import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from video_parallax.performance_tracking.single_process_measurements import SingleProcessMeasurements
from video_parallax.performance_tracking.data_classes import FrameTracker


class StageMeasurement:
    def __init__(self, get_frame: Callable[[int], FrameTracker | None]):
        self.__measurements: dict[int, SingleProcessMeasurements] = {}
        self.__lock = threading.Lock()
        self.__get_frame = get_frame


    def for_pipeline(self, pipeline_id: int) -> SingleProcessMeasurements:
        with self.__lock:
            if pipeline_id not in self.__measurements:
                self.__measurements[pipeline_id] = SingleProcessMeasurements()

            return self.__measurements[pipeline_id]


    def start(self, frame_nr: int):

        frame = self.__get_frame(frame_nr)
        if frame is None:
            raise RuntimeError(f"Frame not found: frame_nr {frame_nr}")
        pipeline_id = frame.pipeline_id

        if pipeline_id is not None:
            self.for_pipeline(pipeline_id).start_of_loop()


    def end(self, frame_nr: int):

        frame = self.__get_frame(frame_nr)
        if frame is None:
            raise RuntimeError(f"Frame not found: frame_nr {frame_nr}")
        pipeline_id = frame.pipeline_id

        if pipeline_id is not None:
            self.for_pipeline(pipeline_id).end_of_loop(frame.read_time)


    def add_cuda_measurement(self, frame_nr: int, start, end):
        frame = self.__get_frame(frame_nr)

        if frame is not None:
            self.for_pipeline(frame.pipeline_id).cuda.add(
                frame_nr, start, end
            )

    def collect_cuda_measurements(self):
        with self.__lock:
            measurements = list(self.__measurements.values())

        for measurement in measurements:
            measurement.cuda.collect()