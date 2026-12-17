import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from video_parallax.performance_tracking.single_process_measurements import SingleProcessMeasurements
from video_parallax.performance_tracking.time_measuring import TotalMeasurement, FrameTracker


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
        pipeline_id = TotalMeasurement.get_pipeline_id(frame_nr)

        if pipeline_id is not None:
            self.for_pipeline(pipeline_id).start_of_loop()


    def end(self, frame_nr: int):
        pipeline_id = TotalMeasurement.get_pipeline_id(frame_nr)

        read_time = self.__get_frame(frame_nr)

        if pipeline_id is not None:
            self.for_pipeline(pipeline_id).end_of_loop(read_time)
