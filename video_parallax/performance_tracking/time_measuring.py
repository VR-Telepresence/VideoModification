import os
import queue
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import time

from scipy.ndimage import measurements

from video_parallax.performance_tracking.gpu_tracking import CudaJobTracking
from video_parallax.performance_tracking.pipeline_measurements import PipelineMeasurements
from video_parallax.performance_tracking.single_process_measurements import SingleProcessMeasurements
from video_parallax.performance_tracking.stage_measurement import StageMeasurement


class LatencyAverager:
    def __init__(self):
        self.__sum = 0.0
        self.__COUNT = 10.0
        self.__last_results = queue.Queue()

    def add_number(self, n):
        if self.__last_results.qsize() == self.__COUNT:
            self.__sum -= self.__last_results.get()
        self.__last_results.put(n)
        self.__sum += n

    def average(self):
        return self.__sum / self.__COUNT


class FPSMeasuring:
    def __init__(self):
        self.__fps = 0.0
        self.__last_result = datetime.now()

        self.__last_result_timestamps = queue.Queue()# only required for avg fps
        self.__oldest_relevant_result_timestamp = datetime.now()# only required for avg fps


    def result_created(self):
        now = datetime.now()
        timediff = (now - self.__last_result).total_seconds()
        if timediff != 0:
            self.__fps = 1.0 / timediff
        self.__last_result=now
        self.__last_result_timestamps.put(now)

    def avg_fps(self):
        # make sure only the results of the last second are listed
        while (datetime.now() - self.__oldest_relevant_result_timestamp) > timedelta(seconds = 1):
            self.__oldest_relevant_result_timestamp = self.__last_result_timestamps.get()
        # with only frames from last second
        avg_fps = self.__last_result_timestamps.qsize()
        return avg_fps

    def print_fps(self):
        #print(f"fps: {self.get_fps()}")
        pass

    def get_fps(self):
        return self.__fps




class LatencyMeasuring:
    def __init__(self):
        self.__start_time = None

    def start(self):
        self.__start_time = datetime.now()

    def timediff_seconds(self):
        now = datetime.now()
        return (now - self.__start_time).total_seconds()


    def print_timediff(self):
        #print(f"latency: {self.timediff_seconds()}")
        pass


@dataclass(frozen=True, slots=True)
class FrameTracker:
    nr: int
    read_time:datetime
    pipeline_id: int

class _FrameRegistry:
    def __init__(self):
        self.__frames: dict[int, FrameTracker] = {}
        self.__lock = threading.Lock()

        self.__old_frames_remover: queue.Queue[FrameTracker] = queue.Queue()
        self.__oldest_frame = FrameTracker(-1, datetime.now(), -1)

    def register(self, frame_nr: int, pipeline_id: int):
        with self.__lock:
            tracker = FrameTracker(
                frame_nr, datetime.now(), pipeline_id
            )
            self.__frames[frame_nr] = tracker
            self.__old_frames_remover.put(tracker)


    def get(self, frame_nr: int) -> FrameTracker | None:
        with self.__lock:
            return self.__frames.get(frame_nr)


    def __remove_old_frames(self):
        """
        remove old frames to prevent unbounded growth of __frames_read dict
        """
        while (datetime.now() - self.__oldest_frame.read_time) > timedelta(seconds = 2):
            if self.__old_frames_remover.empty():
                break
            if not self.__old_frames_remover.empty():
                __oldest_frame = self.__old_frames_remover.get()
                if __oldest_frame.nr in self.__frames:
                    self.__frames.pop(__oldest_frame.nr)
                self.__oldest_frame = __oldest_frame



class TotalMeasurement:
    __lock = threading.Lock()
    _summary_printed = False

    # frame tracking
    __frame_registry:_FrameRegistry = _FrameRegistry()

    __pipelines: dict[int, PipelineMeasurements] = {}
    __lock = threading.Lock()



    # default measuring
    frame_reading = SingleProcessMeasurements()
    frame_object_detection = SingleProcessMeasurements()
    frame_sending = SingleProcessMeasurements()

    # multi pipeline measuring
    preproc = StageMeasurement(get_frame=lambda n: TotalMeasurement.__get_frame(n))
    viewport = StageMeasurement(get_frame=lambda n: TotalMeasurement.__get_frame(n))
    parallax = StageMeasurement(get_frame=lambda n: TotalMeasurement.__get_frame(n))
    postproc = StageMeasurement(get_frame=lambda n: TotalMeasurement.__get_frame(n))


    __latency_acc_reading = float('inf')
    __latency_acc_preproc = float('inf')
    __latency_acc_parallax = float('inf')
    __latency_acc_postproc = float('inf')
    __total_latency = float('inf')

    @classmethod
    def __get_frame(cls, frame_nr: int) -> FrameTracker | None:
        with cls.__lock:
            return cls.__frame_registry.get(frame_nr, None)



    @classmethod
    def __register_frame(cls, frame_nr: int, pipeline_id: int):
        with cls.__lock:
            if pipeline_id not in cls.__pipelines:
                cls.__pipelines[pipeline_id] = PipelineMeasurements()

            cls.__frame_registry.register(frame_nr, pipeline_id)


    @classmethod
    def get_pipeline(cls, frame_nr: int) -> None|PipelineMeasurements:
        with cls.__lock:
            tracker = cls.__frame_registry.get(frame_nr)

            if tracker is None:
                return None

            return cls.__pipelines[tracker.pipeline_id]


    @classmethod
    def frame_is_read(cls, n:int, pipeline_id:int):
        cls.__frame_registry.register(n, pipeline_id)

    @classmethod
    def __frame_secs_since_read(cls, n:int):
        tracker = cls.__frame_registry.get(n, None)
        read_time = tracker.read_time if tracker else None
        if read_time is None:
            return None
        return (datetime.now() - read_time).total_seconds()


    @classmethod
    def frame_is_send(cls, n:int):
        seconds_latency = cls.__frame_secs_since_read(n)
        if seconds_latency is not None:
            cls.__total_latency = seconds_latency


    @classmethod
    def add_cuda_measurement_parallax(cls, frame_nr:int, start, end):
        measurement = cls.get_pipeline(frame_nr)
        if measurement is not None:
            measurement.cuda_job_tracking.add_cuda_measurement_parallax(frame_nr, start, end)



    @classmethod
    def write_summary(cls):
        reading = cls.frame_reading
        preproc = cls.preproc
        viewport = cls.viewport
        parallax = cls.parallax
        postproc = cls.postproc
        sending = cls.frame_sending
        detection = cls.frame_object_detection

        cls.cuda_job_tracking.collect_cuda_measurements()
        cuda_preproc = cls.cuda_job_tracking.last_cuda_measurement_preproc()
        cuda_parallax = cls.cuda_job_tracking.last_cuda_measurement_parallax()


        total_latency = (
                preproc.avg_latency
                + parallax.avg_latency
                + postproc.avg_latency
                + sending.avg_latency
        )
        # Explanation for the table below:
        # :	Starts the formatting specification
        # >	Right-align the value
        # 10	Use a minimum width of 10 characters
        # .2f	Display as a float with exactly 2 decimal places

        output = f"""\
        ╔════════════════════════════════════════════════════════════════════════════════╗
        ║                              PERFORMANCE MONITOR                               ║
        ╠══════════════╦════════════╦════════════════╦══════════════════╦════════════════╣
        ║ Stage        ║ FPS        ║ Latency (ms)   ║ Latency acc (ms) ║ CUDA (ms)      ║
        ╠══════════════╬════════════╬════════════════╬══════════════════╬════════════════╣
        ║ Preproc      ║ {preproc.avg_fps:>10.2f} ║ {preproc.latency * 1000:>14.2f} ║ {cls.__latency_acc_preproc * 1000:>16.2f} ║ {cuda_preproc:>14.2f} ║
        ║  └─ Viewport ║ {viewport.avg_fps:>10.2f} ║ {viewport.latency * 1000:>14.2f} ║ {"":>16} ║ {"":>14} ║
        ║ Parallax     ║ {parallax.avg_fps:>10.2f} ║ {parallax.latency * 1000:>14.2f} ║ {cls.__latency_acc_parallax * 1000:>16.2f} ║ {cuda_parallax:>14.2f} ║
        ║ Postproc     ║ {postproc.avg_fps:>10.2f} ║ {postproc.latency * 1000:>14.2f} ║ {cls.__latency_acc_postproc * 1000:>16.2f} ║ {"":>14} ║
        ╚══════════════╩════════════╩════════════════╩══════════════════╩════════════════╝
        ╔═══════════════════════════╦════════════════╗
        ║ TOTAL LATENCY             ║ {cls.__total_latency * 1000:>14.2f} ║
        ╚═══════════════════════════╩════════════════╝
        ╔══════════════╦════════════╦════════════════╗
        ║ Object detect║ {detection.avg_fps:>10.2f} ║ {detection.avg_latency * 1000:>14.2f} ║
        ╚══════════════╩════════════╩════════════════╝
        ╔══════════════╦════════════╦════════════════╗
        ║ Idle reading ║ {reading.avg_fps:>10.2f} ║ {reading.avg_latency * 1000:>14.2f} ║
        ╚══════════════╩════════════╩════════════════╝
"""

        path = Path("./temp/performance.txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=path.parent,
                    suffix=".tmp",
                    delete=False,
            ) as f:
                tmp_path = Path(f.name)
                f.write(output)

            for attempt in range(10):
                try:
                    os.replace(tmp_path, path)
                    break
                except PermissionError:
                    if attempt == 9:
                        raise
                    time.sleep(0.05)

        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)


