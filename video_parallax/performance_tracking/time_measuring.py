import math
import os
import queue
import tempfile
import threading
from datetime import datetime, timedelta
from pathlib import Path
import time

from video_parallax.performance_tracking.data_classes import FrameTracker
from video_parallax.performance_tracking.pipeline_measurements import PipelineMeasurements
from video_parallax.performance_tracking.single_process_measurements import SingleProcessMeasurements
from video_parallax.performance_tracking.stage_measurement import StageMeasurement


class _FrameRegistry:
    def __init__(self):
        self.__frames: dict[int, FrameTracker] = {}
        self.__lock = threading.Lock()
        self.__pipeline_ids: set[int] = set()
        self.__oldest_frame = FrameTracker(-1, datetime.now(), -1)

    def register(self, frame_nr: int, pipeline_id: int):

        with self.__lock:


            self.__remove_old_frames()
            tracker = FrameTracker(
                frame_nr, datetime.now(), pipeline_id
            )
            self.__frames[frame_nr] = tracker

            if pipeline_id not in self.__pipeline_ids:
                self.__pipeline_ids.add(pipeline_id)


    def get(self, frame_nr: int) -> FrameTracker | None:
        with self.__lock:
            return self.__frames.get(frame_nr)


    def __remove_old_frames(self):
        """
        remove old frames to prevent unbounded growth of __frames_read dict
        """
        now = datetime.now()
        while self.__frames:
            nr, tracker = next(iter(self.__frames.items()))
            if now - tracker.read_time <= timedelta(seconds=2):
                break
            self.__frames.pop(nr)


    def get_pipeline_ids(self) -> tuple[int, ...]:
        with self.__lock:
            return tuple(sorted(self.__pipeline_ids))


class TotalMeasurement:
    __lock = threading.Lock()
    _summary_printed = False

    # frame tracking
    __frame_registry:_FrameRegistry = _FrameRegistry()
    __lock = threading.Lock()



    # default measuring
    frame_reading = SingleProcessMeasurements()
    frame_object_detection = SingleProcessMeasurements()
    frame_sending = SingleProcessMeasurements()

    # multi pipeline measuring
    preproc = StageMeasurement(get_frame=__frame_registry.get)
    viewport = StageMeasurement(get_frame=__frame_registry.get)
    parallax = StageMeasurement(get_frame=__frame_registry.get)
    postproc = StageMeasurement(get_frame=__frame_registry.get)


    __latency_acc_reading = float('inf')
    __latency_acc_preproc = float('inf')
    __latency_acc_parallax = float('inf')
    __latency_acc_postproc = float('inf')
    __total_latency = float('inf')



    @classmethod
    def __register_frame(cls, frame_nr: int, pipeline_id: int):
        with cls.__lock:
            cls.__frame_registry.register(frame_nr, pipeline_id)

    @classmethod
    def frame_is_read(cls, n:int, pipeline_id:int):
        cls.__register_frame(n, pipeline_id)

    @classmethod
    def __frame_secs_since_read(cls, n:int):
        tracker = cls.__frame_registry.get(n)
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
    def write_summary(cls):
        cls.preproc.collect_cuda_measurements()
        cls.parallax.collect_cuda_measurements()

        columns = [
            ("Stage", 18),
            ("Avg FPS", 10),
            ("Lat. (ms)", 12),
            ("Avg. (ms)", 12),
            ("Acc. (ms)", 12),
            ("CUDA (ms)", 12),
            ("Avg CUDA", 12),
        ]

        def border(left, middle, right):
            return (
                    left
                    + middle.join("═" * (width + 2)
                                  for _, width in columns)
                    + right
            )

        def row(*values):
            cells = []

            for i, (value, (_, width)) in enumerate(zip(values, columns)):
                alignment = "<" if i == 0 else ">"
                cells.append(f" {str(value):{alignment}{width}} ")

            return "║" + "║".join(cells) + "║"

        def number(value, factor=1):
            if not math.isfinite(value):
                return "—"

            return f"{value * factor:.2f}"

        def measurement_row(name, measurement, pipeline=True):
            return row(
                name,
                number(measurement.avg_fps),
                number(measurement.latency, 1000),
                number(measurement.avg_latency, 1000),
                number(measurement.accumulated_latency, 1000)
                if pipeline else "—",
                number(measurement.cuda.last_ms)
                if pipeline else "—",
                number(measurement.cuda.avg_ms)
                if pipeline else "—",
            )

        separator = border("╠", "╬", "╣")
        top = border("╔", "╦", "╗")
        bottom = border("╚", "╩", "╝")

        lines = [
            "PERFORMANCE MONITOR",
            top,
            row(*(name for name, _ in columns)),
            separator,
        ]

        # Individual pipelines
        for pipeline_id in cls.__frame_registry.get_pipeline_ids():

            lines.append(row(
                f"PIPELINE {pipeline_id}", "", "", "", "", "", ""
            ))

            stages = [
                ("Preproc", cls.preproc.for_pipeline(pipeline_id)),
                ("  └─ Viewport", cls.viewport.for_pipeline(pipeline_id)),
                ("Parallax", cls.parallax.for_pipeline(pipeline_id)),
                ("Postproc", cls.postproc.for_pipeline(pipeline_id)),
            ]

            for name, measurement in stages:
                lines.append(measurement_row(name, measurement))

            lines.append(separator)

        # Global measurements
        lines.append(row("GLOBAL", "", "", "", "", "", ""))

        global_measurements = [
            ("Idle reading", cls.frame_reading),
            ("Object detection", cls.frame_object_detection),
            ("Sending", cls.frame_sending),
        ]

        for name, measurement in global_measurements:
            lines.append(
                measurement_row(name, measurement, pipeline=False)
            )

        lines.append(separator)

        lines.append(row(
            "TOTAL LATENCY",
            "",
            "",
            "",
            number(cls.__total_latency, 1000),
            "",
            "",
        ))

        lines.append(bottom)

        output = "\n".join(lines) + "\n"

        # --------------------------- saving output as a file ---------------------------------------------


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


