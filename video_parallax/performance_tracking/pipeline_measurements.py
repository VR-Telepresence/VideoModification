from dataclasses import dataclass, field
import threading
import time

from video_parallax.performance_tracking.gpu_tracking import CudaJobTracking
from video_parallax.performance_tracking.single_process_measurements import SingleProcessMeasurements


@dataclass
class PipelineMeasurements:
    frame_preproc: SingleProcessMeasurements = field(
        default_factory=SingleProcessMeasurements
    )
    frame_preproc_viewport_extraction: SingleProcessMeasurements = field(
        default_factory=SingleProcessMeasurements
    )
    frame_parallax_creation: SingleProcessMeasurements = field(
        default_factory=SingleProcessMeasurements
    )
    frame_postprocessing: SingleProcessMeasurements = field(
        default_factory=SingleProcessMeasurements
    )
    cuda_job_tracking: CudaJobTracking = field(
        default_factory=CudaJobTracking
    )


    latency_acc_preproc: float = float("inf")
    latency_acc_parallax: float = float("inf")
    latency_acc_postproc: float = float("inf")
    total_latency: float = float("inf")