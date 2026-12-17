from typing import Any, Callable

from video_parallax.server.posetracker_server import PoseServer
from video_parallax.server.segmentation_server import SegmentationServer
from video_parallax.gpu_manager import GPUManager
from video_parallax.performance_tracking.time_measuring import TotalMeasurement
from video_parallax.server.settings_server import SettingsServer
from video_parallax.spout_sender import UnitySpoutSender
from video_parallax.worker.postprocess_worker import PostprocessWorker, PostprocessJob, PostprocessResult
from video_parallax.worker.parallax_worker import ParallaxWorker, ParallaxJob, ParallaxResult
from video_parallax.worker.preprocess_worker import PreprocessWorker, PreprocessResult, PreprocessJob
import parameters as params

class Pipeline:
    """
    This class is responsible the processing of the frames from the camera and passing them on.
    Processing includes extracting the viewport, creating the parallax and creating object detection
    The results are offered to a consumer (e.g. Unity).
    """

    last_frame = -1

    def __init__(self, pose_dims, parallax_model, detector, width, height, settings_server:SettingsServer, pose_server:PoseServer,
                 segmentation_server:SegmentationServer, spout_sender:UnitySpoutSender, gpu_manager:GPUManager|None, update_display_fn:Callable[[Any], None]) -> None:

        self.update_display_fn = update_display_fn
        self.settings_server = settings_server
        self.postprocess_worker = PostprocessWorker(detector, width, height, self._handle_final_result, segmentation_server)
        self.parallax_worker = ParallaxWorker(parallax_model, width, height, self._to_postprocess)
        self.preprocess_worker = PreprocessWorker(pose_dims, width, height, self._to_parallax, gpu_manager, pose_server)

        self.spout_sender = spout_sender



    def __whire_pipeline(self):
        if self.settings_server.do_parallax:
            self.preprocess_worker.set_result_fn(self._to_parallax)
            self.parallax_worker.set_result_fn(self._to_postprocess)
        else:
            self.preprocess_worker.set_result_fn(self._to_postprocess)

        self.postprocess_worker.set_result_fn(self._handle_final_result)

    def __update_detector(self):
        detector = self.settings_server.detector()
        self.postprocess_worker.update_detector(detector)

    def update_pipeline(self):
        self.__whire_pipeline()
        self.__update_detector()



    def _to_parallax(self, result: PreprocessResult) -> None:
        job = ParallaxJob(
            img=result.img,
            pos=result.pos,
            frame_nr=result.frame_nr,
            ready_event=result.ready_event,
            stream=result.stream
        )
        self.parallax_worker.add_job(job)


    def _to_postprocess(self, result: ParallaxResult|PreprocessResult) -> None:
        #if type(result) is PreprocessResult:



        job = PostprocessJob(
            result.frame, result.frame_nr
        )
        self.postprocess_worker.add_job(job)

    def _handle_final_result(self, result: PostprocessResult) -> None:

        if result.frame_nr > self.last_frame:
            TotalMeasurement.frame_sending.start_of_loop()
            self.last_frame = result.frame_nr
            self.update_display_fn(result.frame)
            self.spout_sender.send_bgr(result.frame)
            TotalMeasurement.frame_is_send(result.frame_nr)
            TotalMeasurement.frame_sending.end_of_loop()

        else:
            print("Old frame discarded")


    def start(self) -> None:
        self.postprocess_worker.start()
        self.parallax_worker.start()
        self.preprocess_worker.start()
        print("Pipeline started")

    def queue_job(self, frame:Any, frame_nr:int) -> None:
        self.preprocess_worker.add_job(PreprocessJob(frame, frame_nr))

    def stop(self):
        self.postprocess_worker.stop()
        self.parallax_worker.stop()
        self.preprocess_worker.stop()



