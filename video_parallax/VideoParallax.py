import sys
import time
import traceback
from typing import Final

import cv2
import numpy as np
import NDIlib as ndi

from video_parallax.gpu_manager import GPUManager
from video_parallax.spout_sender import UnitySpoutSender
from video_parallax.server.posetracker_server import PoseServer
from video_parallax.server.segmentation_server import SegmentationServer
from video_parallax.camera_manager import CameraManager
from video_parallax.detection import create_detector
from video_parallax.pipeline import Pipeline
from video_parallax.performance_tracking.time_measuring import TotalMeasurement
from video_parallax.server.settings_server import SettingsServer
import parameters as params

sys.setswitchinterval(0.0005)

def build_detector(args):
    if args.detector == "none":
        return None
    only = tuple(s.strip() for s in args.only.split(","))
    return create_detector(args.detector, only=only, conf=args.det_conf, imgsz=args.det_imgsz)



class VideoParallax:
    """
    This is the main class of the video parallax program. It contains the main loop of the program.
    """
    def __init__(self, parallax_model, args, pose_dims, width, height):
        detector = build_detector(args)
        self.settings_server = SettingsServer()
        self.__segmentation_server = (
            SegmentationServer(detector=detector) if detector is not None else None
        )
        self.pose_server = PoseServer()

        spout_sender = UnitySpoutSender("PVSNetStream")

        if params.DEVICE == "cuda":
            gpu_manager = GPUManager()
        else:
            gpu_manager = None

        self.pipeline0 = Pipeline(pose_dims, parallax_model, detector, width, height, self.settings_server, self.pose_server, self.__segmentation_server, spout_sender, gpu_manager, self.update_display_frame)
        self.pipeline1 = Pipeline(pose_dims, parallax_model, detector, width, height, self.settings_server, self.pose_server, self.__segmentation_server, spout_sender, gpu_manager, self.update_display_frame)
        self.pipelines = [self.pipeline0, self.pipeline1]




        self.camera_manager = CameraManager()
        self.display_frame = None

    def update_display_frame(self, frame):
        self.display_frame = frame

    def create_parallax_with_cam(self):
        self.pipeline0.start()
        self.pipeline1.start()
        pipeline_index = 0
        frame_nr = 1
        try:
            while True:
                pipline = self.pipelines[pipeline_index]
                if self.settings_server.settings_were_updated():
                    pipline.update_pipeline()

                    self.settings_server.finished_updating()

                frame = self.camera_manager.get_next_frame()
                TotalMeasurement.frame_is_read(frame_nr, pipeline_index)
                pipline.queue_job(frame, frame_nr)

                display_frame = self.display_frame
                if display_frame is not None:
                    cv2.imshow("Parallax", display_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                TotalMeasurement.write_summary()
                frame_nr += 1
                pipeline_index = (pipeline_index +1) % len(self.pipelines)

        finally:
            self.camera_manager.stop_camera()
            self.pipeline0.stop()
            cv2.destroyAllWindows()
            if self.pipeline0.spout_sender is not None:
                self.pipeline0.spout_sender.close()

