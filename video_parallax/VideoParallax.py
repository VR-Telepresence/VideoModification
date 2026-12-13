import sys
import time
import traceback
from typing import Final

import cv2
import numpy as np
import NDIlib as ndi

from video_parallax.camera_manager import CameraManager
from video_parallax.detection import create_detector
from video_parallax.pipeline import Pipeline
from video_parallax.performance_tracking.time_measuring import TotalMeasurement
from video_parallax.server.settings_server import SettingsServer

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
        self.pipeline = Pipeline(pose_dims, parallax_model, detector, width, height, self.settings_server)
        self.camera_manager = CameraManager()

    def create_parallax_with_cam(self):
        self.pipeline.start()
        frame_nr = 1
        try:
            while True:
                if self.settings_server.settings_were_updated():
                    self.pipeline.update_pipeline()
                    self.settings_server.finished_updating()

                frame = self.camera_manager.get_next_frame()
                self.pipeline.queue_job(frame, frame_nr)

                display_frame = self.pipeline.display_frame
                if display_frame is not None:
                    cv2.imshow("Parallax", display_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                TotalMeasurement.write_summary()
                frame_nr += 1
                
        finally:
            self.camera_manager.stop_camera()
            self.pipeline.stop()
            cv2.destroyAllWindows()
            if self.pipeline.spout_sender is not None:
                self.pipeline.spout_sender.close()

