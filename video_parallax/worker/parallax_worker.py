import copy
import logging
import threading
from dataclasses import dataclass
from queue import  Queue
from typing import override, Any, Callable

import numpy as np
import torch
from numpy._typing import NDArray
from torch import Tensor

from video_parallax.image_converter import ImageConverter
from video_parallax.gpu_manager import GPUManager
from video_parallax.worker.base_worker import BaseWorker
from video_parallax.performance_tracking.time_measuring import TotalMeasurement
from video_parallax.worker.base_worker import Job
import parameters as params


@dataclass(frozen=True, slots=True)
class ParallaxJob(Job):
    img:torch.Tensor
    pos:torch.Tensor
    frame_nr:int
    ready_event:torch.Event
    stream:torch.cuda.Stream|None

@dataclass(frozen=True, slots=True)
class ParallaxResult(Job):
    frame:Any
    frame_nr: int

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

class ParallaxWorker(BaseWorker[ParallaxJob]):
    def __init__(self, model, width, height, handle_result_fn:Callable[[ParallaxResult],None]):
        super().__init__(self.__class__.__name__, Queue(1), handle_result_fn)
        self.__model = model
        self.__handle_result_fn = handle_result_fn

        self._cpu_frame = torch.empty(
            (height, width, 3),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=torch.cuda.is_available()
        )


        self.models = {
        }

        if torch.cuda.device_count() > 0:
            self.models.update({0: copy.deepcopy(model).to("cuda:0").eval()})
        if torch.cuda.device_count() > 1:
            self.models.update({1: copy.deepcopy(model).to("cuda:1").eval()})


    @override
    def _handle_job(self, job: ParallaxJob):
        if job.stream == None:
            self.__do_inference(job)
        else:
            self.__do_inference_gpu(job)


    def __do_inference_gpu(self, job: ParallaxJob):
        stream = job.stream
        with torch.cuda.stream(stream):
            logger.debug(f"""
                        {threading.current_thread().name},
                        "CUDA stream:",
                        {torch.cuda.current_stream().cuda_stream}"""
                         )

            stream.wait_event(job.ready_event)

            # Track input tensors' use on this stream
            job.img.record_stream(stream)
            job.pos.record_stream(stream)

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)

            self.__do_inference(job)

            end.record(stream)

            TotalMeasurement.parallax.add_cuda_measurement(job.frame_nr, start, end)




    def __do_inference(self, job: ParallaxJob):
        TotalMeasurement.parallax.start(job.frame_nr)

        img = job.img
        pos = job.pos

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        stream = job.stream

        start.record(stream)

        with torch.inference_mode():
            # Model output: [1, 3, H, W], Float32 RGB, CUDA

            device_index = job.stream.device.index

            model = self.models[device_index]

            props = torch.cuda.get_device_properties(device_index)

            print(f"\n========== FRAME {job.frame_nr} ==========")
            print(f"Worker:       {threading.current_thread().name}")
            print(f"Stream:       {stream}")
            print(f"Stream device:{stream.device}")
            print(f"Current GPU:  {torch.cuda.current_device()}")
            print(f"GPU name:     {props.name}")
            print(f"GPU UUID:     {props.uuid}")
            print(f"GPU PCI ID:   {props.pci_bus_id}")
            print(f"Model device: {next(model.parameters()).device}")
            print(f"Input device: {job.img.device}")
            print("==========================================\n")

            logger.warning(
                f" {job.frame_nr} Model device: {next(model.parameters()).device}"
            )


            predicted_imgs = model(img, pos) # [1, 3, H, W]
            predicted_img = predicted_imgs[0] # [3, H, W]



            frame_tensor = ImageConverter.model_image_to_frame(predicted_img)



        # Transfer only the final frame, saving around 0.5ms of 57ms total
        self._cpu_frame.copy_(frame_tensor, non_blocking=True)

        end.record(stream)

        end.synchronize()

        elapsed = start.elapsed_time(end)

        logger.warning(
            f"Frame {job.frame_nr} | "
            f"GPU {stream.device} | "
            f"Inference: {elapsed:.2f} ms"
        )

        # Wait until the transfer has finished
        if frame_tensor.is_cuda:
            torch.cuda.current_stream().synchronize()

        predicted_frame = self._cpu_frame.numpy().copy()

        TotalMeasurement.parallax.end(job.frame_nr)

        self.__handle_result_fn(ParallaxResult(predicted_frame, job.frame_nr))
