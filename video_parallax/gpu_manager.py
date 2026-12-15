import torch

from video_parallax.logger import get_logger


class Gpu:

    def __init__(self, i):
        self.stream = torch.cuda.Stream(device=i)


class GPUManager:
    """ Responsible for managing multiple GPUs and distributing free or ideal gpu"""
    def __init__(self):
        self.logger = get_logger("GPU")

        self.gpus:list[Gpu] = list()
        self.__setup_gpus()
        self.__parallax_counter = 0
        
    def __setup_gpus(self):
        if len(self.gpus)!= 0:
            raise Exception("Gpu streams already setup")
        for i in range(torch.cuda.device_count()):
            self.logger.warning(f"GPU #{i} setup")
            self.gpus.append(Gpu(i))

    def __gpu_is_available(self, gpu:Gpu):
        return gpu.stream.query()

    def __gpu_for_parallax(self):
        self.__parallax_counter+=1
        gpu = self.gpus[self.__parallax_counter%len(self.gpus)]
        self.logger.warn(gpu.stream)
        return gpu

    def get_stream(self):
        return self.__gpu_for_parallax().stream






