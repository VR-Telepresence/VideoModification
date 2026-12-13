import torch
from torch import Tensor


class ImageConverter:
    """Helper class for image conversions between image types needed by the program."""

    @staticmethod
    def model_image_to_frame(image: Tensor) -> Tensor:
        """
        converts a normalized "[C, H, W]-RGB" tensor to a non normalized "[H, W, C]-BGR" tensor

            C: stands for channels, and RGB/BGR for the order of the channels

            H: height of the image

            W: width of the image

        Parameters
        ----------
        image: normalized [C, H, W]-RGB Tensor

        Returns
        ----------
        :return: [H, W, C]-BGR Tensor
        """

        formatted_tensor = (image
                            .clamp(0, 1)
                            .mul(255)
                            .to(torch.uint8)  # UInt8 on GPU
                            .permute(1, 2, 0)  # [C, H, W] -> [H, W, C]
                            .flip(-1)  # RGB -> BGR
                            )
        return formatted_tensor


    @staticmethod
    def frame_to_model_image(image: Tensor) -> Tensor:
        """
        converts a "[H, W, C]-BGR" Image to a normalized  "[C, H, W]-RGB" Frame

            C: stands for channels, and RGB/BGR for the order of the channels

            H: height of the image

            W: width of the image

        Parameters
        ----------
        image: [H, W, C]-BGR Tensor

        Returns
        ----------
        :return: normalized [C, H, W]-RGB Tensor
        """

        image = image.div(255).clamp(0, 1)  # normalizes image: [0,255] -> [0,1]
        image = image.permute(2, 0, 1)  # HWC -> CHW
        image = image[[2, 1, 0], :, :]  # reorganizes the channels: BGR -> RGB
        return image