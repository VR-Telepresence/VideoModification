import asyncio
import json
import logging
import threading

import websockets

from video_parallax.detection import create_detector
from video_parallax.detection.detector_base import BaseDetector
from video_parallax.server.base_websocket_server import BaseWebsocketServer


class SegmentationServer(BaseWebsocketServer):
    __HOST = "0.0.0.0"
    __PORT = 8767

    def __init__(
        self,
        detector="yolo",
        weights: str = "yolo26n-seg.pt",
        classes: tuple[str, ...] = ("person",),
        conf: float = 0.25,
        imgsz: int = 256,
        **detector_kw,
    ):
        self._logger = logging.getLogger(self.__class__.__name__)
        self._weights = weights
        self._classes = classes
        self._conf = conf
        self._imgsz = imgsz
        self._frame = None
        self._frame_id = 0
        self._detector_kw = detector_kw
        self._lock = threading.Lock()
        self._detector = None

        self.update_detector(detector)
        super().__init__(host=self.__HOST, port=self.__PORT, name="Segmentation-Server")

    def update_detector(self, detector: None|str|BaseDetector):
        if detector is None or detector == "none":
            self._detector = None
        elif isinstance(detector, str):
            self._detector = create_detector(detector, weights=self._weights, only=self._classes,
                                             conf=self._conf, imgsz=self._imgsz, **self._detector_kw)
        else:
            self._detector = detector

    def update_frame(self, frame):
        frame = frame.copy()
        with self._lock:
            self._frame = frame
            self._frame_id += 1

    def _process(self, frame, frame_id):
        h, w = frame.shape[:2]
        detections = self._detector.infer(frame) if self._detector is not None else []
        return json.dumps({
            "type": "segmentation",
            "frame_id": frame_id,
            "objects": [d.to_dict(w, h) for d in detections],
        })

    async def _handler(self, websocket):
        print(f"[{self._name}] Client connected: {websocket.remote_address}")
        last_sent = -1
        try:
            while True:
                with self._lock:
                    frame, fid = self._frame, self._frame_id

                if frame is None or fid == last_sent:
                    await asyncio.sleep(0.002)
                    continue

                payload = await asyncio.to_thread(self._process, frame, fid)
                last_sent = fid
                await websocket.send(payload)
        except websockets.exceptions.ConnectionClosed:
            print(f"[{self._name}] Client disconnected.")
        except Exception:
            self._logger.exception(f"[{self._name}] Handler Error")