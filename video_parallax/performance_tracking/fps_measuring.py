import queue
from collections import deque
from datetime import datetime, timedelta


class FPSMeasuring:
    def __init__(self):
        self.__fps = 0.0
        self.__last_result = None
        self.__last_result_timestamps = deque()

    def result_created(self):
        now = datetime.now()

        if self.__last_result is not None:
            timediff = (now - self.__last_result).total_seconds()

            if timediff > 0:
                self.__fps = 1.0 / timediff

        self.__last_result = now
        self.__last_result_timestamps.append(now)

    def avg_fps(self):
        cutoff = datetime.now() - timedelta(seconds=1)

        while (
            self.__last_result_timestamps
            and self.__last_result_timestamps[0] < cutoff
        ):
            self.__last_result_timestamps.popleft()

        return len(self.__last_result_timestamps)

    def get_fps(self):
        return self.__fps