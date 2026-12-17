from datetime import datetime


class LatencyMeasuring:
    def __init__(self):
        self.__start_time = None

    def start(self):
        self.__start_time = datetime.now()

    def timediff_seconds(self):
        now = datetime.now()
        return (now - self.__start_time).total_seconds()


    def print_timediff(self):
        #print(f"latency: {self.timediff_seconds()}")
        pass
