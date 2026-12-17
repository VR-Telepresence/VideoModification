from collections import deque


class LatencyAverager:
    def __init__(self):
        self.__sum = 0.0
        self.__COUNT = 10.0
        self.__last_results = deque()

    def add_number(self, n):
        if len(self.__last_results) == self.__COUNT:
            self.__sum -= self.__last_results.popleft()
        self.__last_results.append(n)
        self.__sum += n

    def average(self):
        return self.__sum / len(self.__last_results)
