from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class FrameTracker:
    nr: int
    read_time:datetime
    pipeline_id: int
