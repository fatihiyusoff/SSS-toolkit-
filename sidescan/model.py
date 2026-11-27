"""Format-independent data model for side scan sonar pings."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

DEFAULT_SOUND_SPEED = 1500.0  # m/s


@dataclass
class Ping:
    """One channel of one ping, e.g. the port side of ping 1234 on the 400 kHz subsystem.

    ``samples`` are linear amplitudes (float32). Units depend on the source: JSF samples are
    scaled by the file's weighting factor (volts at the ADC); XTF samples are the raw stored
    values unless the sonar type carries a weight. Treat them as relative amplitude.
    """

    ping_number: int
    side: str  # "port" | "stbd" | "sbp" | "other"
    stream: str  # groups the channels of one sonar/frequency, e.g. "sub20" or "f400"
    time: float  # UTC epoch seconds (NaN if the file has no usable time)
    samples: np.ndarray  # 1-D float32
    range_start_m: float  # slant range of samples[0]
    range_step_m: float  # slant range spacing between samples
    frequency_hz: Optional[float] = None
    lat: Optional[float] = None  # degrees; only if the file carries geographic coordinates
    lon: Optional[float] = None
    x: Optional[float] = None  # metres; only if the file carries projected coordinates
    y: Optional[float] = None
    heading_deg: Optional[float] = None
    pitch_deg: Optional[float] = None
    roll_deg: Optional[float] = None
    altitude_m: Optional[float] = None  # sonar height above seabed, as reported by the sonar
    depth_m: Optional[float] = None  # sonar depth below surface
    sound_speed: float = DEFAULT_SOUND_SPEED
    layback_m: Optional[float] = None
    meta: dict = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def slant_range_m(self) -> np.ndarray:
        return self.range_start_m + self.range_step_m * np.arange(self.n_samples, dtype=np.float64)

    @property
    def max_range_m(self) -> float:
        return self.range_start_m + self.range_step_m * max(self.n_samples - 1, 0)
