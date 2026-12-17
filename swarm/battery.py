"""Simple multirotor battery model: when to stop searching and fly home."""
from __future__ import annotations

from dataclasses import dataclass


def power(airspeed: float) -> float:
    """Power draw relative to hovering in still air; flying into the wind costs more."""
    return 1.0 + 0.004 * airspeed ** 2


@dataclass
class Battery:
    endurance_s: float  # hover time on a full charge in still air
    charge: float = 1.0  # fraction left

    def use(self, dt: float, airspeed: float) -> None:
        self.charge = max(0.0, self.charge - dt * power(airspeed) / self.endurance_s)

    def needed_to_return(self, distance: float, descent: float, speed: float, wind: float,
                         margin: float = 1.25, floor: float = 0.05) -> float:
        """Charge needed to fly `distance` home and descend, assuming a headwind all the way."""
        seconds = distance / speed + abs(descent) / 1.5 + 8.0
        return margin * seconds * power(speed + wind) / self.endurance_s + floor

    def time_left(self, airspeed: float, keep: float = 0.0) -> float:
        """Seconds of flight before the charge falls to `keep`."""
        return max(0.0, self.charge - keep) * self.endurance_s / power(airspeed)
