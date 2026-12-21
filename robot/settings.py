"""The mission settings: one JSON file, read once.

Modules that need a value take it from here instead of carrying their own copy, so the whole behaviour of the robot can be read
in one place: deciding/config/mission.json.
"""

import copy
import json

from robot.paths import MISSION

SETTINGS = json.loads(MISSION.read_text())


def mission_settings() -> dict:
    """A private copy of the settings for one mission."""
    return copy.deepcopy(SETTINGS)
