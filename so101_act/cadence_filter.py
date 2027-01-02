"""Filter only LeRobot's per-cycle FPS warning during this rollout."""
import logging
import re
from contextlib import contextmanager

class CadenceFilter(logging.Filter):
    def __init__(self, percent):
        super().__init__()
        self.percent = percent
        self.hidden = 0

    def filter(self, record):
        if record.levelno != logging.WARNING or not self.percent:
            return True
        match = re.match(r"Control loop is running slower \(([0-9.]+) Hz\) than the target FPS \(([0-9.]+) Hz\)\.", record.getMessage())
        if not match:
            return True
        try:
            actual, target = map(float, match.groups())
        except ValueError:
            return True
        if target > 0 and actual * 100 >= target * (100 - self.percent):
            self.hidden += 1
            return False
        return True

@contextmanager
def cadence_warnings(percent):
    logger = logging.getLogger("lerobot.utils.cycle_timer")
    rule = CadenceFilter(percent)
    logger.addFilter(rule)
    try:
        yield
    finally:
        logger.removeFilter(rule)
        if rule.hidden:
            print(f"FPS warnings hidden: {rule.hidden} (tolerance {percent}%)", flush=True)
