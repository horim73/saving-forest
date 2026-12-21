"""Two small watchers for the moments around the first touch: is the arm still enough to start, and are both pads on the can?"""

SAMPLE_GAP = 0.0041  # s, longest time between two readings
FORCE_MAX, FORCE_SUM_MAX, FORCE_LONG = 21.087363, 40.0, 10.543682  # N; the last one for at most five steps in a row
GRIP_MIN = 0.8065413104354491  # N on each pad that counts as holding
TOOL_ERROR, TOOL_STILL = 0.001, 0.005  # m, m/s
SLIP_MAX, SLIP_SPEED_MAX = 0.002, 0.005  # m, m/s

NO_CONTACT = "no contact along the whole approach line"
SUPPORT_LOST = "the can left the fixed pad"


class Steady:
    """Has a condition held without a break for some time? `slack` allows for rounding in the simulation clock."""

    def __init__(self, hold_s, slack=1e-10):
        self.least_s, self.since = hold_s - slack, None

    def __call__(self, t, condition):
        self.since = (t if self.since is None else self.since) if condition else None
        return self.since is not None and t - self.since >= self.least_s


class ReadyWatch:
    """The arm stands at the start of the approach, jaw open, nothing touched, quiet for 0.1 s."""

    TIMEOUT = 2.0

    def __init__(self):
        self.started, self.steady = None, Steady(0.1)

    def update(self, t, tool_error, tool_speed, jaw_error):
        self.started = t if self.started is None else self.started
        if t - self.started >= self.TIMEOUT:
            raise RuntimeError("the arm did not come to rest above the can")
        return self.steady(t, tool_error <= TOOL_ERROR and abs(jaw_error) <= 0.1 and tool_speed <= TOOL_STILL)


class ContactSearch:
    """SEEK: creep forward until the fixed pad touches. CLOSE: wait until both pads hold. READY: they do."""

    SPEED, TIMEOUT, CLOSE_TIMEOUT = 0.0009, 24.0, 2.5
    LAPSE_MAX, MOVING_PAD_ALONE_MAX = 1.0, 0.1  # s without the fixed pad: in total, and in one go once the other pad touched

    def __init__(self, start, end):
        self.offset, self.end = start, end
        self.phase, self.started, self.last, self.close_started = "SEEK", None, None, None
        self.holding = Steady(0.1)
        self.moving_pad_seen, self.lapse, self.run = False, 0.0, 0.0

    def update(self, t, fixed, moving, tool_speed, jaw_error):
        """Pad forces in newtons. Returns SEEK, CLOSE or READY; raises when the attempt has failed."""
        dt = 0.0 if self.last is None else t - self.last
        self.last = t
        self.started = t if self.started is None else self.started
        self.moving_pad_seen |= moving > 0
        self.run = 0.0 if fixed > 0 else self.run
        if t - self.started >= self.TIMEOUT:
            raise RuntimeError("the search for contact took too long")
        if self.phase == "SEEK":
            if abs(jaw_error) > 0.1:
                raise RuntimeError("the jaw is not open")
            if moving > 0 and fixed <= 0:
                raise RuntimeError("the moving pad touched first")
            if fixed > 0:
                self.phase, self.close_started = "CLOSE", t
            elif self.offset >= self.end:
                raise RuntimeError(NO_CONTACT)
            else:
                self.offset = min(self.end, self.offset + self.SPEED * dt)
            return self.phase
        if fixed <= 0:  # a light touch may flicker for a moment
            self.lapse, self.run = self.lapse + dt, self.run + dt
            alone = self.moving_pad_seen and self.run > self.MOVING_PAD_ALONE_MAX
            if self.lapse > self.LAPSE_MAX or alone:
                raise RuntimeError(SUPPORT_LOST)
        if t - self.close_started > self.CLOSE_TIMEOUT:
            raise RuntimeError("the pads did not close on the can in time")
        if self.holding(t, min(fixed, moving) >= GRIP_MIN and tool_speed <= TOOL_STILL):
            self.phase = "READY"
        return self.phase

