"""Remember which can stood in the way of which other can."""

BLOCKED = ("lane_blocked_by_can", "other_can_within_reach")
MAX_REOPEN = 2


class RefusalMemory:
    """A can that could not be approached because of its neighbours is offered again when one of them has been collected."""

    def __init__(self):
        self.refused = {}

    def record(self, can_id, why, blockers):
        before = self.refused.get(can_id, dict(reopened=0))
        self.refused[can_id] = dict(before, why=why, blockers=sorted(blockers) if why in BLOCKED else [])

    def reopen(self, canmap, unreachable):
        """Take cans out of `unreachable` whose blocker is gone."""
        status = {c["id"]: c["status"] for c in canmap.cans}
        for can_id, r in self.refused.items():
            if can_id not in unreachable or status.get(can_id) != "seen" or r["reopened"] >= MAX_REOPEN:
                continue
            if any(status.get(b) in (None, "collected") for b in r["blockers"]):
                unreachable.discard(can_id)
                r["reopened"] += 1
                r["blockers"] = [b for b in r["blockers"] if status.get(b) == "seen"]

    def unblocks(self, can_id, unreachable):
        """How many refused cans would become reachable if this one were collected?"""
        return sum(can_id in r["blockers"] for other, r in self.refused.items() if other in unreachable)
