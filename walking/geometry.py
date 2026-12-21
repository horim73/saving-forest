"""Small plane-geometry helpers shared by the walking code. A pose is (x, y, heading)."""

import math


def wrap(a):
    """Angle in [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def fwd(pose, local):
    """Point given as (forward, left) of a pose -> world point."""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    return x + c * local[0] - s * local[1], y + s * local[0] + c * local[1]


def relative(pose, can_xy, axis_yaw):
    """Can centre and axis direction seen from the trunk: (forward, left, angle in [-pi/2, pi/2])."""
    x, y, th = pose
    dx, dy = can_xy[0] - x, can_xy[1] - y
    c, s = math.cos(th), math.sin(th)
    psi = wrap(axis_yaw - th)
    psi = wrap(psi + math.pi) if abs(psi) > math.pi / 2 else psi
    return c * dx + s * dy, -s * dx + c * dy, psi


def in_box(p, box, margin=0.0):
    return box[0] - margin <= p[0] <= box[2] + margin and box[1] - margin <= p[1] <= box[3] + margin


def seg_point_clearance(a, b, p):
    """Distance from point p to the straight walk a -> b."""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    f = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    return math.hypot(ax + f * dx - p[0], ay + f * dy - p[1])


def seg_box_clearance(a, b, box):
    """Distance from an axis-aligned box to the straight walk a -> b, sampled every centimetre."""
    n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.01) + 1)
    best = 1e9
    for k in range(n):
        f = k / (n - 1)
        x, y = a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
        dx = max(box[0] - x, 0.0, x - box[2])
        dy = max(box[1] - y, 0.0, y - box[3])
        best = min(best, math.hypot(dx, dy))
    return best


def lane_targets(goal, robot_pose, nominal, stages=(1.0, 0.4)):
    """A lane is a short straight run-up that ends at `goal` with the right heading.

    The robot first walks to the start of the lane (stages[0] metres before the goal), then through the remaining stages. All
    targets are points that must end up at `nominal` in front of the trunk.
    """
    gx, gy, th = goal
    c, s = math.cos(th), math.sin(th)
    P = (gx - stages[0] * c, gy - stages[0] * s)
    h = math.atan2(P[1] - robot_pose[1], P[0] - robot_pose[0])
    first = fwd((P[0], P[1], h), nominal)
    rest = [fwd((gx - L * c, gy - L * s, th), nominal) for L in stages[1:]]
    return dict(prelane=P, targets=[first] + rest, final=fwd(goal, nominal), heading=th)


def can_goal(can_xy, axis_yaw, robot_yaw, goal_rel):
    """Where to stand so that a can lies at goal_rel = (forward, left, angle); the can end nearer to robot_yaw is used."""
    x_s, y_s, psi_s = goal_rel
    u = axis_yaw if abs(wrap(axis_yaw - robot_yaw)) <= math.pi / 2 else wrap(axis_yaw + math.pi)
    th = wrap(u - psi_s)
    c, s = math.cos(th), math.sin(th)
    return (can_xy[0] - (c * x_s - s * y_s), can_xy[1] - (s * x_s + c * y_s), th)


def undock_target(pose, ahead, lateral, box, away):
    """A point `ahead` of the docked robot, shifted `away` metres from the station so that a sideways drift cannot touch it."""
    x, y = fwd(pose, (ahead, lateral))
    th = pose[2]
    nx, ny = -math.sin(th), math.cos(th)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = 1.0 if nx * (pose[0] - cx) + ny * (pose[1] - cy) >= 0 else -1.0
    return x + side * away * nx, y + side * away * ny
