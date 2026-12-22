"""
robot.py  -  the robot model: D-H table, forward kinematics, inverse kinematics
Robot type: 5-DOF  R-R-P-R-R  "telescopic arm" (similar idea to the Stanford arm)

  joint 1  R  base yaw          - turns the whole arm about the vertical axis
  joint 2  R  shoulder          - tilts link 2 (and the telescopic link) up / down
  joint 3  P  link extension    - the telescopic link slides in and out   (PRISMATIC)
  joint 4  R  wrist pitch       - bends the gripper so it points straight down
  joint 5  R  wrist roll        - spins the gripper so the box lines up with the shelf

Standard (distal) Denavit-Hartenberg convention:
  T(i-1 -> i) = Rz(theta) * Tz(d) * Tx(a) * Rx(alpha)
"""
import numpy as np
import config as C

D2R = np.pi / 180


def dh_transform(theta, d, a, alpha):
    """4x4 homogeneous transform for one D-H row (standard convention)."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ])


class TelescopicArm:
    # D-H table.  For each joint: type, theta, d, a, alpha, offset.
    # The joint variable q replaces theta (revolute 'R') or d (prismatic 'P');
    # 'offset' is added to q so that q has a friendly meaning
    # (e.g. q2 = 0 means the arm is horizontal instead of pointing straight up).
    def __init__(self):
        self.dh = [
            # type theta  d              a    alpha        offset
            ("R",  0.0,  C.BASE_HEIGHT, 0.0,  np.pi / 2,   0.0),
            ("R",  0.0,  0.0,           0.0, -np.pi / 2,  -np.pi / 2),
            ("P",  0.0,  0.0,           0.0, -np.pi / 2,   0.0),
            ("R",  0.0,  0.0,           0.0,  np.pi / 2,   0.0),
            ("R",  0.0,  C.TOOL_LENGTH, 0.0,  0.0,         0.0),
        ]
        self.limits = np.array([
            np.array(C.Q1_LIMITS) * D2R,
            np.array(C.Q2_LIMITS) * D2R,
            np.array(C.Q3_LIMITS),
            np.array(C.Q4_LIMITS) * D2R,
            np.array(C.Q5_LIMITS) * D2R,
        ])

    #  FK
    def fk_all(self, q):
        """Return list of 6 transforms: base frame 0 and frames 1..5.
        Frame 5's origin is the gripper tip (end effector)."""
        T = np.eye(4)
        frames = [T]
        for qi, (jt, theta, d, a, alpha, off) in zip(q, self.dh):
            if jt == "R":
                theta = qi + off
            else:
                d = qi + off
            T = T @ dh_transform(theta, d, a, alpha)
            frames.append(T)
        return frames

    def fk(self, q):
        """End-effector pose (4x4)."""
        return self.fk_all(q)[-1]

    #  IK
    def ik(self, p, yaw):
        """Closed-form inverse kinematics.
        p   = desired gripper-tip position (x, y, z)
        yaw = desired heading of the gripper (and the box it holds) in radians,
              with the gripper always pointing straight DOWN.
        Returns joint vector q (rad, rad, m, rad, rad)."""
        x, y, z = p
        # 1) gripper points down, so the wrist centre sits TOOL_LENGTH above the tip
        wx, wy, wz = x, y, z + C.TOOL_LENGTH
        # 2) base yaw: look at the wrist centre from above
        q1 = np.arctan2(wy, wx)
        # 3) in the vertical plane of the arm: r = horizontal reach, h = height above shoulder
        r = np.hypot(wx, wy)
        h = wz - C.BASE_HEIGHT
        q2 = np.arctan2(h, r)          # shoulder (elevation) angle
        q3 = np.hypot(r, h)            # prismatic extension = straight-line distance shoulder->wrist
        # 4) wrist pitch: the arm is at elevation q2, gripper must be at -90 deg
        q4 = q2 + np.pi / 2
        # 5) wrist roll: find the heading the gripper would have with q5 = 0,
        #    then turn by the difference. The tool z-axis points DOWN, so a
        #    positive q5 turns the heading clockwise (seen from above) -> minus sign.
        q = np.array([q1, q2, q3, q4, 0.0])
        x5 = self.fk(q)[:3, 0]
        heading0 = np.arctan2(x5[1], x5[0])
        q[4] = wrap(heading0 - yaw)
        return q

    def within_limits(self, q):
        return bool(np.all(q >= self.limits[:, 0] - 1e-9) and np.all(q <= self.limits[:, 1] + 1e-9))

    def dh_table_text(self, q=None):
        rows = ["joint | type | theta        | d             | a | alpha"]
        names = ["q1", "q2 - 90deg", "0", "q4", "q5"]
        ds = [f"{C.BASE_HEIGHT:.2f}", "0", "q3", "0", f"{C.TOOL_LENGTH:.2f}"]
        for i, (jt, theta, d, a, alpha, off) in enumerate(self.dh):
            rows.append(f"  {i+1}   |  {jt}   | {names[i]:<12} | {ds[i]:<13} | 0 | {alpha/D2R:+.0f}deg")
        return "\n".join(rows)


def wrap(a):
    """Wrap an angle to [-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


if __name__ == "__main__":
    # Self-test: IK followed by FK must give back the same point, gripper pointing down
    arm = TelescopicArm()
    print(arm.dh_table_text())
    rng = np.random.default_rng(1)
    worst = 0
    for _ in range(2000):
        p = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0, 1.3)])
        yaw = rng.uniform(-np.pi, np.pi)
        q = arm.ik(p, yaw)
        T = arm.fk(q)
        err = np.linalg.norm(T[:3, 3] - p)
        err += np.linalg.norm(T[:3, 2] - [0, 0, -1])
        err += abs(wrap(np.arctan2(T[1, 0], T[0, 0]) - yaw))
        worst = max(worst, err)
    print(f"IK -> FK round trip, worst error over 2000 random targets: {worst:.2e}")
