"""
planner.py  -  turns "pick box i, place on shelf i" into smooth joint motion

The planner outputs, for every animation frame:
   q        joint values
   phase    a text label of what the robot is doing
   boxes    the 4x4 pose of every box (boxes ride with the gripper when held)
"""
import numpy as np
import config as C
from robot import TelescopicArm, wrap, D2R


def quintic(n):
    """n samples of the quintic time-scaling s in [0, 1]."""
    t = np.linspace(0, 1, n)
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def frames_for(seconds):
    return max(2, int(round(seconds * C.FPS)))


def yaw_matrix(x, y, z, yaw):
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [x, y, z]
    return T


class Planner:
    def __init__(self, arm: TelescopicArm):
        self.arm = arm
        self.q_list, self.phase_list, self.box_list, self.held_list = [], [], [], []
        self.q = np.array([C.HOME_Q[0] * D2R, C.HOME_Q[1] * D2R, C.HOME_Q[2],
                           C.HOME_Q[3] * D2R, C.HOME_Q[4] * D2R])
        # box poses: centre of each cube
        self.boxes = [yaw_matrix(x, y, C.BOX_SIZE / 2, yaw * D2R) for x, y, yaw in C.FLOOR_BOXES]
        self.held = None      # index of the box in the gripper, or None
        self.grip_offset = None
        self.target_list = []
        self.target = self.arm.fk(self.q)[:3, 3]   # where the gripper is heading (shown as a marker)

    # ---- bookkeeping: store one frame
    def _record(self, q, phase):
        self.q = np.array(q)
        if self.held is not None:  # a held box moves rigidly with the gripper
            self.boxes[self.held] = self.arm.fk(self.q) @ self.grip_offset
        self.q_list.append(self.q.copy())
        self.phase_list.append(phase)
        self.box_list.append([b.copy() for b in self.boxes])
        self.held_list.append(self.held)
        self.target_list.append(np.array(self.target).copy())

    def _check(self, q, phase):
        if not self.arm.within_limits(q):
            raise ValueError(f"Joint limit violated during '{phase}': "
                             f"{np.round(q, 3)}  -> change config.py")

    def best_yaw(self, p, yaw):
        """A cube looks identical every 90 deg, so try yaw, yaw+90, yaw+180, yaw+270
        and keep the one that needs the least wrist-roll change (and stays in limits)."""
        best = None
        for k in range(4):
            y = wrap(yaw + k * np.pi / 2)
            q = self.arm.ik(p, y)
            if not self.arm.within_limits(q):
                continue
            cost = abs(wrap(q[4] - self.q[4]))
            if best is None or cost < best[0]:
                best = (cost, y)
        if best is None:
            raise ValueError(f"Target {np.round(p, 3)} is out of reach -> change config.py")
        return best[1]

    # ---- motion primitives 
    def move_joint(self, q_goal, seconds, phase):
        self.target = self.arm.fk(q_goal)[:3, 3]
        q0 = self.q.copy()
        dq = np.array(q_goal) - q0
        dq[4] = wrap(dq[4])  # roll the short way round
        for s in quintic(frames_for(seconds))[1:]:
            q = q0 + s * dq
            self._check(q, phase)
            self._record(q, phase)

    def move_line(self, p_goal, yaw, seconds, phase):
        self.target = np.array(p_goal)
        p0 = self.arm.fk(self.q)[:3, 3]
        for s in quintic(frames_for(seconds))[1:]:
            q = self.arm.ik(p0 + s * (np.array(p_goal) - p0), yaw)
            self._check(q, phase)
            self._record(q, phase)

    def wait(self, seconds, phase):
        for _ in range(frames_for(seconds)):
            self._record(self.q, phase)

    def grip(self, i):
        self.held = i
        self.grip_offset = np.linalg.inv(self.arm.fk(self.q)) @ self.boxes[i]

    def release(self):
        self.held = None

    # ---- the whole task 
    def plan_task(self):
        self.wait(1.0, "Home position")
        for i, ((bx, by, byaw), (az, dist, h)) in enumerate(zip(C.FLOOR_BOXES, C.SHELVES)):
            n = i + 1
            # gripper tip touches the TOP of the box
            pick = np.array([bx, by, C.BOX_SIZE])
            a = az * D2R
            place = np.array([dist * np.cos(a), dist * np.sin(a), h + C.BOX_SIZE])
            up = np.array([0, 0, C.HOVER])
            pick_yaw = self.best_yaw(pick + up, byaw * D2R)

            self.move_joint(self.arm.ik(pick + up, pick_yaw), C.T_TRANSIT, f"Box {n}: move above box on floor")
            self.move_line(pick, pick_yaw, C.T_STRAIGHT, f"Box {n}: straight down (Cartesian IK)")
            self.wait(C.T_GRIP, f"Box {n}: closing gripper")
            self.grip(i)
            self.move_line(pick + up, pick_yaw, C.T_STRAIGHT, f"Box {n}: lift straight up")
            # place the box square to the shelf (grip offset is a multiple of 90 deg, so it stays square)
            place_yaw = self.best_yaw(place + up, a)
            self.move_joint(self.arm.ik(place + up, place_yaw), C.T_TRANSIT * 1.2,
                            f"Box {n}: carry to shelf {n} (h = {h:.2f} m)")
            self.move_line(place, place_yaw, C.T_STRAIGHT, f"Box {n}: lower onto shelf {n}")
            self.wait(C.T_GRIP, f"Box {n}: opening gripper")
            self.release()
            self.move_line(place + up, place_yaw, C.T_STRAIGHT, f"Box {n}: retreat up")
        home = np.array([C.HOME_Q[0] * D2R, C.HOME_Q[1] * D2R, C.HOME_Q[2],
                         C.HOME_Q[3] * D2R, C.HOME_Q[4] * D2R])
        self.move_joint(home, C.T_TRANSIT, "Return home")
        self.wait(1.5, "Task complete")
        return self.result()

    def plan_goto(self, target_name):
        """Short interactive move from the current pose to one named target."""
        self.q_list, self.phase_list, self.box_list, self.held_list = [], [], [], []
        self.target_list = []
        if target_name == "Floor":
            bx, by, byaw = C.FLOOR_BOXES[1]
            p, yaw = np.array([bx, by, C.BOX_SIZE]), byaw * D2R
        else:
            az, dist, h = C.SHELVES[int(target_name[-1]) - 1]
            a = az * D2R
            p, yaw = np.array([dist * np.cos(a), dist * np.sin(a), h + C.BOX_SIZE]), a
        up = np.array([0, 0, C.HOVER])
        yaw = self.best_yaw(p + up, yaw)
        self.move_joint(self.arm.ik(p + up, yaw), C.T_TRANSIT, f"Go to {target_name}")
        self.move_line(p, yaw, C.T_STRAIGHT, f"Reached {target_name}")
        self.wait(0.5, f"At {target_name}")
        return self.result()

    def result(self):
        return dict(q=np.array(self.q_list), phase=self.phase_list,
                    boxes=self.box_list, held=self.held_list, target=self.target_list)


if __name__ == "__main__":
    arm = TelescopicArm()
    plan = Planner(arm).plan_task()
    q = plan["q"]
    print(f"{len(q)} frames = {len(q)/C.FPS:.1f} s of motion")
    print("joint ranges used:")
    for j, name in enumerate(["q1 deg", "q2 deg", "q3 m", "q4 deg", "q5 deg"]):
        k = 1 if j == 2 else 1 / D2R
        print(f"  {name}: {q[:, j].min()*k:7.2f} .. {q[:, j].max()*k:7.2f}")
