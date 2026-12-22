"""
main.py  -  dashboard for the pick-and-place robot
Run interactively:     python main.py
Save a video (mp4):    python main.py --save demo.mp4      (needs ffmpeg)

Screen layout
  top banner : project title, and the step the robot is doing now
  left       : 3D view of the robot, shelves and boxes (drag with the mouse to rotate)
  right      : one panel with
                 1) the D-H table (lecture column order a, alpha, d, theta) with live joint values
                 2) a joint table: type, current value and limits of every joint
                 3) the gripper position from forward kinematics
                 4) task progress: one square per box, filled in when the box is on its shelf
                 5) buttons
"""
import argparse
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.widgets import Button
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import config as C
from robot import TelescopicArm, D2R
from planner import Planner

# colours
BG = "white"
INK = "#1f2937"          # main text
MUTED = "#6b7280"        # secondary text
ACCENT = "#b91c1c"       # red: the target marker
BANNER = "#1e293b"       # dark top banner
HEAD = "#0e7490"         # section headings in the panel
PANEL = "#f8fafc"        # panel background
EDGE = "#e2e8f0"         # panel and table borders
WARN = "#fde68a"         # amber: joint close to its limit
LINK = "#0f766e"         # revolute links
PRISM = "#ea580c"        # the prismatic link (link 3)
TOOL = "#7c3aed"         # wrist + gripper

JOINTS = [# for the joint table
    ("J1 base", "R"), ("J2 shoulder", "R"), ("J3 link", "P"), ("J4 wrist bend", "R"), ("J5 wrist twist", "R")]

#  helpers
CUBE_CORNERS = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
CUBE_FACES = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]


def cuboid_faces(T, size):
    """The 6 faces of a box of dimensions size=(sx, sy, sz) placed at pose T (4x4)."""
    pts = (CUBE_CORNERS * size) @ T[:3, :3].T + T[:3, 3]
    return [pts[f] for f in CUBE_FACES]


def pose(x, y, z, yaw):
    """4x4 pose: position (x, y, z), turned by yaw about the vertical axis."""
    T = np.eye(4)
    T[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    T[:3, 3] = [x, y, z]
    return T


# the app
class Dashboard:
    def __init__(self, save_mode=False):
        self.arm = TelescopicArm()
        self.playing = True
        self.show_frames = False
        self.full_plan = Planner(self.arm).plan_task()
        self.use_plan(self.full_plan)

        self.fig = plt.figure(figsize=(14, 7.8), facecolor=BG)
        self.ax = self.fig.add_axes([-0.03, 0.0, 0.64, 0.90], projection="3d")
        self.build_banner()
        self.build_scene()
        self.build_robot()
        self.build_panel()
        if not save_mode:
            self.build_buttons()

    def use_plan(self, plan):
        """Switch to a new plan and work out when each box gets put down (for the progress squares)."""
        self.plan, self.i, self.trail = plan, 0, []
        held = plan["held"]
        self.placed_at = {held[k - 1]: k for k in range(1, len(held))
                          if held[k - 1] is not None and held[k] is None}

    # ================================================================ top banner
    def build_banner(self):
        f = self.fig
        f.add_artist(Rectangle((0, 0.915), 1, 0.085, transform=f.transFigure, color=BANNER, zorder=0))
        f.text(0.02, 0.962, "Telescopic pick-and-place robot  ·  R-R-P-R-R", fontsize=15,
               weight="bold", color="white", va="center")
        f.text(0.02, 0.932, "PDE4431 Coursework 2  ·  red × = where the gripper is heading (IK target)",
               fontsize=9, color="#cbd5e1", va="center")
        f.text(0.98, 0.968, "NOW", fontsize=8, color="#5eead4", weight="bold", ha="right", va="center")
        self.txt_phase = f.text(0.98, 0.938, "", fontsize=12.5, color="white", weight="bold",
                                ha="right", va="center")

    # 3D view
    def build_scene(self):
        ax = self.ax
        ax.set_facecolor(BG)
        ax.computed_zorder = False                   
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.set_pane_color((0.97, 0.97, 0.98, 1))
            a.label.set_color(MUTED)
            a.set_tick_params(colors=MUTED, labelsize=7)
        ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1); ax.set_zlim(0, 1.6)
        ax.set_box_aspect((2.2, 2.2, 1.6))           # 1 m looks the same on every axis
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
        ax.view_init(elev=22, azim=15)

        # floor grid
        for v in np.linspace(-1.1, 1.1, 12):
            ax.plot([v, v], [-1.1, 1.1], [0, 0], color="#e5e7eb", lw=0.7, zorder=0)
            ax.plot([-1.1, 1.1], [v, v], [0, 0], color="#e5e7eb", lw=0.7, zorder=0)
        # world axes at the origin (frame 0)
        for d, col, name in (((1, 0, 0), "r", "x0"), ((0, 1, 0), "g", "y0"), ((0, 0, 1), "b", "z0")):
            ax.plot([0, 0.3 * d[0]], [0, 0.3 * d[1]], [0, 0.3 * d[2]], color=col, lw=2, zorder=1)

        # shelves: a board on a post, labelled with its height
        for k, (az, dist, h) in enumerate(C.SHELVES):
            a = az * D2R
            cx, cy = dist * np.cos(a), dist * np.sin(a)
            board = cuboid_faces(pose(cx, cy, h - C.SHELF_T / 2, a), (C.SHELF_D, C.SHELF_W, C.SHELF_T))
            post = cuboid_faces(pose(cx + 0.12 * np.cos(a), cy + 0.12 * np.sin(a), (h - C.SHELF_T) / 2, a),
                                (0.04, 0.04, h - C.SHELF_T))
            ax.add_collection3d(Poly3DCollection(board + post, facecolor=C.SHELF_COLOUR,
                                                 edgecolor="#8b6b47", alpha=0.9, zorder=1))
            ax.text(cx, cy, h + 0.32, f"Shelf {k + 1}\n{h:.2f} m", color=INK, fontsize=8, ha="center")

        # pedestal
        ped = cuboid_faces(pose(0, 0, C.BASE_HEIGHT / 2 - 0.03, 0), (0.16, 0.16, C.BASE_HEIGHT - 0.06))
        ax.add_collection3d(Poly3DCollection(ped, facecolor="#9ca3af", edgecolor="#4b5563", zorder=1))

    def build_robot(self):
        """Create every moving object once, empty. update() only moves them."""
        ax = self.ax
        self.box_polys = []
        for col in C.BOX_COLOURS:
            p = Poly3DCollection([], facecolor=col, edgecolor="#1f2937", zorder=3)
            ax.add_collection3d(p)
            self.box_polys.append(p)
        self.ln_trail, = ax.plot([], [], [], color="#94a3b8", lw=1.2, ls=":", zorder=2)
        self.ln_sleeve, = ax.plot([], [], [], color=LINK, lw=10, solid_capstyle="butt", zorder=4)
        self.ln_rod, = ax.plot([], [], [], color=PRISM, lw=5, zorder=5)
        self.ln_tool, = ax.plot([], [], [], color=TOOL, lw=4, zorder=5)
        self.ln_finger = [ax.plot([], [], [], color=TOOL, lw=3, zorder=6)[0] for _ in range(2)]
        self.dots, = ax.plot([], [], [], "o", color="white", mec=INK, mew=1.5, ms=8, zorder=7)
        self.target, = ax.plot([], [], [], "x", color=ACCENT, ms=10, mew=2.5, zorder=8)
        self.labels = [ax.text(0, 0, 0, t, fontsize=8, color=INK, weight="bold", zorder=9)
                       for t in ("J1", "J2", "J3 (slides)", "J4+J5", "gripper")]
        self.triads = [[ax.plot([], [], [], color=c, lw=1.5, zorder=8)[0] for c in "rgb"] for _ in range(6)]

    # right-hand panel
    def build_panel(self):
        f = self.fig
        f.add_artist(Rectangle((0.605, 0.02), 0.38, 0.875, transform=f.transFigure,
                               facecolor=PANEL, edgecolor=EDGE, lw=1, zorder=0))

        def heading(y, text):
            f.add_artist(Rectangle((0.62, y - 0.012), 0.004, 0.024, transform=f.transFigure, color=HEAD))
            f.text(0.632, y, text, fontsize=9.5, color=HEAD, weight="bold", va="center")

        # 1) D-H table, lecture column order: Axis | a | alpha | d | theta
        heading(0.865, "D-H PARAMETERS  (standard convention, live values)")
        ax_dh = f.add_axes([0.62, 0.655, 0.35, 0.19]); ax_dh.axis("off")
        rows = [["1 (R)", "0", "+90°", f"{C.BASE_HEIGHT:.2f}", ""],
                ["2 (R)", "0", "−90°", "0", ""],
                ["3 (P)", "0", "−90°", "", "0°"],
                ["4 (R)", "0", "+90°", "0", ""],
                ["5 (R)", "0", "0°", f"{C.TOOL_LENGTH:.2f}", ""]]
        self.dh_table = ax_dh.table(cellText=rows, colLabels=["Axis (i)", "a (m)", "α", "d (m)", "θ"],
                                    loc="upper center", cellLoc="center")
        self.var_cells = {0: (1, 4), 1: (2, 4), 2: (3, 3), 3: (4, 4), 4: (5, 4)}   # where each q goes
        self.style_table(self.dh_table)
        for r, c in self.var_cells.values():
            self.dh_table[r, c].set_facecolor("#ecfeff")
            self.dh_table[r, c].get_text().set_color(HEAD)

        # 2) joint table: name | type | value now | limits
        heading(0.6, "JOINTS")
        ax_j = f.add_axes([0.62, 0.39, 0.35, 0.19]); ax_j.axis("off")
        rows = []
        for j, (name, jt) in enumerate(JOINTS):
            lo, hi = self.arm.limits[j]
            lim = f"{lo:.2f} … {hi:.2f} m" if jt == "P" else f"{lo / D2R:.0f}° … {hi / D2R:.0f}°"
            rows.append([name, "prismatic" if jt == "P" else "revolute", "", lim])
        self.joint_table = ax_j.table(cellText=rows, colLabels=["Joint", "Type", "Value", "Limits"],
                                      loc="upper center", cellLoc="center")
        self.style_table(self.joint_table)
        self.joint_table[3, 1].get_text().set_color(PRISM)            
        self.joint_table[3, 1].get_text().set_weight("bold")

        # 3) gripper position
        heading(0.335, "GRIPPER POSITION  (forward kinematics)")
        self.txt_xyz = f.text(0.632, 0.295, "", fontsize=11, family="monospace", color=INK, va="center")

        # 4) progress: one square per box
        heading(0.245, "PROGRESS")
        self.squares = []
        for k, col in enumerate(C.BOX_COLOURS):
            x = 0.632 + k * 0.075
            sq = Rectangle((x, 0.18), 0.022, 0.04, transform=f.transFigure,
                           facecolor="white", edgecolor=col, lw=2)
            f.add_artist(sq)
            f.text(x + 0.027, 0.20, f"Box {k + 1}", fontsize=9, color=INK, va="center")
            self.squares.append(sq)

    def style_table(self, table):
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.3)
        for (r, c), cell in table.get_celld().items():
            cell.set_edgecolor(EDGE)
            cell.set_facecolor("white")
            if r == 0:
                cell.set_facecolor(BANNER)
                cell.set_text_props(weight="bold", color="white")

    def build_buttons(self):
        rows = [[("Play / Pause", self.on_play), ("Restart task", self.on_restart),
                 ("D-H frames", self.on_frames)],
                [("Floor", lambda e: self.on_goto("Floor")), ("Shelf 1", lambda e: self.on_goto("Shelf 1")),
                 ("Shelf 2", lambda e: self.on_goto("Shelf 2")), ("Shelf 3", lambda e: self.on_goto("Shelf 3"))]]
        self.buttons = []
        for r, row in enumerate(rows):
            width = 0.35 / len(row) - 0.006
            for k, (label, callback) in enumerate(row):
                bax = self.fig.add_axes([0.62 + k * (width + 0.006), 0.095 - r * 0.06, width, 0.045])
                b = Button(bax, label, color="white" if r == 0 else "#ecfeff", hovercolor="#e2e8f0")
                b.label.set_fontsize(9); b.label.set_color(INK)
                for s in bax.spines.values():
                    s.set_edgecolor(EDGE)
                b.on_clicked(callback)
                self.buttons.append(b)

    # ================================================================ buttons
    def on_play(self, _):
        self.playing = not self.playing

    def on_restart(self, _):
        self.use_plan(self.full_plan)
        self.playing = True

    def on_frames(self, _):
        self.show_frames = not self.show_frames

    def on_goto(self, name):
        p = Planner(self.arm)
        p.q = self.plan["q"][self.i].copy()                  # start from where the robot is now
        p.boxes = [b.copy() for b in self.plan["boxes"][self.i]]
        self.use_plan(p.plan_goto(name))
        self.playing = True

    #  one frame
    def update(self, _frame):
        q = self.plan["q"][self.i]
        F = self.arm.fk_all(q)                       # forward kinematics: frames 0..5
        P = [T[:3, 3] for T in F]                    # their positions
        shoulder, wrist, tip = P[1], P[3], P[5]
        sleeve_end = shoulder + C.SLEEVE_LENGTH * F[2][:3, 2]   # z2 = sliding direction of the prismatic joint

        def line(artist, a, b):
            artist.set_data_3d([a[0], b[0]], [a[1], b[1]], [a[2], b[2]])

        # robot
        line(self.ln_sleeve, shoulder, sleeve_end)
        line(self.ln_rod, shoulder, wrist)
        line(self.ln_tool, wrist, tip)
        holding = self.plan["held"][self.i] is not None
        gap = C.BOX_SIZE * (0.55 if holding else 0.9)
        x5, z5 = F[5][:3, 0], F[5][:3, 2]
        for side, ln in zip((-1, 1), self.ln_finger):
            start = tip - 0.02 * z5 + side * gap * x5
            line(ln, start, start + 0.06 * z5)
        J = np.array([shoulder, wrist, tip])
        self.dots.set_data_3d(J[:, 0], J[:, 1], J[:, 2])

        #  joint labels follow the joints
        spots = [np.array([0.1, 0.1, C.BASE_HEIGHT * 0.5]), shoulder, (shoulder + wrist) / 2, wrist, tip]
        for lab, s in zip(self.labels, spots):
            dz = -0.12 if lab is self.labels[-1] else 0.04
            lab.set_position((s[0] + 0.04, s[1] + 0.04)); lab.set_3d_properties(s[2] + dz, "x")

        # target marker and trail
        t = self.plan["target"][self.i]
        self.target.set_data_3d([t[0]], [t[1]], [t[2]])
        self.trail = (self.trail + [tip.copy()])[-300:]
        tr = np.array(self.trail)
        self.ln_trail.set_data_3d(tr[:, 0], tr[:, 1], tr[:, 2])

        # boxes
        for poly, T in zip(self.box_polys, self.plan["boxes"][self.i]):
            poly.set_verts(cuboid_faces(T, (C.BOX_SIZE,) * 3))

        # D-H frames (button)
        for T, triad in zip(F, self.triads):
            for k, ln in enumerate(triad):
                if self.show_frames:
                    line(ln, T[:3, 3], T[:3, 3] + 0.12 * T[:3, k])
                else:
                    ln.set_data_3d([], [], [])

        # banner and panel
        self.txt_phase.set_text(self.plan["phase"][self.i])
        deg = lambda v: f"{int(round(v / D2R))}°"                    # radians -> whole degrees
        live = [f"q1 = {deg(q[0])}", f"q2−90° = {deg(q[1] - np.pi / 2)}", f"q3 = {q[2]:.2f}",
                f"q4 = {deg(q[3])}", f"q5 = {deg(q[4])}"]
        for j, (r, c) in self.var_cells.items():
            self.dh_table[r, c].get_text().set_text(live[j])
        for j in range(5):
            lo, hi = self.arm.limits[j]
            value = f"{q[j]:.3f} m" if j == 2 else f"{q[j] / D2R:.1f}°"
            cell = self.joint_table[j + 1, 2]
            cell.get_text().set_text(value)
            near_limit = min(q[j] - lo, hi - q[j]) < 0.1 * (hi - lo)   # within 10 % of a limit
            cell.set_facecolor(WARN if near_limit else "white")
        self.txt_xyz.set_text(f"x = {tip[0]:+.3f}   y = {tip[1]:+.3f}   z = {tip[2]:+.3f}  m")
        for k, sq in enumerate(self.squares):
            done = k in self.placed_at and self.i >= self.placed_at[k] and self.plan is self.full_plan
            sq.set_facecolor(C.BOX_COLOURS[k] if done else "white")
            sq.set_linewidth(3.5 if self.plan["held"][self.i] == k else 2)

        #  next frame
        if self.playing and self.i < len(self.plan["q"]) - 1:
            self.i += 1
        return []

    def run(self, save_path=None):
        if save_path:
            n = len(self.plan["q"])
            anim = FuncAnimation(self.fig, self.update, frames=n, interval=1000 / C.FPS, blit=False)
            anim.save(save_path, writer=FFMpegWriter(fps=C.FPS, bitrate=4000), dpi=100,
                      savefig_kwargs={"facecolor": BG})
            print("saved", save_path)
        else:
            self.anim = FuncAnimation(self.fig, self.update, interval=1000 / C.FPS,
                                      blit=False, cache_frame_data=False)
            plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", help="write the full task animation to this .mp4 file")
    args = ap.parse_args()
    if args.save:
        matplotlib.use("Agg")
    Dashboard(save_mode=bool(args.save)).run(args.save)
