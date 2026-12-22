# ---------------- Robot geometry ----------------
BASE_HEIGHT = 0.50      # d1: height of the shoulder above the floor (pedestal)
TOOL_LENGTH = 0.15      # d5: wrist centre -> gripper tip
SLEEVE_LENGTH = 0.30    # outer (fixed) part of the telescopic link 3, drawing only

# Joint limits  [min, max]
Q1_LIMITS = (-170, 170)     # base yaw            (deg)
Q2_LIMITS = (-45, 75)       # shoulder elevation  (deg, 0 = horizontal)
Q3_LIMITS = (0.30, 1.25)    # link 3 extension    (m)  <- PRISMATIC joint
Q4_LIMITS = (0, 180)        # wrist pitch         (deg, 0 = straight wrist)
Q5_LIMITS = (-170, 170)     # wrist roll          (deg)

# ---------------- Task scene ----------------
BOX_SIZE = 0.08   # cube edge length

# Boxes lying on the floor:  (x, y, yaw_deg)   yaw = how the box is rotated
FLOOR_BOXES = [
    (0.70,  0.30, 30),
    (0.90, -0.10, -20),
    (0.65, -0.50, 55),
]

# Shelves: (azimuth_deg around the robot, distance from base, height of shelf top)
# Box i from the floor is placed on shelf i.
SHELVES = [
    (135, 0.72, 0.35),   # low shelf, back-left
    (-160, 0.78, 0.80),  # middle shelf, behind
    (-95, 0.62, 1.15),   # high shelf, right side
]
SHELF_W, SHELF_D, SHELF_T = 0.40, 0.30, 0.03   # width, depth, thickness

BOX_COLOURS = ["#3b82f6", "#22c55e", "#f97316"]
SHELF_COLOUR = "#c8a77e"

# ---------------- Motion ----------------
FPS = 30
HOVER = 0.15          # how far above a box/shelf the gripper pauses before going straight down
T_TRANSIT = 3.5       # seconds for a big joint-space move
T_STRAIGHT = 1.6      # seconds for the straight up/down Cartesian moves
T_GRIP = 0.6          # seconds to close/open the gripper

HOME_Q = (90, 30, 0.45, 120, 0)   # (deg, deg, m, deg, deg) parked pose
