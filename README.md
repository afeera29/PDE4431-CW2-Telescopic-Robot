# PDE4431 Coursework 2 Telescopic Pick-and-Place Manipulator
 
**Student:** Afeera Firdoose (MISIS- M00979387) 
**Module:** PDE4431 Robot Manipulation, Middlesex University Dubai
**Demo video (YouTube):** https://youtu.be/ujTXeKfA3Fg 
**Language:** Python 3 (NumPy + Matplotlib)
 
> A 5-joint **R-R-P-R-R** manipulator, designed and tested purely in simulation, that picks three boxes off the floor and places each one on a shelf at a different height and side of the robot. The simulation animates the whole task in 3D and shows the Denavit–Hartenberg table updating live.
 
---
 
## 1. The task, and what it requires
 
The task is to build a manipulator that can **pick three objects from the floor and place them on three shelves at different heights and locations**, modelled as a stick figure and tested only in simulation. The point is to validate the *kinematics* (the arrangement of links and joints) before anything is built.
 
The task sets these requirements:
 
| Requirement | What it means for the design |
| --- | --- |
| Reach the floor **and** shelves up to 1.15 m | The arm must be able to reach both low and high, and near and far: a fixed-length arm can't do both |
| Shelves on **different sides** of the robot | The base must rotate through a large angle |
| Place boxes neatly on shelves | The gripper should point straight down, and the box should be turned to line up with the shelf |
| At least 4 joints, one prismatic | A sliding joint has to do useful work, not just be added |
| Prove all four positions are reachable | Joint limits must be respected, and checked by the program |
 
## 2. The robot design
 
A **5-DOF R-R-P-R-R telescopic arm** mounted on a fixed 0.50 m pedestal.
 
| Joint | Type | Motion | Range | Why it is needed |
| --- | --- | --- | --- | --- |
| J1 | Revolute | Base turns about the vertical axis | −170° … 170° | Faces the arm towards any box or shelf around the robot |
| J2 | Revolute | Shoulder tilts the arm up and down | −45° … 75° | Reaches down to the floor and up to the top shelf |
| J3 | **Prismatic** | Link 3 slides in and out (telescope) | 0.30 … 1.25 m | Sets how far away the gripper is: near and far targets |
| J4 | Revolute | Wrist bends (pitch) | 0° … 180° | Keeps the gripper pointing straight down |
| J5 | Revolute | Wrist twists (roll) | −170° … 170° | Turns each box so it sits square on its shelf |
 
**Why this layout?** The first three joints work like **spherical coordinates** around the shoulder: J1 chooses the direction, J2 the elevation and J3 the distance. Any point within reach is therefore one turn, one tilt and one extension away. The Stanford arm uses the same principle. The prismatic joint is essential here: a fixed-length 2-link arm can only reach points at one fixed distance from its shoulder, so it could not reach both a floor box 0.9 m away and a shelf 1.15 m high. The two wrist joints add orientation control, which turns "the tip reaches the shelf" into "the box is placed correctly".
 
## 3. Coordinate system
 
- **Origin (frame 0):** the centre of the robot's base, on the floor.
- **z** points up; **x** and **y** lie on the floor and follow the right-hand rule.
- The robot is mounted to the fixed floor. Lengths are in metres and angles in degrees (radians inside the code).
 
| Object | Position |
| --- | --- |
| Box 1, 2, 3 (floor) | (0.70, 0.30), (0.90, −0.10), (0.65, −0.50), 8 cm cubes |
| Shelf 1 | 0.35 m high, at 135° around the base, 0.72 m away |
| Shelf 2 | 0.80 m high, at −160°, 0.78 m away |
| Shelf 3 | 1.15 m high, at −95°, 0.62 m away |
 
## 4. Denavit–Hartenberg parameters
 
Standard (distal) DH convention. Each row describes the step from frame *i−1* to frame *i*:
 
```
T(i-1 → i) = Rot_z(θ) · Trans_z(d) · Trans_x(a) · Rot_x(α)
```
 
| Axis (i) | Joint type | a (m) | α | d (m) | θ |
| --- | --- | --- | --- | --- | --- |
| 1 | R | 0 | +90° | 0.50 | **q1** |
| 2 | R | 0 | −90° | 0 | **q2** − 90° |
| 3 | **P** | 0 | −90° | **q3** | 0 |
| 4 | R | 0 | +90° | 0 | **q4** |
| 5 | R | 0 | 0 | 0.15 | **q5** |
 
 
### What each parameter means
 
| Parameter | Measured | Meaning |
| --- | --- | --- |
| θ | about the previous z-axis | how far the joint turns |
| d | along the previous z-axis | how far along the joint axis the next frame sits |
| a | along the new x-axis | the gap between two joint axes (link length) |
| α | about the new x-axis | the twist between two joint axes |
 
### Where every value comes from
 
- **Row 1 – base.** The base axis is vertical. The shoulder sits **0.50 m** above the floor along it, so d1 = 0.50. The shoulder axis is horizontal, at 90° to the base axis, so **α1 = +90°**.
- **Row 2 – shoulder.** With a plain θ = 0, the arm would point straight up. The **−90° offset** makes q2 = 0 mean "arm horizontal", so q2 reads directly as the elevation angle. The next axis (link 3's sliding direction) is perpendicular to the shoulder axis, so **α2 = −90°**.
- **Row 3 – telescopic link (prismatic).** A sliding joint does not rotate, so θ = 0. Its variable is **d = q3**, the distance from shoulder to wrist (0.30 to 1.25 m). The wrist-bend axis is perpendicular to the sliding direction, so **α3 = −90°**.
- **Row 4 – wrist bend.** q4 = 0 means the gripper continues straight on in line with link 3. The wrist-twist axis runs along the gripper, at 90°, so **α4 = +90°**.
- **Row 5 – wrist twist and tool.** It rotates about the gripper's own axis. The tip is **0.15 m** further along that axis, so d5 = 0.15, and frame 5's origin is the end effector itself.
- **Why every `a` is 0:** each joint axis meets the next one at a point, so there is no sideways offset anywhere. The arm's real lengths are all in the d column: the pedestal (0.50 m), the telescope (q3) and the tool (0.15 m).
 
The sign of every α was checked two ways: visually, with the **D-H frames** button, which draws each frame's x/y/z axes on the robot; and numerically, with the IK→FK self-test.
 
## 5. Kinematics
 
### Forward kinematics (joint values → gripper position)
 
Each DH row is turned into a 4×4 homogeneous transformation, and the five are multiplied in order from base to tip:
 
```
T(0→5) = T1 · T2 · T3 · T4 · T5
```
 
The last column of `T(0→5)` is the gripper position; its third column is the direction the gripper points. Because every `a` is 0, the wrist position simplifies to:
 
```
x_w = q3 · cos(q1) · cos(q2)
y_w = q3 · sin(q1) · cos(q2)
z_w = 0.50 + q3 · sin(q2)
```
 
### Inverse kinematics (gripper position → joint values)
 
The task gives target positions, so the robot needs IK. Because the gripper is kept **pointing straight down**, the problem has a **closed-form** (exact, non-iterative) solution:
 
```
1.  wrist:      (x_w, y_w, z_w) = (x, y, z + 0.15)      tool hangs 0.15 m below the wrist
2.  base:       q1 = atan2(y_w, x_w)                      top view
3.  side view:  r  = √(x_w² + y_w²),   h = z_w − 0.50
4.  shoulder:   q2 = atan2(h, r)
5.  telescope:  q3 = √(r² + h²)                           Pythagoras: the prismatic joint is the distance
6.  wrist bend: q4 = q2 + 90°                             cancels the arm's tilt → gripper points down
7.  wrist twist: q5 = heading(q5 = 0) − wanted heading
```
 
```
 side view of the arm (the triangle the IK solves)
 
                       ● wrist
                     ╱ │
           q3      ╱   │ h
                 ╱     │
   shoulder ● ──────────┘
            ╰ q2     r
```
 
`atan2` is used rather than `atan` because it gives the correct angle in all four quadrants.
 
**Multiple solutions.** A cube looks the same every 90°, so each grasp has four valid headings (ψ, ψ+90°, ψ+180°, ψ+270°). The planner picks the one that needs the **least wrist-twist movement** (the "closest solution" rule from the lecture). This kept J5 inside its limits.
 
**Singularity.** Directly above the base (r = 0), q1 is undefined, because any base angle works. All targets are at least 0.6 m out, well away from it.
 
## 6. Verification
 
**IK → FK round trip:** `python robot.py` sends 2,000 random targets through IK, then through FK, and compares the result with the target (position, pointing direction and heading).
 
**All required positions reached** (gripper tip on the top of each box):
 
| Target | Position (m) | q1 | q2 | q3 (m) | q4 |
| --- | --- | --- | --- | --- | --- |
| Box 1 (floor) | (0.70, 0.30, 0.08) | 23.2° | −19.5° | 0.808 | 70.5° |
| Box 2 (floor) | (0.90, −0.10, 0.08) | −6.3° | −16.6° | 0.945 | 73.4° |
| Box 3 (floor) | (0.65, −0.50, 0.08) | −37.6° | −18.2° | 0.863 | 71.8° |
| Shelf 1 (0.35 m) | (−0.51, 0.51, 0.43) | 135.0° | 6.3° | 0.724 | 96.3° |
| Shelf 2 (0.80 m) | (−0.73, −0.27, 0.88) | −160.0° | 34.2° | 0.943 | 124.2° |
| Shelf 3 (1.15 m) | (−0.05, −0.62, 1.23) | −95.0° | 54.8° | 1.076 | 144.8° |
 
**Joint limits:** every one of the 1,538 animation frames is checked against the limits; the program stops with an error if any target is unreachable. The range used across the full task:
 
| Joint | Limit | Used |
| --- | --- | --- |
| q1 | −170° … 170° | −160° … 135° |
| q2 | −45° … 75° | −19.5° … 59.0° |
| q3 | 0.30 … 1.25 m | 0.45 … 1.20 m |
| q4 | 0° … 180° | 70.5° … 149.0° |
| q5 | −170° … 170° | −6.8° … 13.7° |
 
The telescope reaches 1.20 m when hovering above the highest shelf. Its 1.25 m maximum was chosen to leave a **5 cm safety margin**.
 
## 7. Motion planning
 
Each move is planned frame by frame (30 fps), so the robot is shown **moving between positions**, not jumping from pose to pose.
 
- **Quintic time scaling:** `s(t) = 10t³ − 15t⁴ + 6t⁵`. Position goes smoothly from 0 to 1, with **zero velocity and zero acceleration** at the start and end of every move. That avoids the infinite acceleration a linear interpolation would need at each start and stop.
- **Joint-space moves** for long transfers: all joints interpolate together and finish together.
- **Cartesian straight-line moves** for the last 15 cm above every box and shelf: IK is solved at every frame, so the box goes straight down and up and never swings into a shelf edge.
- **Carrying a box:** when the gripper closes, the box's pose relative to the gripper is stored, `T_offset = T_gripper⁻¹ · T_box`. From then on the box's pose is `T_gripper · T_offset`, so it moves rigidly with the gripper.
 
Sequence for each box: move above the box → straight down → close → straight up → move above the shelf (turning the box square) → straight down → open → straight up. Finally, the robot returns home.
 
## 8. The simulation dashboard
 
| Area | Shows |
| --- | --- |
| 3D view | The robot, shelves, boxes, world axes, joint labels J1–J5, the IK target (red ×) and the gripper's trail |
| D-H parameters | The table above, with each joint variable filled in live |
| Joints | Type, current value and limits of each joint; the value cell turns amber within 10 % of a limit |
| Gripper position | x, y, z from forward kinematics |
| Progress | One square per box, filled in once that box is on its shelf |
| Buttons | Play/Pause, Restart task, D-H frames, and smooth moves to **Floor / Shelf 1 / Shelf 2 / Shelf 3** |
 
## 9. Beyond the taught material
 
- Closed-form inverse kinematics for a robot with a prismatic joint, with an automatic IK→FK verification test
- Quintic trajectory time scaling
- Combining joint-space and Cartesian straight-line planning
- Choosing between multiple IK solutions using the cube's 90° symmetry
- Joint-limit checking on every frame
- Rigid-body attachment of a carried object with relative transforms
- Live DH table and joint-limit warnings in the dashboard
 
## 10. How to run
 
```bash
pip install -r requirements.txt
python main.py                   # interactive simulation with buttons
python robot.py                  # prints the DH table and runs the IK self-test
python planner.py                # checks every target is reachable, prints joint ranges
python main.py --save demo.mp4   # renders the full task to a video (needs ffmpeg)
```
 
## 11. Project structure
 
| File | Purpose |
| --- | --- |
| `config.py` | All design numbers: link lengths, joint limits, box and shelf positions, speeds |
| `robot.py` | The robot model: DH table, `dh_transform`, forward and inverse kinematics |
| `planner.py` | Turns the task into smooth, limit-checked motion, frame by frame |
| `main.py` | The 3D animation, live DH table, joint table and buttons |
 
Planning and drawing are kept separate: the whole task is computed and checked first, then the animation plays the result back.
 
## 12. Limitations and future work
 
- **Kinematics only:** no masses, forces or motor torques (dynamics).
- **No collision checking** between the arm and the shelves; the hover-and-straight-line strategy avoids them in practice.
- The gripper always points down, which keeps the IK simple; a general 6-DOF orientation would need a full wrist solution.
- **Next steps:** collision checking, joint-velocity limits, and a workspace plot showing every reachable point.
 
---
