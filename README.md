# Halftone Drawing Robot

A low-cost, custom-built 2-link SCARA arm that turns a photo into a halftone drawing, placing hundreds of pen dots of different sizes with **sub-millimetre accuracy**. It uses a task-space PID controller with Jacobian-transpose torque mapping and a compliant, variable-depth pen.

Final project for MAE C263C (Control of Robotic Systems), UCLA, Team 6.

<p align="center">
  <img src="docs/images/halftone_draw.gif" width="32%" alt="Time-lapse of the robot drawing the halftone image">
  <img src="docs/images/halftone_digital.png" width="32%" alt="Digital halftone pattern generated from the source image">
  <img src="docs/images/drawn_result.jpg" width="32%" alt="The halftone image as drawn by the robot">
</p>
<p align="center"><em>Left: the robot drawing (time-lapse, 1.5× speed). Middle: the digital halftone. Right: the finished drawing.</em></p>

## Results

422-dot halftone drawing with three dot sizes:

| Requirement | Target | Achieved |
|---|---|---|
| Placement accuracy (max error) | ≤ 0.7 mm | **0.70 mm** (mean **0.48 mm**) |
| Consistency (error std. dev.) | ≤ 0.2 mm | **0.15 mm** |
| Full drawing time | < 30 min | **24 min**, cut to **15 min** after tuning for speed |
| Workspace and safety | All dots reachable, joints within limits | Met, with an automatic joint-limit stop |

The drawing time came down from 1416 s to about 900 s by raising the motor bus to 1 Mbps, shortening the dwell and settle windows to 0.1 s, and retuning the gains (lower $K_P$ and $K_D$, higher $K_I$). Every dot still landed within the 0.7 mm tolerance.

<p align="center">
  <img src="docs/images/tracking_results.png" width="90%" alt="Task-space tracking in x and y, tracking error, XY path and joint torques for a full halftone run">
</p>
<p align="center"><em>A speed-tuned hardware run: x and y tracking, tracking error, XY path and joint torques. The large spikes happen when the target jumps to the start of the next row. They happen before the pen drops, so they don't affect the dots.</em></p>

## Hardware

<p align="center">
  <img src="docs/images/robot_labeled.jpg" width="70%" alt="The robot with shoulder, elbow and end-effector joints labelled">
</p>

- **Shoulder (revolute):** driven directly by a Dynamixel MX-28AR, with a bearing for support.
- **Elbow (revolute):** its motor sits coaxially with the shoulder and drives the elbow through a tensioned belt and pulley, keeping the moving link light.
- **End effector (prismatic):** a third servo drives a herringbone rack and pinion. The pen clamp is held by two blade flexures, so it is compliant along the pen axis and stiff in every other direction. **Pressing deeper makes a bigger dot**, which gives the variable dot sizes.
- **Links:** 2 × 175 mm. The reliable drawing area is about 100 × 100 mm.

**CAD:** the full robot model is on Onshape: [open the CAD in Onshape](https://cad.onshape.com/documents/f1dd9b44c7ddd85995d66a97/w/fa03e9682c1db112fdcca4af/e/007f485ab370e7f83a1dd44b). You can rotate it and inspect each part in the browser.

## How it works

```mermaid
flowchart LR
    A["Photo"] --> B["Halftone generator<br/>halftone_robot.py"]
    B -- "CSV: x, y, dot size" --> C["Next waypoint"]
    C --> D["Task-space PID<br/>200 Hz"]
    D -- "PWM" --> E["Shoulder and elbow<br/>MX-28AR"]
    E -- "joint angles" --> D
    D -- "error < 0.7 mm<br/>for the settle window" --> F["Pen servo<br/>stamps the dot"]
    F --> C
```

### 1. Image to toolpath ([`halftone_robot.py`](halftone_robot.py), [`halftone_gui.py`](halftone_gui.py))

- Boosts contrast, lays a grid over the image and maps each cell's brightness to a dot size through an adjustable cutoff and gamma curve. Darker cells get bigger dots, and near-white cells are skipped to save time.
- Dot diameter is capped at the grid pitch, so neighbouring dots never overlap.
- **Adaptive mode** subdivides the grid with a quadtree where the image has detail, placing smaller, denser dots there.
- Dots are ordered row by row to keep travel short, and saved as a CSV of `(x, y, size)`.
- A Tkinter GUI shows a live, to-scale preview while tuning the settings.

<p align="center">
  <img src="docs/images/halftone_toolpath.png" width="45%" alt="A generated toolpath: 633 dots in five sizes">
  <img src="docs/images/workspace.png" width="45%" alt="Arm pose, reachable workspace and planned dot positions">
</p>

### 2. Task-space PID control ([`halftone_PID_xyz_varying_dot_size_final.ipynb`](halftone_PID_xyz_varying_dot_size_final.ipynb))

The controller works directly on the pen position. With task-space error $e = x_d - x$, it computes a virtual force and maps it to joint torques with the Jacobian transpose:

$$F = K_P\,e + K_I \int e\,dt + K_D\,\dot e, \qquad \tau = J^\top(q)\,F$$

- **Decentralised gains:** diagonal gain matrices give an independent PID loop for each Cartesian axis. The arm's configuration-dependent coupling is treated as a disturbance to reject, which keeps tuning simple.
- **Torque to PWM:** joint torques are converted to motor commands with a DC motor model, $V = \frac{R}{K_t}\tau + K_e \dot q$.
- **Dead-zone compensation:** commands below about 30 PWM counts can't overcome static friction, so small non-zero commands are raised to that level.
- **Anti-windup:** the integral term is clamped and reset whenever the error changes sign, which suppresses integral-driven overshoot.
- **Filtered derivative:** joint velocity goes through a low-pass filter (α = 0.15) to remove encoder quantisation noise.
- **Safety:** if a joint leaves its safe range, the loop stops and the motors are disabled.

| Tuned gain | x axis | y axis |
|---|---|---|
| $K_P$ | 17 | 23 |
| $K_I$ | 4.6 | 4.6 |
| $K_D$ | 0.4 | 0.17 |

### 3. Settle-and-stamp with variable dot size

The arm moves to each dot and waits until the error stays under 0.7 mm for a continuous settle window, while the planar motors hold zero PWM. Then the pen servo drops to one of the calibrated depths at a controlled speed, dwells for a time scaled to the press depth, and retracts at full speed. Pen angles for each dot size are interpolated between two measured endpoints. A per-dot correction ($\theta^*_s = \theta_s - \delta \cdot \text{idx}$, with δ = 0.05°) compensates for the end effector sagging more as the arm extends.

## Engineering decisions

- **Settle-and-stamp over continuous drawing.** A continuous XYZ path controller was tested first. On a circular path its error stayed above ±1.5 mm (over twice the tolerance), and with the pen axis coupled in, the arm often hadn't converged before the pen dropped. The discrete strategy held ±0.5 mm on validation tests, so all further work used it.
- **Integral action over more derivative.** Raising $K_D$ to damp oscillation caused aggressive torque reversals and chatter with the heavy end effector. Raising $K_I$ removed steady-state error without oscillation, at the cost of slightly longer settling.
- **Accepting a small offset.** A consistent −0.3 to −0.5 mm bias in x traced back to workspace calibration. Because halftone quality depends on the spacing between dots, not their absolute position, a constant offset doesn't change the image.

## Limitations and next steps

- **Configuration-dependent dynamics.** As the arm extends, the heavy end effector increases the effective inertia and the arm behaves like a flexible cantilever, so settle time and droop grow. One set of fixed gains can't suit the whole workspace. The planned fix is a **computed-torque (inverse dynamics) controller** with the full inertia and coupling terms, followed by **adaptive control** to handle friction and backlash.
- **Faster drawing:** move between dots without stopping completely, using a better dynamic model.
- **Continuous dot sizes:** use end-effector force feedback instead of fixed pen depths.
- **Colour:** separate the image into RGB passes with three pens. The generator already supports this, but the drawing wasn't finished in time.
- **Mechanical:** add a counterweight for the end effector, or switch to a Cartesian gantry, to separate the dynamics from arm configuration.

## My role

<!-- Confirm or edit this section -->
I designed and tuned the task-space controller and carried out the hardware testing and debugging on the physical arm.

## Repository

| File | Purpose |
|---|---|
| [`halftone_robot.py`](halftone_robot.py) | Photo to dot toolpath (command line) |
| [`halftone_gui.py`](halftone_gui.py) | GUI for the toolpath generator with live preview |
| [`halftone_PID_xyz_varying_dot_size_final.ipynb`](halftone_PID_xyz_varying_dot_size_final.ipynb) | Kinematics, task-space PID, pen control, hardware runs and result plots |
| [Onshape CAD](https://cad.onshape.com/documents/f1dd9b44c7ddd85995d66a97/w/fa03e9682c1db112fdcca4af/e/007f485ab370e7f83a1dd44b) | Mechanical design of the arm, joints and pen end effector |

## Running it

**1. Generate a toolpath**
```bash
pip install numpy pillow matplotlib
python halftone_gui.py
```
or from the command line:
```bash
python halftone_robot.py portrait.jpg --x-range 0 100 --y-range 0 100 --z-range 0 4 \
    --mode dark --dot-pitch 3.0 --z-levels 2 --save-plot preview.png
```

**2. Draw it**
1. `pip install dynamixel-sdk pandas`
2. Open the notebook. Set `DEVICENAME` (for example `COM3`), the motor IDs and the CSV path in the configuration cells.
3. Pose the arm by hand at the drawing origin and run "Set Home". The image is centred on this point.
4. Load the trajectory, check the workspace plot, then run the trial.
5. The final cells plot tracking, error and torques for the run.

## Team and acknowledgements

Team 6: Rayan Alam, Ram Daquil, Max Dommers and Ryman Wong.

Thanks to the course TA, Ben, for the Dynamixel setup code and instructions from the homework and mini-labs. The task-space controller was built on top of that motor-interface code.
