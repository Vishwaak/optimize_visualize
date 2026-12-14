# ROS 1 (Noetic) Joy-Domain CBF Safety Filter — Kairos

ROS 1 port of the ROS 2 `apcbf_twist4.py` CBF filter, adapted to the **joy domain** so it is a
drop-in replacement for `sharedAutonomyController_v16.py`.

## Files

| File | What it is | Change vs. your ROS 2 originals |
|---|---|---|
| `apcbf_core_ros1.py` | The CBF / QP math | **Identical** to `apcbf_core4.py` except one added line: `from __future__ import annotations` (so the `X \| None` hints import on Noetic's Python 3.8). No math changed. |
| `apcbf_joy_ros1.py` | The ROS 1 node | New. Subclasses v16, reuses all perception, replaces the APF blend with the CBF QP in joy-axis units, writes safe velocity to `/robot/joy`. |
| `apcbf_joy.launch` | Launch file | New. |

## How it works

The node **subclasses** `SharedAutonomyController` (v16) and reuses its entire validated pipeline:

```
front scan ─┐
            ├─► transform to robot_base_link ─► cluster ─► self.closestPoints (360°)
rear  scan ─┘
```

It overrides exactly two methods:

1. **`publish_potentialFields()`** — snapshots `closestPoints` as `(x, y)` tuples *before*
   `gen_obstacle_info()` can append a `Point(0,0,0)` to the list (v16 does this when there are no
   obstacles; for a distance barrier that origin point would read as `rho = 0` and force a stop).
   It then calls the baseline body so the purple APF arrows still render for comparison.
2. **`publish_finalVelocity_marker()`** — instead of `ref_signal + rep_resultant`, it runs the
   selected CBF filter on the joystick's desired velocity and writes the safe result into
   `self.vfinal_signal`. The **unmodified** `publish_vfinal_joy()` then forwards it to `/robot/joy`.

### Design decisions baked in
- **Joy axes are treated directly as `vdes`** (no m/s rescaling). Tune `alpha`, `d_safe`, `rho_0`
  against the `[-1, 1]` joy scale; `rho` inside the barrier is still in meters.
- **Deadman released → zero velocity** on `/robot/joy` (matches v16).
- **Publishes to the same `/robot/joy`** — true drop-in. Do **not** run this and the baseline v16
  node simultaneously (they would fight over the topic).

### 360° coverage
Because both the front and rear laser transforms feed the same `base_r_values`/`base_theta_values`,
`closestPoints` already spans all directions. The multi-obstacle QP therefore protects the robot's
**back** as well as its front — verified in testing: a rear obstacle blocks reversing but leaves
forward motion unrestricted, and vice-versa.

## Install (inside the Noetic Docker container)

```bash
pip install quadprog numpy --break-system-packages
```

Place all three files in your `kairos_laser` package (the launch file assumes `pkg="kairos_laser"`,
matching the `from kairos_laser.msg import obstacle` dependency in v16):

```
kairos_laser/
├─ scripts/                     # or wherever v16 lives
│  ├─ sharedAutonomyController_v16.py
│  ├─ apcbf_core_ros1.py
│  └─ apcbf_joy_ros1.py
└─ launch/
   └─ apcbf_joy.launch
```

`apcbf_joy_ros1.py` does `from sharedAutonomyController_v16 import SharedAutonomyController`, so the
two `.py` files must sit in the same directory (or both be on the `PYTHONPATH`). Make the node
executable:

```bash
chmod +x apcbf_joy_ros1.py
```

## Run

```bash
# pick any variant (These don't work yet)
roslaunch kairos_laser apcbf_joy.launch cbf_type:=distance_multi
roslaunch kairos_laser apcbf_joy.launch cbf_type:=distance_multi_slack_weighted

# variant picker (tested and works)
rosrun kairos_laser apcbf_joy_ros1.py _cbf_type:=distance_multi_slack
```

Or directly:

```bash
rosrun kairos_laser apcbf_joy_ros1.py _cbf_type:=distance_multi_slack _alpha:=2.0 _d_safe:=0.2
```

## Diagnostics topics (new, non-colliding)
- `/cbf/h` (`std_msgs/Float32`) — the minimum barrier value h across obstacles.
- `/cbf/vfinal_marker` (`visualization_msgs/Marker`) — green arrow of the CBF-safe velocity in
  `robot_base_link`.

All the baseline v16 markers (`/obstacle_marker`, `/rep_marker`, `/refSignal_marker`, …) and
`/obstacle_info` keep publishing unchanged.

## Notes / things to check on hardware
- **`kairos_laser/obstacle` + `/obstacle_info`** are preserved and still live (v16 publishes them
  from `gen_obstacle_info()`). Nothing about that was removed.
- The ROI visualization (`/ROI1_laserScan`, `/ROI2_laserScan`) is indexed by the *front* laser
  angles in v16, so those two viz topics remain front-only. This does **not** affect the CBF, which
  reads `closestPoints` (already 360°). Left as-is to avoid touching validated baseline code.
- If you ever want the two-node A/B setup instead of drop-in, change `self.vfinal_joy_pub` target
  in a subclass to a separate topic — say so and I'll add a `~output_joy_topic` param.
