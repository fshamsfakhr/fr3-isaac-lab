# FR3 in Isaac Sim

Build and source the simulation package:

```bash
cd ~/fr3-isaac-lab
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-up-to fr3_isaac
source install/setup.bash
```

Pick one controller in the shared launch:

```bash
ros2 launch fr3_isaac fr3.launch.py controller:=effort     # Default joint effort control
ros2 launch fr3_isaac fr3.launch.py controller:=position   # Joint position control
ros2 launch fr3_isaac fr3.launch.py controller:=cartesian  # Drag a target with Cartesian impedance
```

Effort and position modes start from the pose saved in the scene. The fixed and primary wrist
cameras start in all three modes. Cartesian target following and `f2g:=true` run separately.

The wrist RealSense publishes color and depth on `/fr3_realsense_camera/color` and
`/fr3_realsense_camera/depth`. Use `realsense_camera_pose:=optimal` to aim its
optical axis at the cup rim at the standard TCP hover. The default `current`
preset uses the original wrist mount. `optimal1` is an alias for `optimal`, and
the legacy `clair_pose` argument accepts the same presets.
With `realsense_camera_pose:=optimal2`, the second D455 sits against the opposite
side of the hand, tilted 13.9° inward from the fingertip direction. At the 140 mm
TCP hover its 55.5° horizontal field of view frames the cup body and handle.
The primary camera centers the rim. The second camera publishes
under `/fr3_realsense_camera_lower` with its own color and depth optical frames.

## Cartesian target following

Wait for `TARGET FOLLOWING READY`. The arm first moves to its normal bent home pose
with open fingers, then switches to Cartesian impedance. No localisation or
F2G server is needed.

Select **World → target** in Isaac's Stage panel, press **W** (Move), and drag
its arrows. The orange sphere starts 2 cm beyond the finger TCP. The arm follows
while keeping its starting hand orientation and that offset. The sphere has no
physics/collision; it is a handle, not a physical attachment. Move within the
arm's reachable workspace. Slow and moderate drags track closely. Rapid drags
and reversals are softened: the arm accelerates and brakes gradually instead
of copying sudden target jumps. Its reference is limited to **0.35 m/s** and
**0.8 m/s²**, both in simulation time. It catches up smoothly when you stop.

For an even gentler response, add `max_speed:=0.25 max_acceleration:=0.5`.
The existing impedance controller uses 800 N/m translation stiffness and
velocity feed-forward from the acceleration-limited reference. The normal
FR3 launch keeps its original control settings.

Stop → Play resets the handle beside the fingers and reactivates Cartesian
control. Ctrl+C closes this launch. The handle is runtime-only; the saved USD
and the normal `fr3_isaac` launch remain unchanged.

Optional: `headless:=true`, `isaac_sim_path:=/path/to/isaacsim`, or `ros_domain_id:=N`.

For scripts, publish `geometry_msgs/PoseStamped` to
`/target_following/set_target` with `header.frame_id: world` and a position in
metres (orientation is ignored). `/target_following/target_pose` reports the
handle position; `/fr3/cartesian_impedance/current_pose` reports the actual TCP.

Optional checks, from the repo root in a sourced terminal:

```bash
python3 -B -m unittest discover -s src/fr3_isaac/tests -v
python3 -B src/fr3_isaac/tests/check_isaac.py
python3 -B src/fr3_isaac/tests/check_response.py
```

The live checks move the target: the first checks XYZ moves and both cameras;
the second checks slow/moderate tracking, speed saturation and rapid up/down
reversals using the default limits. Keep the Cartesian launch running. Use
Stop → Play first, then wait for READY. Add
`--report path/to/report.json` to either live check to save its results.
