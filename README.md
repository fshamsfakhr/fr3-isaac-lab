# FR3 Isaac Lab

FR3 and RealSense tools for Isaac Sim and ROS 2 Jazzy. Requires Git LFS. Run from the repository root.

## Launch

```bash
source /opt/ros/jazzy/setup.bash
git lfs pull
colcon build --symlink-install
source install/setup.bash
ros2 launch fr3_isaac fr3.launch.py controller:=cartesian
```

Other controllers are `effort` (default) and `position`.
Use `realsense_camera_pose:=optimal` to center the cup at the normal TCP hover. The default is `realsense_camera_pose:=current`. The legacy `clair_pose` selector also works.

```bash
ros2 launch fr3_isaac fr3.launch.py controller:=cartesian realsense_camera_pose:=optimal
```

## Tools

With Isaac playing, open another terminal and run one tool.

```bash
source /opt/ros/jazzy/setup.bash
python3 src/python_Scripts/move_target.py       # Keyboard control
~/yolo_home/.venv/bin/python src/python_Scripts/track_tea_cup_pose.py  # Approach + world XYZ
```

Movement requires Cartesian mode and `TARGET FOLLOWING READY`. YOLO requires the venv above and `~/yolo_home/checkpoints/yolo26s.pt`.
The pose tracker reads `/fr3_realsense_camera/color/image_raw` and fits the known cup body to the calibrated YOLO box. It shows the current estimate, running mean, and simulator ground truth in world metres and publishes the estimate on `/tea_cup/position`.
With the pose tracker running, compare image-stamped estimates to the Isaac cup geometry in another ROS-sourced terminal.

```bash
python3 src/python_Scripts/check_tea_cup_position.py
```
