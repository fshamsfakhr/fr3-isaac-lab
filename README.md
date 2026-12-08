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
The default wrist mount is `current`. Use `optimal` (also `optimal1`) to center the cup rim at the normal TCP hover. Use `optimal2` to add a second RealSense seated against the opposite side of the hand, with a wider view of the cup and handle.

```bash
ros2 launch fr3_isaac fr3.launch.py controller:=cartesian realsense_camera_pose:=optimal2
```

## Tools

With Isaac playing, open another terminal and run one tool.

```bash
source /opt/ros/jazzy/setup.bash
python3 src/python_Scripts/move_target.py       # Keyboard control
~/yolo_home/.venv/bin/python src/python_Scripts/track_tea_cup_pose.py  # Approach + world XYZ
ros2 run rqt_image_view rqt_image_view /fr3_realsense_camera/color/image_raw  # First view (optimal)
ros2 run rqt_image_view rqt_image_view /fr3_realsense_camera_lower/color/image_raw  # Second view (optimal2)
```

Movement requires Cartesian mode and `TARGET FOLLOWING READY`. YOLO requires the venv above and `~/yolo_home/checkpoints/yolo26s.pt`.
The pose tracker reads `/fr3_realsense_camera/color/image_raw` and fits the known cup body to the calibrated YOLO box. It shows the current estimate, running mean, and simulator ground truth in world metres and publishes the estimate on `/tea_cup/position`.
With the pose tracker running, compare image-stamped estimates to the Isaac cup geometry in another ROS-sourced terminal.

```bash
python3 src/python_Scripts/check_tea_cup_position.py
```
