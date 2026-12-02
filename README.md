# SovereignCare Isaac

FR3 simulation and Clair camera tools for Isaac Sim and ROS 2 Jazzy.

## Build and launch

Run from the repository root with Git LFS and Isaac Sim installed.

```bash
source /opt/ros/jazzy/setup.bash
git lfs pull
colcon build --symlink-install
source install/setup.bash
ros2 launch fr3_isaac fr3.launch.py controller:=cartesian
```

Use `controller:=effort` (default) or `controller:=position` for joint control. See the [FR3 simulation guide](src/fr3_isaac/README.md) for launch options.

## Run a tool

With Isaac playing, open a second terminal at the repository root. Source ROS 2, then run the tool you need.

```bash
source /opt/ros/jazzy/setup.bash
python3 src/python_Scripts/show_clair_rgb.py
python3 src/python_Scripts/show_clair_edges.py  # Add --edges-only for black and white
python3 src/python_Scripts/move_target.py      # Keyboard control
~/yolo_home/.venv/bin/python src/python_Scripts/detect_tea_cup.py
~/yolo_home/.venv/bin/python src/python_Scripts/track_tea_cup.py
```

For keyboard control and cup tracking, use Cartesian mode and wait for `TARGET FOLLOWING READY`. The YOLO tools use `~/yolo_home/checkpoints/yolo26s.pt`.
