# RealSense wrist camera

Start Isaac with `ros2 launch fr3_isaac fr3.launch.py` and wait for `FR3 READY`.
Open a second terminal at the repository root.

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch realsense_camera realsense_camera.launch.py
```

RViz shows RealSense RGB, depth, point cloud and transforms in `world`. Closing RViz stops the filter.
