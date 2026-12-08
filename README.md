# FR3 Isaac Lab

Real-time RGB-only object localisation and manipulation with the Franka FR3 in NVIDIA Isaac Sim, using known object geometry without depth images or point clouds.

## Prerequisites

Use Ubuntu 24.04 with an NVIDIA RTX GPU, ROS 2 Jazzy Desktop and Isaac Sim 6.1 standalone. Install Isaac in `~/isaacsim` or set `ISAAC_SIM_PATH`. The first launch downloads NVIDIA’s FR3 and D455 models. [ROS installation](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html) · [Isaac Sim installation](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/download.html)

Install the build tools and YOLO environment once.

```bash
sudo apt install curl git-lfs ros-dev-tools python3-venv ros-jazzy-cv-bridge ros-jazzy-tf2-ros-py
python3 -m venv --system-site-packages ~/yolo_home/.venv
~/yolo_home/.venv/bin/pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
~/yolo_home/.venv/bin/pip install ultralytics==8.4.203 'numpy<2' opencv-python==4.11.0.86
mkdir -p ~/yolo_home/checkpoints
curl -fL https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt -o ~/yolo_home/checkpoints/yolo26s.pt
```

## Run

From the repository root, fetch the scene assets, build and launch.

```bash
source /opt/ros/jazzy/setup.bash
git lfs pull
colcon build --symlink-install
source install/setup.bash
ros2 launch fr3_isaac fr3.launch.py controller:=cartesian realsense_camera_pose:=optimal
```

After `TARGET FOLLOWING READY`, source `/opt/ros/jazzy/setup.bash` in a second terminal. Choose `cup`, `apple`, `orange`, or `soap`. The picker handles tracking, grasping and the 10 cm lift in one command.

```bash
~/yolo_home/.venv/bin/python src/python_Scripts/pick_object.py --object apple
```

For a continuous tracking preview, use the command below. It holds at hover. Press `Ctrl+C` to stop it before starting the picker.

```bash
~/yolo_home/.venv/bin/python src/python_Scripts/track_object_pose.py --object apple
```

With the tracker running, compare its estimates to Isaac's ground truth from another ROS-sourced terminal.

```bash
~/yolo_home/.venv/bin/python src/python_Scripts/check_object_position.py --object apple
```

Omit `--object` to use `default_object` from the YAML. It also defines each object's geometry, upper grasp height, finger force, mass and friction. [Object configuration](src/fr3_isaac/config/tabletop_objects.yaml) · [Controller and camera options](src/fr3_isaac/README.md)

## License

Project code uses the [Apache License 2.0](LICENSE). Third-party assets and dependencies retain their own licenses.
