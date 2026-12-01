# AssistWare

Build once:
```bash
sudo apt install git-lfs
git lfs install
cd ~/AssistWare
git lfs pull
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
```

In each ROS terminal:
```bash
source /opt/ros/jazzy/setup.bash
source ~/AssistWare/install/setup.bash
```

Robot connection: enable FCI in Desk; keep this terminal open.
```bash
bash ~/AssistWare/src/hardware_bringup/scripts/start_robot.sh
```

Hardware in another terminal: saved camera calibration, no board needed.
```bash
ros2 launch hardware_bringup hardware.launch.py
ros2 launch hardware_bringup hardware.launch.py robot_state:=false
```

After moving the camera, place the board at its same registered position/orientation. Keep still until `BOARD CALIBRATED`; then remove it if needed.
```bash
ros2 launch hardware_bringup hardware.launch.py recalibrate:=true
```

Simulation only; wait for `FR3 READY` and `SCENE OBJECTS READY`:
```bash
ros2 launch fr3_isaac fr3.launch.py
```

Select a different arm controller in the same launch:
```bash
ros2 launch fr3_isaac fr3.launch.py controller:=position
ros2 launch fr3_isaac fr3.launch.py controller:=cartesian
```
The default is `controller:=effort`. For Cartesian target following, wait for `TARGET FOLLOWING READY`, select **World → target**, press **W**, and drag its arrows. [FR3 simulation guide](src/fr3_isaac/README.md).

F2G server in a separate terminal; wait for `READY`:
```bash
bash ~/AssistWare/src/F2G/start_server.sh
```

Real camera with SAM masks and 6D boxes:
```bash
ros2 launch hardware_bringup hardware.launch.py f2g:=true segmenter:=sam
```

Then launch simulation with F2G. Optional: `segmenter:=yolo` or `segmenter:=sam`; draw cup/infuser boxes in both views.
```bash
ros2 launch fr3_isaac fr3.launch.py f2g:=true segmenter:=sam
```

Localisation in another ROS terminal (required for simulation mesh/grasp placement):
```bash
ros2 launch localisation localisation.launch.py type:=sim echo:=true
```
For the real camera:
```bash
ros2 launch localisation localisation.launch.py type:=real echo:=true
```

Ctrl+C stops each launch. Package READMEs contain standalone camera/mask commands.
