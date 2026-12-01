# FR3 ROS 2 Python examples

Start Isaac with `ros2 launch fr3_isaac fr3.launch.py controller:=cartesian` and
wait for `TARGET FOLLOWING READY`. From the repository root in another terminal:

```bash
source /opt/ros/jazzy/setup.bash
python3 src/python_Scripts/show_clair_rgb.py
```

Press **Q** or **Esc** to close the RGB window. It subscribes to
`/fr3_clair/camera/color/image_raw`. If OpenCV or `cv_bridge` is missing,
install it with `sudo apt install python3-opencv ros-jazzy-cv-bridge`.

For a `tea_cup` box on the live Clair image, run this in a ROS-sourced terminal:

```bash
~/yolo_home/.venv/bin/python src/python_Scripts/detect_tea_cup.py
```

The detector uses YOLO26s's `cup` class. It expects `yolo26s.pt` in
`~/yolo_home/checkpoints/` and uses CUDA when available. Add
`--topic /fr3_camera/color/image_raw` to view the fixed camera instead.
If the weights are missing, save the [YOLO26s checkpoint](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt) to that folder.

## Find and approach the tea cup

With Isaac in Cartesian mode, run this from the repository root in a second terminal.

```bash
source /opt/ros/jazzy/setup.bash
~/yolo_home/.venv/bin/python src/python_Scripts/track_tea_cup.py
```

Clair’s RGB window opens with a green YOLO box when it sees a cup. The arm
checks four overlapping views of the checkerboard plate (`/World/plate`),
looking for the cup as it moves. At the 63.5 cm survey height, the camera aims
12–13 cm inside the edges and can see the whole plate across the four views.

The first on-plate sighting prompts a closer look. Three consistent, unclipped
detections locate the stationary cup. The finger target then moves directly to
a hover 2.6 cm above its rim. If confirmation fails, the four-spot search repeats.

Press **Q** or **Esc** in the preview, close the window, or press **Ctrl+C** to
stop. Add `--no-display` to run headless.

## Move the target manually

```bash
python3 src/python_Scripts/move_target.py                 # Keyboard teleoperation
python3 src/python_Scripts/move_target.py 0.35 0.00 0.35  # Set world X Y Z in metres
```

Keep the terminal focused. Use **Q/A** for +X/−X, **W/S** for +Y/−Y, and
**E/D** for up/down. Each press moves 1 cm. For smaller steps, add `--step 0.005`.
Press **Ctrl+C** to quit.

The move script publishes to `/target_following/set_target` and reads the current
marker from `/target_following/target_pose`. Use the same `ROS_DOMAIN_ID` as Isaac.

```bash
python3 src/python_Scripts/move_spiral.py
```

This moves to the centre of the tabletop sweep, makes five widening turns
at a fixed height, and returns to the centre. The sweep takes 25 simulation seconds.
