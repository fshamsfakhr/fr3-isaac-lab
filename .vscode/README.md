# VS Code development setup

The Python, Pylance, Python Debugger, Python Environments, ROS 2, Isaac Sim,
and Ruff extensions are installed on this machine. Recommended extensions are
also recorded in `extensions.json`.

The selected development interpreter is `~/yolo_home/.venv/bin/python` (Python
3.12 with system packages). It contains PyTorch, Ultralytics, OpenCV and
CUDA-enabled PyCOLMAP. ROS packages come from `/opt/ros/jazzy`; do not install
similarly named ROS packages from PyPI.

New integrated terminals use the **Project ROS 2 + YOLO** profile, which sources
ROS Jazzy and the built workspace, then activates the existing YOLO environment.
The **Python: Current ROS/YOLO script** debug configuration uses the same
interpreter and generated ROS environment. C++ IntelliSense keeps its symbol
database in VS Code's workspace storage.

Isaac's libraries are indexed for completion and navigation. Isaac scripts still
run through the existing Isaac Sim launcher or inside the running application.
The **Python: Attach to Isaac Sim** debugger requires Isaac's debugpy listener on
port 5678. The NVIDIA extension's run-selection command requires Isaac's
`isaacsim.code_editor.vscode` extension to be enabled in the running simulator.

After rebuilding the ROS workspace or changing the Isaac installation, run the
**Refresh ROS and Isaac editor paths** task. From a terminal, use:

```bash
python3 .vscode/configure.py
# Optional custom installation locations:
python3 .vscode/configure.py --isaac ~/isaacsim --python ~/yolo_home/.venv/bin/python
```

The generator refreshes `ros.env`, the machine-specific `settings.json`, and an
ignored `.isaac-python` tree of links to actual Isaac SDK sources. This tree
merges Isaac's split Python namespaces for static analysis only; it is never
added to runtime `PYTHONPATH`. Missing-import diagnostics remain enabled.

If this workspace already has a different interpreter selected, use **Python:
Select Interpreter** and choose `~/yolo_home/.venv/bin/python`. Changes to
`python.defaultInterpreterPath` do not override a previous selection.

Ruff checks syntax and essential correctness rules. Formatting is available on
request; saving a file does not automatically reformat project code.
