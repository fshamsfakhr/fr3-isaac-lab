# Workspace-local terminal setup; keep the normal user shell configuration.
if [ -f "$HOME/.bashrc" ]; then
    source "$HOME/.bashrc"
fi
_sovereigncare_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
if [ -f "$_sovereigncare_root/install/setup.bash" ]; then
    source "$_sovereigncare_root/install/setup.bash"
fi
if [ -f "$HOME/yolo_home/.venv/bin/activate" ]; then
    source "$HOME/yolo_home/.venv/bin/activate"
fi
export PYTHONPATH="$_sovereigncare_root/src/python_Scripts:$_sovereigncare_root/src/fr3_isaac/scripts${PYTHONPATH:+:$PYTHONPATH}"
unset _sovereigncare_root
