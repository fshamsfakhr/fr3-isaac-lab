"""Load the object selected for wrist RGB tracking and Cartesian picking."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


CONFIG = Path(__file__).resolve().parents[1] / "fr3_isaac/config/tabletop_objects.yaml"
ALIASES = {"cup": "tea_cup", "apple": "red_apple", "orange": "orange_fruit", "soap": "soap_dispenser"}


@dataclass(frozen=True)
class ObjectProfile:
    name: str
    plate_top_z_m: float
    height_m: float
    profile_m: np.ndarray
    grasp_height_m: float
    grasp_force_n: float
    detector_classes: tuple[str, ...]
    box_center_to_axis_m: tuple[float, float, float]

    @property
    def tracking_plane_z(self):
        """Project the cup detection at rim height and the other objects at mid-height."""
        height = self.height_m if self.name == "tea_cup" else self.height_m / 2
        return self.plate_top_z_m + height


def load_object(name=None):
    config = yaml.safe_load(CONFIG.read_text())
    name = name or config["default_object"]
    name = ALIASES.get(name, name)
    if name not in config["objects"]:
        raise ValueError(f"Unknown tabletop object {name!r}. Choose from {', '.join(config['objects'])}.")
    spec = config["objects"][name]
    profile = np.asarray(spec["profile_m"], dtype=float)
    height, grasp, force = (float(spec[key]) for key in ("height_m", "grasp_height_m", "grasp_force_n"))
    plane = float(config["plate_top_z_m"])
    offset = tuple(spec.get("box_center_to_axis_m", (0., 0., 0.)))
    labels = spec["detector_classes"]
    if (profile.ndim != 2 or profile.shape[1] != 2 or len(profile) < 2
            or not np.isfinite(profile).all() or np.any(profile < 0)
            or np.any(np.diff(profile[:, 0]) <= 0) or not 0 < grasp < height or force <= 0
            or len(offset) != 3 or not np.isfinite([*offset, plane, height, force]).all()
            or not isinstance(labels, list) or not labels):
        raise ValueError(f"Invalid geometry or grasp settings for {name} in {CONFIG.name}.")
    return ObjectProfile(name, plane, height, profile, grasp, force, tuple(labels), offset)


def add_object_argument(parser):
    names = yaml.safe_load(CONFIG.read_text())["objects"]
    parser.add_argument("--object", choices=sorted(set(names) | ALIASES.keys()),
                        help=f"Target object (default from {CONFIG.name}).")
