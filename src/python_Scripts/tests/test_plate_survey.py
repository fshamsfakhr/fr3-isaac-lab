"""Four-view coverage and early sightings on the living-lab checkerboard plate."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cup_approach import CupApproach
from cup_survey import PLATE_CENTER, PLATE_HALF_SIZE, SURVEY_Z, Survey, on_plate
from cup_vision import Box


def test_empty_plate_repeats_four_interior_spots():
    survey = Survey()
    home = np.array([.307, .0, .467])
    first = survey.goal(home)
    stops = [first]
    for _ in range(4):
        stops.append(survey.goal(stops[-1]))
    np.testing.assert_allclose(stops[-1], first)
    assert len(np.unique(stops[:4], axis=0)) == 4
    for x, y, z in stops:
        assert np.max(np.abs(np.array([x, y]) - PLATE_CENTER)) < PLATE_HALF_SIZE - .06
        assert z == SURVEY_Z


def test_four_optical_views_include_plate_edges_and_center_at_rim_height():
    lens_xy = Survey().waypoints[:, :2] - [.058, 0.]
    # Live 640×480 RealSense calibration: image height runs along world X.
    half_view = (SURVEY_Z + .1234 - .094) * np.array([240., 320.]) / 1194.26
    offsets = np.linspace(-PLATE_HALF_SIZE, PLATE_HALF_SIZE, 31)
    samples = PLATE_CENTER + np.array(np.meshgrid(offsets, offsets)).reshape(2, -1).T
    visible = np.all(np.abs(samples[:, None, :] - lens_xy) <= half_view, axis=2)
    assert np.all(np.any(visible, axis=1))


def test_arm_ignores_off_plate_sightings():
    control = CupApproach()
    actual = np.r_[PLATE_CENTER, SURVEY_Z]
    outside = PLATE_CENTER + [0., -.24]
    assert not on_plate(outside)
    for i in range(20):
        control.step(i * .025, actual, actual, Box(.5, .5, .30, .30, .98), outside)
    assert control.mode == "search" and control.previous is None


def test_first_whole_box_prompts_closer_look_through_intermittent_misses():
    control = CupApproach()
    cup = PLATE_CENTER + [.105, -.145]
    marker = np.r_[PLATE_CENTER, SURVEY_Z]
    offset = np.array([.058, 0.])
    box = Box(.7, .7, .21, .25, .55)
    control.step(0., marker, marker, box, cup, offset)
    for i in range(1, 25):
        marker = control.step(i * .025, marker, marker, None, None, offset)
    assert control.mode == "confirm" and on_plate(marker[:2])
    assert marker[2] < SURVEY_Z - .03
    control.step(.625, marker, marker, box, cup, offset)
    assert control.mode == "confirm"
    control.step(.650, marker, marker, box, cup, offset)
    assert control.mode == "approach"


def test_weak_matches_alone_cannot_start_final_approach():
    control = CupApproach()
    marker = np.r_[PLATE_CENTER, SURVEY_Z]
    for i in range(10):
        marker = control.step(i * .025, marker, marker, Box(.5, .5, .2, .2, .23),
                              PLATE_CENTER, np.array([.058, 0.]))
    assert control.mode == "confirm" and control.full_hits == 0
