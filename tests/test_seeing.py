"""Finding the position of a can from the part of its surface that a camera sees."""

import numpy as np

from seeing.can_shape import LENGTH_M, RADIUS_M, fit_can_axes, fit_cylinder, fit_lying_can

CENTRE = np.array([1.0, 0.5, RADIUS_M])
AXIS = np.array([np.cos(0.6), np.sin(0.6), 0.0])
CAMERA = np.array([0.0, 0.0, 0.6])


def visible_points(n=3000, noise_m=0.0005):
    """Random points on the side of a lying can that faces the camera."""
    rng = np.random.default_rng(1)
    across, up = np.cross([0.0, 0.0, 1.0], AXIS), np.array([0.0, 0.0, 1.0])
    angle, along = rng.uniform(0, 2 * np.pi, n), rng.uniform(-LENGTH_M / 2, LENGTH_M / 2, n)
    normal = np.cos(angle)[:, None] * across + np.sin(angle)[:, None] * up
    P = CENTRE + along[:, None] * AXIS + RADIUS_M * normal
    seen = np.einsum("ij,ij->i", CAMERA - P, normal) > 0.1
    return P[seen] + rng.normal(0, noise_m, (seen.sum(), 3))


def check(fit):
    assert fit.ok
    assert np.linalg.norm(fit.centre - CENTRE) < 0.004
    assert np.degrees(np.arccos(min(1.0, abs(fit.axis @ AXIS)))) < 3.0


def test_the_centre_is_found_although_only_one_side_is_visible():
    check(fit_can_axes(visible_points(), CAMERA, 2 * RADIUS_M))
    check(fit_lying_can(visible_points(), CAMERA, 2 * RADIUS_M))


def test_a_flat_patch_is_not_a_can():
    rng = np.random.default_rng(2)
    ground = np.c_[rng.uniform(0.9, 1.1, 2000), rng.uniform(0.4, 0.6, 2000), rng.normal(0, 0.0005, 2000)]
    assert not fit_cylinder(ground, CAMERA).ok


def test_too_few_points_give_no_can():
    assert fit_lying_can(visible_points()[:10], CAMERA, 2 * RADIUS_M) is None
