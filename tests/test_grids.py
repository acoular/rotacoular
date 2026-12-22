"""Tests for the concentric circle grid."""

import acoular as ac
import numpy as np
import pytest
from traits.api import TraitError

from rotacoular import ConcentricCircleGrid


def test_ring_order_matches_cartesian_columns():
    grid = ConcentricCircleGrid(r_max=0.35, increment=0.1)
    radii, angles = zip(*grid.rings, strict=True)
    np.testing.assert_allclose(radii, [0.0, 0.1, 0.2, 0.3])
    assert tuple(map(len, angles)) == (1, 6, 13, 19)
    assert grid.ring_slices == (slice(0, 1), slice(1, 7), slice(7, 20), slice(20, 39))
    assert grid.shape == (39,)

    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    for row, ((radius, azimuths), indices) in enumerate(zip(grid.rings, grid.ring_slices, strict=True)):
        assert azimuths[0] == pytest.approx(row * golden_angle)
        np.testing.assert_allclose(np.diff(azimuths), 2.0 * np.pi / azimuths.size)
        np.testing.assert_allclose(
            grid.pos[:, indices],
            [radius * np.cos(azimuths), radius * np.sin(azimuths), np.zeros_like(azimuths)],
        )


@pytest.mark.parametrize(('normal', 'zero_azimuth'), [((1, 2, 2), (8, -2, -2)), ((-3, 0, 0), (0, 1, 0))])
def test_tilted_grid_uses_the_configured_center_and_normal(normal, zero_azimuth):
    center = (1.0, 2.0, 3.0)
    grid = ConcentricCircleGrid(r_min=0.1, r_max=0.1, center=center, normal=normal)
    relative = grid.pos - np.asarray(center)[:, None]
    azimuths = grid.rings[0][1]
    unit_normal = np.asarray(normal) / np.linalg.norm(normal)
    unit_zero = np.asarray(zero_azimuth) / np.linalg.norm(zero_azimuth)
    tangent = np.cross(unit_normal, unit_zero)
    expected = 0.1 * (np.outer(unit_zero, np.cos(azimuths)) + np.outer(tangent, np.sin(azimuths)))
    np.testing.assert_allclose(relative, expected, atol=1e-15)


def test_geometry_changes_invalidate_dependent_steering():
    grid = ConcentricCircleGrid(r_min=0.2, r_max=0.3, increment=0.1)
    mics = ac.MicGeom(pos_total=[[0, 1], [0, 0], [1, 1]])
    steering = ac.SteeringVector(grid=grid, mics=mics)
    assert [radius for radius, _ in grid.rings] == [0.2, 0.3]
    original_digest = steering.digest
    original_distances = steering.rm.copy()

    grid.center = (0, 0, 0.2)
    assert steering.digest != original_digest
    assert not np.array_equal(steering.rm, original_distances)

    grid.r_max = 0.2
    assert len(grid.rings) == len(grid.ring_slices) == 1
    assert steering.rm.shape == (grid.size, mics.num_mics)
    assert grid.shape == (grid.size,)


def test_invalid_grid_parameters():
    with pytest.raises(TraitError):
        ConcentricCircleGrid(increment=0.0)
    with pytest.raises(TraitError):
        ConcentricCircleGrid(r_min=-0.1)
    with pytest.raises(ValueError, match='r_max'):
        ConcentricCircleGrid(r_min=0.2, r_max=0.1).rings
    with pytest.raises(ValueError, match='nonzero'):
        ConcentricCircleGrid(normal=(0, 0, 0)).pos
