"""Tests for virtual rotating microphone interpolation."""

import acoular as ac
import numpy as np
import pytest
from acoular.base import SamplesGenerator
from scipy.interpolate import CubicSpline
from traits.api import CArray, Int

from rotacoular import (
    ConcentricCircleGrid,
    RotatingConcentricCircleInterpolator,
    RotatingPlanarInterpolator,
    RotatingPlanarLinearInterpolator,
    TriggerAngle,
)


class UnknownLengthSamples(SamplesGenerator):
    """Finite test stream that reports an unknown length."""

    data = CArray()
    num_samples = Int(-1)

    def result(self, num):
        """Yield the configured data in blocks of num samples."""
        for start in range(0, len(self.data), num):
            yield self.data[start : start + num]


def _harmonics(phase, count):
    """Return a signal with an unpaired cosine on even-length rings."""
    values = np.ones_like(phase)
    if count > 2:
        values += 0.6 * np.sin(phase)
    if count > 1 and count % 2 == 0:
        values -= 0.8 * np.cos((count // 2) * phase)
    return values


@pytest.mark.parametrize('method', ['linear', 'cubic', 'fourier'])
@pytest.mark.parametrize(('r_min', 'r_max'), [(0.0, 0.2), (0.03, 0.13)])
def test_concentric_interpolation_in_ring_order(method, r_min, r_max):
    grid = ConcentricCircleGrid(
        r_min=r_min,
        r_max=r_max,
        increment=0.1,
        center=(1.0, 2.0, 3.0),
        normal=(1.0, 1.0, -1.0),
    )
    angles = np.array([0.0, 0.3, -0.4, 10.0 * np.pi - 0.2, -8.0 * np.pi + 0.6])
    samples = np.empty((angles.size, grid.size))
    expected = np.empty_like(samples)
    for (radius, azimuths), ring in zip(grid.rings, grid.ring_slices, strict=True):
        phase = azimuths - azimuths[0]
        count = phase.size
        for row, angle in enumerate(angles):
            data = (row + 1) * _harmonics(phase, count) + radius
            samples[row, ring] = data
            if count == 1:
                expected[row, ring] = data
            elif method == 'linear':
                expected[row, ring] = np.interp(phase + angle, phase, data, period=2.0 * np.pi)
            elif method == 'cubic':
                spline = CubicSpline(np.r_[phase, 2.0 * np.pi], np.r_[data, data[0]], bc_type='periodic')
                expected[row, ring] = spline(phase + angle)
            else:
                expected[row, ring] = (row + 1) * _harmonics(phase + angle, count) + radius

    interpolator = RotatingConcentricCircleInterpolator(
        source=ac.TimeSamples(data=samples, sample_freq=51_200.0),
        angle_source=ac.TimeSamples(data=angles[:, None], sample_freq=51_200.0),
        grid=grid,
        method=method,
    )
    blocks = list(interpolator.result(2))
    assert [len(block) for block in blocks] == [2, 2, 1]
    assert interpolator.num_channels == grid.size
    assert interpolator.num_samples == angles.size
    assert interpolator.sample_freq == 51_200.0
    np.testing.assert_allclose(np.concatenate(blocks), expected, atol=1e-12)
    np.testing.assert_allclose(next(interpolator.result(128)), expected, atol=1e-12)


def test_concentric_interpolation_rejects_mismatched_streams():
    grid = ConcentricCircleGrid(r_max=0.1)
    data = np.zeros((5, grid.size))
    source = UnknownLengthSamples(data=data, num_channels=grid.size, sample_freq=48_000.0)
    angle_source = UnknownLengthSamples(data=np.zeros((4, 1)), num_channels=1, sample_freq=48_000.0)
    interpolator = RotatingConcentricCircleInterpolator(source=source, angle_source=angle_source, grid=grid)

    with pytest.raises(ValueError, match='same number of samples'):
        list(interpolator.result(2))
    angle_source.sample_freq = 51_200.0
    with pytest.raises(ValueError, match='sample frequencies'):
        next(interpolator.result(2))
    source.num_channels = grid.size + 1
    with pytest.raises(ValueError, match='number of grid points'):
        next(interpolator.result(2))


def test_concentric_interpolation_digest_tracks_method_and_grid():
    grid = ConcentricCircleGrid(r_max=0.1)
    interpolator = RotatingConcentricCircleInterpolator(grid=grid)
    assert interpolator.method == 'linear'
    linear_digest = interpolator.digest
    interpolator.method = 'fourier'
    fourier_digest = interpolator.digest
    assert fourier_digest != linear_digest
    grid.r_max = 0.2
    assert interpolator.digest != fourier_digest
    assert interpolator.num_channels == grid.size


def test_planar_subclass_receives_shared_projected_coordinates():
    class RotatingPlanarNearestInterpolator(RotatingPlanarInterpolator):
        def _prepare_planar_interpolation(self, physical):
            assert physical.shape == (3, 2)

            def interpolate(samples, queries):
                assert queries.shape == (2, 1, 2)
                offsets = queries[:, :, None, :] - physical
                nearest = np.argmin(np.sum(offsets**2, axis=-1), axis=-1)
                return np.take_along_axis(samples, nearest, axis=1)

            return interpolate

    interpolator = RotatingPlanarNearestInterpolator(
        source=ac.TimeSamples(data=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])),
        angle_source=ac.TimeSamples(data=np.array([[0.0], [np.pi / 2]])),
        mics=ac.MicGeom(pos_total=[[4, 4, 4], [1, 0, 0], [0, 1, 0]]),
        mics_virtual=ac.MicGeom(pos_total=[[4], [1], [0]]),
        axis_direction=(1, 0, 0),
    )

    np.testing.assert_array_equal(next(interpolator.result()), [[1], [5]])


def test_trigger_angle_rotates_about_a_tilted_axis():
    axis = np.array([1.0, 2.0, 2.0]) / 3.0
    u = np.array([2.0, -1.0, 0.0]) / np.sqrt(5.0)
    v = np.cross(axis, u)
    axis_point = np.array([3.0, 4.0, -2.0])
    origin = axis_point + 2.0 * axis
    x = np.array([-2.0, 2.0, 2.0, -2.0, 0.8])
    y = np.array([-2.0, -2.0, 2.0, 2.0, -0.5])
    physical = origin[:, None] + np.outer(u, x) + np.outer(v, y)
    virtual = np.column_stack((origin + u, origin + v / 2))
    time = np.arange(5.0)[:, None]
    measured = time + 2 * x + 3 * y
    pulses = np.array([[1.0], [0.0], [0.0], [0.0], [1.0]])
    interpolator = RotatingPlanarLinearInterpolator(
        source=ac.TimeSamples(data=measured, sample_freq=4.0),
        angle_source=TriggerAngle(source=ac.TimeSamples(data=pulses, sample_freq=4.0)),
        mics=ac.MicGeom(pos_total=physical),
        mics_virtual=ac.MicGeom(pos_total=virtual),
        axis_point=axis_point,
        axis_direction=4 * axis,
    )

    blocks = list(interpolator.result(2))
    expected = time + np.array([[2, 1.5], [3, -1], [-2, -1.5], [-3, 1], [2, 1.5]])
    assert [block.shape for block in blocks] == [(2, 2), (2, 2), (1, 2)]
    assert interpolator.sample_freq == 4.0
    assert interpolator.num_samples == 5
    assert interpolator.num_channels == 2
    np.testing.assert_allclose(np.concatenate(blocks), expected, atol=1e-12)


def test_default_virtual_geometry_respects_active_channels():
    geometry = ac.MicGeom(
        pos_total=[[0, 3, 1, 0], [0, 4, 0, 1], [0, 2, 0, 0]],
        invalid_channels=[1],
    )
    samples = np.arange(21.0).reshape(7, 3)
    angles = np.zeros((7, 1))
    interpolator = RotatingPlanarLinearInterpolator(
        source=ac.TimeSamples(data=samples),
        angle_source=ac.TimeSamples(data=angles),
        mics=geometry,
    )

    blocks = list(interpolator.result(4))
    assert [block.shape for block in blocks] == [(4, 3), (3, 3)]
    np.testing.assert_allclose(np.concatenate(blocks), samples, atol=1e-12)


@pytest.mark.parametrize('angle_count', [4, 6, 8])
def test_reports_actual_stream_length_mismatch(angle_count):
    interpolator = RotatingPlanarLinearInterpolator(
        source=UnknownLengthSamples(data=np.zeros((7, 3)), num_channels=3),
        angle_source=UnknownLengthSamples(data=np.zeros((angle_count, 1)), num_channels=1),
        mics=ac.MicGeom(pos_total=[[0, 1, 0], [0, 0, 1], [0, 0, 0]]),
    )

    result = interpolator.result(4)
    assert next(result).shape == (4, 3)
    with pytest.raises(ValueError, match='same number of samples'):
        next(result)


def test_ghost_vertices_taper_rotated_samples_outside_physical_hull():
    interpolator = RotatingPlanarLinearInterpolator(
        source=ac.TimeSamples(data=np.full((2, 4), 8.0)),
        angle_source=ac.TimeSamples(data=np.array([[0.0], [np.pi / 4]])),
        mics=ac.MicGeom(pos_total=[[-1, 1, 1, -1], [-1, -1, 1, 1], [0, 0, 0, 0]]),
    )

    distance_outside = np.sqrt(2.0) - 1.0
    digest = interpolator.digest
    samples = next(interpolator.result())
    np.testing.assert_allclose(samples[0], 8.0)
    np.testing.assert_allclose(samples[1], 8.0 * (1.0 - distance_outside / 9.0))

    interpolator.ghost_scale = 4.0
    assert interpolator.digest != digest
    np.testing.assert_allclose(next(interpolator.result())[1], 8.0 * (1.0 - distance_outside / 3.0))


def test_virtual_microphone_moving_outside_expanded_hull_raises():
    interpolator = RotatingPlanarLinearInterpolator(
        source=ac.TimeSamples(data=np.ones((2, 4))),
        angle_source=ac.TimeSamples(data=np.array([[0.0], [np.pi / 4]])),
        mics=ac.MicGeom(pos_total=[[-1, 1, 1, -1], [-1, -1, 1, 1], [0, 0, 0, 0]]),
        mics_virtual=ac.MicGeom(pos_total=[[0, 1], [0, 1], [0, 0]]),
        ghost_scale=1.2,
    )

    with pytest.raises(
        ValueError, match='Virtual microphone 1 at sample 1 in the block.*outside the expanded convex hull'
    ):
        next(interpolator.result())
