"""Tests for streamed beamforming map deconvolution."""

from typing import ClassVar

import acoular as ac
import numpy as np
import pytest
from traits.api import Property

from rotacoular import BeamformingMapDeconvolver


class FrequencyScaledPSF(ac.PointSpreadFunction):
    """Supply known power responses that vary with the requested frequency."""

    evaluations: ClassVar[list] = []
    psf = Property()

    def _get_psf(self):
        """Return a well-conditioned PSF for the requested source columns."""
        self.evaluations.append((self, self.freq))
        count = self.steer.grid.size
        indices = self.grid_indices if self.grid_indices.size else np.arange(count)
        matrix = np.diag(np.arange(1.0, count + 1.0)) + 0.1
        return (1.0 + (self.freq / 1000.0) ** 2) * matrix[:, indices]


@pytest.mark.parametrize('method', ['damas', 'elastic_net'])
def test_streamed_band_mean_preserves_order_and_block_lengths(method):
    grid = ac.RectGrid(x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0, increment=1.0)
    psf = FrequencyScaledPSF(steer=ac.SteeringVector(grid=grid), grid_indices=[2, 0], freq=400.0)
    # Trapezoidal mean of the three frequency factors 2, 3.25 and 5.
    matrix = 3.375 * (np.diag([1.0, 2.0, 3.0, 4.0]) + 0.1)[:, [2, 0]]
    expected = np.array([[0.5, 2.0], [1.0, 0.0], [0.0, 0.0]])
    source = ac.TimeSamples(data=expected @ matrix.T, sample_freq=2.0)
    deconvolver = BeamformingMapDeconvolver(
        source=source, psf=psf, method=method, f_min=1000.0, f_max=2000.0, num_frequencies=3, l1=0.0, ridge=0.0
    )

    blocks = list(deconvolver.result(2))
    assert [block.shape for block in blocks] == [(2, 2), (1, 2)]
    assert deconvolver.num_channels == 2
    assert deconvolver.num_samples == 3
    assert deconvolver.sample_freq == 2.0
    np.testing.assert_allclose(np.concatenate(blocks), expected, atol=1e-8)
    np.testing.assert_allclose(np.concatenate(list(deconvolver.result(1))), expected, atol=1e-8)
    assert psf.freq == 400.0
    np.testing.assert_array_equal(psf.grid_indices, [2, 0])


def test_band_cache_reused_and_invalidated():
    grid = ac.RectGrid(x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0, increment=1.0)
    psf = FrequencyScaledPSF(steer=ac.SteeringVector(grid=grid), freq=400.0)
    FrequencyScaledPSF.evaluations.clear()
    deconvolver = BeamformingMapDeconvolver(
        source=ac.TimeSamples(data=np.ones((1, grid.size))), psf=psf, f_min=1000.0, f_max=2000.0, num_frequencies=3
    )

    digest = deconvolver.digest
    assert next(deconvolver.result(128)).shape == (1, 4)
    assert [frequency for _, frequency in psf.evaluations] == [1000.0, 1500.0, 2000.0]
    assert all(provider is not psf for provider, _ in psf.evaluations)

    deconvolver.method = 'elastic_net'
    assert deconvolver.digest != digest
    next(deconvolver.result(1))
    assert len(psf.evaluations) == 3

    deconvolver.f_max = 1000.0
    assert next(deconvolver.result(1)).shape == (1, 4)
    assert len(psf.evaluations) == 4

    digest = deconvolver.digest
    psf.grid_indices = [3, 1]
    assert deconvolver.digest != digest
    assert next(deconvolver.result(1)).shape == (1, 2)
    assert len(psf.evaluations) == 5
    assert psf.freq == 400.0

    grid.y_max = 2.0
    deconvolver.source = ac.TimeSamples(data=np.ones((1, grid.size)))
    assert next(deconvolver.result(1)).shape == (1, 2)
    assert len(psf.evaluations) == 6


def test_elastic_net_penalties_against_identity_solution():
    deconvolver = BeamformingMapDeconvolver(method='elastic_net', l1=0.2, ridge=0.4)
    measured = np.array([[3.0, 0.6, 0.2], [0.1, 1.0, 2.0]])
    threshold = deconvolver.l1 * measured.max(axis=1, keepdims=True)
    expected = np.maximum(measured - threshold, 0.0) / (1.0 + deconvolver.ridge**2)
    recovered = deconvolver._prepare_elastic_net(np.eye(3))(measured)
    np.testing.assert_allclose(recovered, expected, atol=1e-8)


def test_single_frequency_with_acoular_psf():
    grid = ac.RectGrid(x_min=0.0, x_max=0.5, y_min=0.0, y_max=0.5, z=0.5, increment=0.5)
    mics = ac.MicGeom(pos_total=[[0, 0.3, 0.5, 0.2], [0, 0.4, 0.1, 0.5], [0, 0, 0, 0]])
    psf = ac.PointSpreadFunction(
        steer=ac.SteeringVector(grid=grid, mics=mics), freq=2000.0, calcmode='block', cached=False
    )
    expected = np.array([[0.0, 1.0, 0.4, 2.0]])
    source = ac.TimeSamples(data=expected @ psf.psf.T)
    deconvolver = BeamformingMapDeconvolver(source=source, psf=psf, f_min=2000.0, f_max=2000.0)
    np.testing.assert_allclose(next(deconvolver.result()), expected, atol=1e-8)


def test_invalid_band_and_input_channel_count():
    grid = ac.RectGrid(x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0, increment=1.0)
    deconvolver = BeamformingMapDeconvolver(
        source=ac.TimeSamples(data=np.ones((1, 2))), psf=FrequencyScaledPSF(steer=ac.SteeringVector(grid=grid))
    )
    with pytest.raises(ValueError, match='one channel per point'):
        next(deconvolver.result())
    deconvolver.source = ac.TimeSamples(data=np.ones((1, grid.size)))
    deconvolver.f_max = 2000.0
    deconvolver.num_frequencies = 1
    with pytest.raises(ValueError, match='at least two frequency samples'):
        next(deconvolver.result())
