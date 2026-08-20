"""Tests for streaming cyclic RPM estimation."""

import acoular as ac
import numpy as np
from acoular.base import SpectraGenerator
from traits.api import CArray, CInt, Float

from rotacoular import CyclicScore, PeakRPM, ShortTimeFFTOut


def test_short_time_fft_out_shape_and_properties():
    data = np.arange(32.0)[:, np.newaxis]
    source = ac.TimeSamples(data=data, sample_freq=16.0)
    spectra = ShortTimeFFTOut(source=source, nperseg=8, hop=4, nfft=8)
    result = np.concatenate(list(spectra.result(2)))

    assert result.shape == (7, 5)
    assert spectra.num_samples == 7
    assert spectra.num_channels == 1
    assert spectra.num_freqs == 5
    assert spectra.sample_freq == 4.0
    assert np.allclose(spectra.freqs, np.fft.rfftfreq(8, 1.0 / 16.0))


class SyntheticSpectra(SpectraGenerator):
    """Small spectra source with a known cyclic peak."""

    sample_freq = Float(10.0)
    num_samples = CInt(8)
    num_channels = CInt(1)
    num_freqs = CInt(10)
    block_size = CInt(18)
    freqs = CArray(value=np.arange(10.0))

    def result(self, num):
        frames = []
        for index in range(self.num_samples):
            spectrum = np.zeros(self.num_freqs, dtype=complex)
            spectrum[4] = 1.0
            spectrum[6] = np.exp(1j * 2.0 * np.pi * 2.0 * index / self.sample_freq)
            frames.append(spectrum)
            if len(frames) == num:
                yield np.asarray(frames)
                frames = []
        if frames:
            yield np.asarray(frames)


def test_cyclic_score_peaks_at_expected_alpha():
    alpha_grid = np.array([2.0, 3.0, 4.0])
    score = CyclicScore(
        source=SyntheticSpectra(),
        alpha_grid=alpha_grid,
        fmin=1.0,
        fmax=8.0,
        window_size=4,
    )
    result = np.concatenate(list(score.result(3)))

    assert result.shape == (8, 3)
    assert score.num_channels == 1
    assert score.num_freqs == 3
    assert np.allclose(score.freqs, alpha_grid)
    assert np.allclose(result[:4], result[0])
    assert np.nanargmax(result[-1]) == 0


class ScoreSource(SpectraGenerator):
    """Small score source for RPM peak tests."""

    sample_freq = Float(2.0)
    num_samples = CInt(2)
    num_channels = CInt(1)
    num_freqs = CInt(3)
    block_size = CInt(4)
    freqs = CArray(value=np.array([1.0, 2.0, 3.0]))

    def result(self, num):
        yield np.array([[0.0, 1.0, 0.0], [0.1, 0.8, 0.1]])


def test_peak_rpm_outputs_one_value_per_score_frame():
    rpm = PeakRPM(source=ScoreSource())
    result = np.concatenate(list(rpm.result(4)))

    assert result.shape == (2, 1)
    assert rpm.num_channels == 1
    assert np.allclose(result[:, 0], 120.0)
