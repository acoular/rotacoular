"""Tests for streaming cyclic RPM estimation."""

import acoular as ac
import numpy as np
from acoular.base import SpectraGenerator
from traits.api import CArray, CInt, Float

from rotacoular import BlockCyclicScore, CyclicScore, PeakRPM, ShortTimeFFTOut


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


def _reference_cyclic_score(source, alpha_grid, fmin, fmax, window_size, eps, num):
    freqs = source.freqs
    df = freqs[1] - freqs[0]
    history = []
    frame_index = 0
    out = []
    for spectra in source.result(num):
        for spectrum in spectra:
            cross_frame = []
            pp_frame = []
            pm_frame = []
            for alpha in alpha_grid:
                fp = freqs + alpha / 2.0
                fm = freqs - alpha / 2.0
                valid = (fm >= freqs[0]) & (fp <= freqs[-1]) & (freqs >= fmin) & (freqs <= fmax)
                idx_p = (fp[valid] - freqs[0]) / df
                idx_m = (fm[valid] - freqs[0]) / df
                i0p = np.clip(np.floor(idx_p).astype(int), 0, len(freqs) - 2)
                i0m = np.clip(np.floor(idx_m).astype(int), 0, len(freqs) - 2)
                wp = idx_p - i0p
                wm = idx_m - i0m
                zp = (1.0 - wp) * spectrum[i0p] + wp * spectrum[i0p + 1]
                zm = (1.0 - wm) * spectrum[i0m] + wm * spectrum[i0m + 1]
                phase = np.exp(-1j * 2 * np.pi * alpha * frame_index / source.sample_freq)
                cross_frame.append(zp * np.conj(zm) * phase)
                pp_frame.append(np.abs(zp) ** 2)
                pm_frame.append(np.abs(zm) ** 2)

            history.append((cross_frame, pp_frame, pm_frame))
            if len(history) >= window_size:
                history = history[-window_size:]
                score = np.zeros(len(alpha_grid))
                for ia in range(len(alpha_grid)):
                    cross = np.mean([item[0][ia] for item in history], axis=0)
                    pp = np.mean([item[1][ia] for item in history], axis=0)
                    pm = np.mean([item[2][ia] for item in history], axis=0)
                    if cross.size:
                        score[ia] = np.mean(np.abs(cross) ** 2 / (pp * pm + eps))
                out.extend([score] * window_size if frame_index == window_size - 1 else [score])
                while len(out) >= num:
                    yield np.asarray(out[:num])
                    out = out[num:]
            frame_index += 1
    if out:
        yield np.asarray(out)


def test_cyclic_score_peaks_at_expected_alpha():
    alpha_grid = np.array([2.0, 3.0, 4.0])
    score = CyclicScore(
        source=SyntheticSpectra(),
        alpha_grid=alpha_grid,
        fmin=1.0,
        fmax=8.0,
        window_size=4,
    )
    chunks = list(score.result(3))
    result = np.concatenate(chunks)
    reference = np.concatenate(
        list(_reference_cyclic_score(SyntheticSpectra(), alpha_grid, 1.0, 8.0, 4, score.eps, 3)),
    )

    assert result.shape == (8, 3)
    assert [chunk.shape[0] for chunk in chunks] == [3, 3, 2]
    assert np.allclose(result, reference)
    assert score.num_channels == 1
    assert score.num_freqs == 3
    assert np.allclose(score.freqs, alpha_grid)
    assert np.allclose(result[:4], result[0])
    assert np.nanargmax(result[-1]) == 0


def test_block_cyclic_score_averages_full_blocks_only():
    alpha_grid = np.array([2.0, 3.0, 4.0])
    score = BlockCyclicScore(
        source=SyntheticSpectra(num_samples=10),
        alpha_grid=alpha_grid,
        fmin=1.0,
        fmax=8.0,
        num_per_average=4,
    )
    chunks = list(score.result(1))
    result = np.concatenate(chunks)

    assert result.shape == (2, 3)
    assert [chunk.shape[0] for chunk in chunks] == [1, 1]
    assert score.num_samples == 2
    assert score.num_channels == 1
    assert score.sample_freq == 2.5
    assert score.num_freqs == 3
    assert np.allclose(score.freqs, alpha_grid)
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
