# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
"""Streaming cyclic RPM estimation.

.. autosummary::
    :toctree: generated/

    ShortTimeFFTOut
    CyclicScore
    PeakRPM
"""

# acoular imports
from acoular.base import SamplesGenerator, SpectraGenerator, SpectraOut, TimeOut
from acoular.internal import digest

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal.windows import gaussian
from traits.api import CArray, Float, Instance, Int, Property, cached_property


class ShortTimeFFTOut(SpectraOut):
    """Compute streaming one-channel short-time Fourier spectra."""

    #: Time-domain source.
    source = Instance(SamplesGenerator)

    #: Selected input channel.
    channel = Int(0)

    #: Window length in samples.
    nperseg = Int(2048)

    #: Hop size in samples.
    hop = Int(1024)

    #: FFT length. If zero, :attr:`nperseg` is used.
    nfft = Int(0)

    #: Sampling frequency of output spectra.
    sample_freq = Property(depends_on=['source.sample_freq', 'hop'])

    #: Number of selected output channels.
    num_channels = Property()

    #: Number of STFT frames.
    num_samples = Property(depends_on=['source.num_samples', 'nperseg', 'hop'])

    #: Number of frequency bins.
    num_freqs = Property(depends_on=['nperseg', 'nfft'])

    #: Frequency vector.
    freqs = Property(depends_on=['source.sample_freq', 'nperseg', 'nfft'])

    #: Effective FFT block size.
    block_size = Property(depends_on=['nperseg', 'nfft'])

    #: A unique identifier for the object, based on its properties. (read-only)
    digest = Property(depends_on=['source.digest', 'channel', 'nperseg', 'hop', 'nfft'])

    @cached_property
    def _get_digest(self):
        return digest(self)

    def _get_sample_freq(self):
        if self.hop <= 0:
            msg = 'hop must be greater than zero.'
            raise ValueError(msg)
        return self.source.sample_freq / self.hop

    def _get_num_channels(self):
        return 1

    def _get_num_samples(self):
        if self.source.num_samples < 0:
            return -1
        if self.source.num_samples < self.nperseg:
            return 0
        return 1 + (self.source.num_samples - self.nperseg) // self.hop

    def _get_block_size(self):
        return self.nfft or self.nperseg

    def _get_num_freqs(self):
        return self.block_size // 2 + 1

    def _get_freqs(self):
        return rfftfreq(self.block_size, 1.0 / self.source.sample_freq)

    def result(self, num=1):
        """Yield STFT frames with shape (``num``, :attr:`num_freqs`)."""
        if self.nperseg <= 0 or self.hop <= 0:
            msg = 'nperseg and hop must be greater than zero.'
            raise ValueError(msg)
        if self.block_size < self.nperseg:
            msg = 'nfft must be zero or at least nperseg.'
            raise ValueError(msg)
        if not 0 <= self.channel < self.source.num_channels:
            msg = 'channel out of range.'
            raise ValueError(msg)

        window = gaussian(self.nperseg, std=(self.nperseg - 1) / 6, sym=True)
        samples = np.empty(0)
        frames = []
        for block in self.source.result(self.hop):
            samples = np.r_[samples, block[:, self.channel]]
            while samples.size >= self.nperseg:
                frames.append(rfft(samples[: self.nperseg] * window, n=self.block_size))
                samples = samples[self.hop :]
                if len(frames) == num:
                    yield np.asarray(frames)
                    frames = []
        if frames:
            yield np.asarray(frames)


class CyclicScore(SpectraOut):
    """Compute moving-window cyclic scores from STFT frames."""

    #: STFT source.
    source = Instance(SpectraGenerator)

    #: Candidate cyclic frequencies in Hz.
    alpha_grid = CArray(dtype=float)

    #: Lower analysis frequency.
    fmin = Float(500.0)

    #: Upper analysis frequency.
    fmax = Float(2000.0)

    #: Number of STFT frames in the moving average.
    window_size = Int(32)

    #: Regularization value for normalization.
    eps = Float(1e-12)

    #: One cyclic score channel.
    num_channels = Property()

    #: Number of cyclic frequency bins.
    num_freqs = Property(depends_on=['alpha_grid'])

    #: Cyclic frequency vector.
    freqs = Property(depends_on=['alpha_grid'])


    #: A unique identifier for the object, based on its properties. (read-only)
    digest = Property(depends_on=['source.digest', 'alpha_grid', 'fmin', 'fmax', 'window_size', 'eps'])

    @cached_property
    def _get_digest(self):
        return digest(self)

    def _get_num_channels(self):
        return 1

    def _get_num_freqs(self):
        return len(self.alpha_grid)

    def _get_freqs(self):
        return self.alpha_grid

    def result(self, num):
        """Yield cyclic score blocks with shape (``num``, ``len(alpha_grid)``)."""
        if len(self.alpha_grid) == 0:
            msg = 'alpha_grid must not be empty.'
            raise ValueError(msg)
        if self.window_size <= 0:
            msg = 'window_size must be greater than zero.'
            raise ValueError(msg)

        freqs = self.source.freqs
        df = freqs[1] - freqs[0]
        history = []
        frame_index = 0
        out = []
        for spectra in self.source.result(num):
            for spectrum in spectra:
                cross_frame = []
                pp_frame = []
                pm_frame = []
                for alpha in self.alpha_grid:
                    fp = freqs + alpha / 2.0
                    fm = freqs - alpha / 2.0
                    valid = (fm >= freqs[0]) & (fp <= freqs[-1]) & (freqs >= self.fmin) & (freqs <= self.fmax)
                    idx_p = (fp[valid] - freqs[0]) / df
                    idx_m = (fm[valid] - freqs[0]) / df
                    i0p = np.clip(np.floor(idx_p).astype(int), 0, len(freqs) - 2)
                    i0m = np.clip(np.floor(idx_m).astype(int), 0, len(freqs) - 2)
                    wp = idx_p - i0p
                    wm = idx_m - i0m
                    zp = (1.0 - wp) * spectrum[i0p] + wp * spectrum[i0p + 1]
                    zm = (1.0 - wm) * spectrum[i0m] + wm * spectrum[i0m + 1]
                    phase = np.exp(-1j * 2 * np.pi * alpha * frame_index / self.source.sample_freq)
                    cross_frame.append(zp * np.conj(zm) * phase)
                    pp_frame.append(np.abs(zp) ** 2)
                    pm_frame.append(np.abs(zm) ** 2)

                history.append((cross_frame, pp_frame, pm_frame))
                if len(history) >= self.window_size:
                    history = history[-self.window_size :]
                    score = np.empty(len(self.alpha_grid))
                    for ia in range(len(self.alpha_grid)):
                        cross = np.mean([item[0][ia] for item in history], axis=0)
                        pp = np.mean([item[1][ia] for item in history], axis=0)
                        pm = np.mean([item[2][ia] for item in history], axis=0)
                        score[ia] = np.nanmean(np.abs(cross) ** 2 / (pp * pm + self.eps)) if cross.size else np.nan
                    out.extend([score] * self.window_size if frame_index == self.window_size - 1 else [score])
                    while len(out) >= num:
                        yield np.asarray(out[:num])
                        out = out[num:]
                frame_index += 1
        if out:
            yield np.asarray(out)


class PeakRPM(TimeOut):
    """Convert cyclic score spectra to RPM estimates."""

    #: Cyclic score source.
    source = Instance(SpectraGenerator)

    #: One RPM estimate channel.
    num_channels = Property()

    #: A unique identifier for the object, based on its properties. (read-only)
    digest = Property(depends_on=['source.digest'])

    @cached_property
    def _get_digest(self):
        return digest(self)

    def _get_num_channels(self):
        return 1

    def result(self, num):
        """Yield RPM estimates with shape (``num``, 1)."""
        alpha_grid = self.source.freqs
        if self.source.num_channels != 1:
            msg = 'source must have one score channel.'
            raise ValueError(msg)

        for scores in self.source.result(num):
            rpm = np.empty((scores.shape[0], 1))
            for row_index, score in enumerate(scores):
                finite = np.isfinite(score)
                if not finite.any():
                    rpm[row_index, 0] = np.nan
                    continue
                imax = int(np.nanargmax(score))
                alpha = float(alpha_grid[imax])
                if 0 < imax < len(alpha_grid) - 1:
                    y0, y1, y2 = score[imax - 1 : imax + 2]
                    denom = y0 - 2.0 * y1 + y2
                    if np.isfinite(denom) and denom != 0.0:
                        offset = 0.5 * (y0 - y2) / denom
                        if np.isfinite(offset) and abs(offset) <= 1.0:
                            alpha += float(offset * (alpha_grid[1] - alpha_grid[0]))
                rpm[row_index, 0] = alpha * 60.0
            yield rpm
