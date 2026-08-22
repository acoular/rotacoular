# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
"""Streaming cyclic RPM estimation.

.. autosummary::
    :toctree: generated/

    ShortTimeFFTOut
    CyclicScore
    BlockCyclicScore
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
    """Compute streaming one-channel short-time Fourier spectra.

    The generator reads one time-domain channel and yields complex one-sided
    spectra. Each yielded spectrum is one STFT frame.
    """

    #: Time-domain source that provides the input samples.
    source = Instance(SamplesGenerator)

    #: Selected input channel.
    channel = Int(0)

    #: Window length in time-domain samples.
    nperseg = Int(2048)

    #: Hop size between consecutive STFT frames in time-domain samples.
    hop = Int(1024)

    #: FFT length in samples. If zero, :attr:`nperseg` is used.
    nfft = Int(0)

    #: Sampling frequency of the STFT frame stream in Hz.
    sample_freq = Property(depends_on=['source.sample_freq', 'hop'])

    #: Number of selected output channels.
    num_channels = Property()

    #: Number of STFT frames produced from the input source.
    num_samples = Property(depends_on=['source.num_samples', 'nperseg', 'hop'])

    #: Number of one-sided FFT frequency bins.
    num_freqs = Property(depends_on=['nperseg', 'nfft'])

    #: Frequency vector of the one-sided FFT bins in Hz.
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
        """Yield STFT frames.

        Parameters
        ----------
        num : int, optional
            Number of STFT frames per yielded block.

        Yields
        ------
        ndarray
            Complex spectra with shape ``(num, num_freqs)``. The final yielded
            block may contain fewer than ``num`` STFT frames.
        """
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
    """Compute moving-window cyclic scores from STFT frames.

    For each cyclic frequency in :attr:`alpha_grid`, the score is computed from
    interpolated sidebands at ``f + alpha / 2`` and ``f - alpha / 2`` within the
    analysis band.

    Notes
    -----
    The cyclic cross spectrum and the two sideband auto powers are averaged over
    :attr:`window_size` STFT frames before the normalized score is formed. Cyclic
    frequencies with no valid sideband bins keep a score of zero.
    """

    #: STFT source that provides complex spectra.
    source = Instance(SpectraGenerator)

    #: Candidate cyclic frequencies in Hz.
    alpha_grid = CArray(dtype=float)

    #: Lower analysis-band frequency in Hz.
    fmin = Float(500.0)

    #: Upper analysis-band frequency in Hz.
    fmax = Float(2000.0)

    #: Number of STFT frames in the moving average.
    window_size = Int(32)

    #: Regularization value added to the sideband power product.
    eps = Float(1e-12)

    #: Number of cyclic score channels.
    num_channels = Property()

    #: Number of cyclic-frequency score bins.
    num_freqs = Property(depends_on=['alpha_grid'])

    #: Cyclic-frequency vector in Hz.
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
        """Yield moving-window cyclic score spectra.

        Parameters
        ----------
        num : int
            Number of score spectra per yielded block.

        Yields
        ------
        ndarray
            Score spectra with shape ``(num, len(alpha_grid))``. The final
            yielded block may contain fewer than ``num`` score spectra.
        """
        if len(self.alpha_grid) == 0:
            msg = 'alpha_grid must not be empty.'
            raise ValueError(msg)
        if self.window_size <= 0:
            msg = 'window_size must be greater than zero.'
            raise ValueError(msg)

        freqs = self.source.freqs
        df = freqs[1] - freqs[0]
        alpha_data = []
        for alpha in self.alpha_grid:
            # Precompute sideband interpolation for the selected analysis band.
            fp = freqs + alpha / 2.0
            fm = freqs - alpha / 2.0
            valid = (fm >= freqs[0]) & (fp <= freqs[-1]) & (freqs >= self.fmin) & (freqs <= self.fmax)
            idx_p = (fp[valid] - freqs[0]) / df
            idx_m = (fm[valid] - freqs[0]) / df
            i0p = np.clip(np.floor(idx_p).astype(int), 0, len(freqs) - 2)
            i0m = np.clip(np.floor(idx_m).astype(int), 0, len(freqs) - 2)
            alpha_data.append((alpha, i0p, i0m, idx_p - i0p, idx_m - i0m))

        buffers = [
            (
                np.zeros((self.window_size, len(i0p)), dtype=complex),
                np.zeros((self.window_size, len(i0p))),
                np.zeros((self.window_size, len(i0p))),
                np.zeros(len(i0p), dtype=complex),
                np.zeros(len(i0p)),
                np.zeros(len(i0p)),
            )
            for _, i0p, _, _, _ in alpha_data
        ]
        frame_index = 0
        out = []
        for spectra in self.source.result(num):
            block_scores = np.zeros((spectra.shape[0], len(self.alpha_grid)))
            block_frame_indices = frame_index + np.arange(spectra.shape[0])

            for ia, ((alpha, i0p, i0m, wp, wm), buffer) in enumerate(zip(alpha_data, buffers, strict=True)):
                if len(i0p) == 0:
                    continue

                cross_buffer, pp_buffer, pm_buffer, cross_sum, pp_sum, pm_sum = buffer
                # Interpolate upper and lower sidebands for all STFT frames in the block.
                zp = (1.0 - wp) * spectra[:, i0p] + wp * spectra[:, i0p + 1]
                zm = (1.0 - wm) * spectra[:, i0m] + wm * spectra[:, i0m + 1]
                # Demodulate each cross product to the current cyclic frequency.
                phase = np.exp(-1j * 2 * np.pi * alpha * block_frame_indices / self.source.sample_freq)
                cross_block = zp * np.conj(zm) * phase[:, np.newaxis]
                pp_block = np.abs(zp) ** 2
                pm_block = np.abs(zm) ** 2

                for block_index, current_frame in enumerate(block_frame_indices):
                    # Update rolling sums without recomputing the full moving average.
                    buffer_index = current_frame % self.window_size
                    if current_frame >= self.window_size:
                        cross_sum -= cross_buffer[buffer_index]
                        pp_sum -= pp_buffer[buffer_index]
                        pm_sum -= pm_buffer[buffer_index]

                    cross_buffer[buffer_index] = cross_block[block_index]
                    pp_buffer[buffer_index] = pp_block[block_index]
                    pm_buffer[buffer_index] = pm_block[block_index]
                    cross_sum += cross_block[block_index]
                    pp_sum += pp_block[block_index]
                    pm_sum += pm_block[block_index]

                    if current_frame >= self.window_size - 1:
                        cross = cross_sum / self.window_size
                        pp = pp_sum / self.window_size
                        pm = pm_sum / self.window_size
                        block_scores[block_index, ia] = np.mean(np.abs(cross) ** 2 / (pp * pm + self.eps))

            for block_index, current_frame in enumerate(block_frame_indices):
                # Repeat the first complete-window score to preserve source length.
                if current_frame == self.window_size - 1:
                    out.extend([block_scores[block_index].copy()] * self.window_size)
                elif current_frame >= self.window_size:
                    out.append(block_scores[block_index].copy())
                while len(out) >= num:
                    yield np.asarray(out[:num])
                    out = out[num:]
            frame_index += spectra.shape[0]
        if out:
            yield np.asarray(out)


class BlockCyclicScore(SpectraOut):
    """Compute cyclic scores from non-overlapping averaged STFT frame blocks.

    This class uses the same cyclic score as :class:`CyclicScore`, but averages
    over consecutive blocks of :attr:`num_per_average` STFT frames instead of a
    moving window.

    Notes
    -----
    Incomplete final source blocks are ignored. Cyclic frequencies with no valid
    sideband bins keep a score of zero.
    """

    #: STFT source that provides complex spectra.
    source = Instance(SpectraGenerator)

    #: Candidate cyclic frequencies in Hz.
    alpha_grid = CArray(dtype=float)

    #: Lower analysis-band frequency in Hz.
    fmin = Float(500.0)

    #: Upper analysis-band frequency in Hz.
    fmax = Float(2000.0)

    #: Number of consecutive STFT frames per block average.
    num_per_average = Int(32)

    #: Regularization value added to the sideband power product.
    eps = Float(1e-12)

    #: Number of cyclic score channels.
    num_channels = Property()

    #: Sampling frequency of the averaged score spectrum stream in Hz.
    sample_freq = Property(depends_on=['source.sample_freq', 'num_per_average'])

    #: Number of complete averaged score spectra.
    num_samples = Property(depends_on=['source.num_samples', 'num_per_average'])

    #: Number of cyclic-frequency score bins.
    num_freqs = Property(depends_on=['alpha_grid'])

    #: Cyclic-frequency vector in Hz.
    freqs = Property(depends_on=['alpha_grid'])

    #: A unique identifier for the object, based on its properties. (read-only)
    digest = Property(depends_on=['source.digest', 'alpha_grid', 'fmin', 'fmax', 'num_per_average', 'eps'])

    @cached_property
    def _get_digest(self):
        return digest(self)

    def _get_num_channels(self):
        return 1

    def _get_sample_freq(self):
        if self.num_per_average <= 0:
            msg = 'num_per_average must be greater than zero.'
            raise ValueError(msg)
        return self.source.sample_freq / self.num_per_average

    def _get_num_samples(self):
        if self.num_per_average <= 0:
            msg = 'num_per_average must be greater than zero.'
            raise ValueError(msg)
        if self.source.num_samples < 0:
            return -1
        return self.source.num_samples // self.num_per_average

    def _get_num_freqs(self):
        return len(self.alpha_grid)

    def _get_freqs(self):
        return self.alpha_grid

    def result(self, num):
        """Yield block-averaged cyclic score spectra.

        Parameters
        ----------
        num : int
            Number of score spectra per yielded block.

        Yields
        ------
        ndarray
            Score spectra with shape ``(num, len(alpha_grid))``. The final
            yielded block may contain fewer than ``num`` score spectra.
        """
        if len(self.alpha_grid) == 0:
            msg = 'alpha_grid must not be empty.'
            raise ValueError(msg)
        if self.num_per_average <= 0:
            msg = 'num_per_average must be greater than zero.'
            raise ValueError(msg)

        freqs = self.source.freqs
        df = freqs[1] - freqs[0]
        alpha_data = []
        for alpha in self.alpha_grid:
            # Precompute sideband interpolation for the selected analysis band.
            fp = freqs + alpha / 2.0
            fm = freqs - alpha / 2.0
            valid = (fm >= freqs[0]) & (fp <= freqs[-1]) & (freqs >= self.fmin) & (freqs <= self.fmax)
            idx_p = (fp[valid] - freqs[0]) / df
            idx_m = (fm[valid] - freqs[0]) / df
            i0p = np.clip(np.floor(idx_p).astype(int), 0, len(freqs) - 2)
            i0m = np.clip(np.floor(idx_m).astype(int), 0, len(freqs) - 2)
            alpha_data.append((alpha, i0p, i0m, idx_p - i0p, idx_m - i0m))

        frame_index = 0
        out = []
        for spectra in self.source.result(self.num_per_average):
            # Match Acoular block semantics by dropping the incomplete average.
            if spectra.shape[0] < self.num_per_average:
                break

            score = np.zeros(len(self.alpha_grid))
            frame_indices = frame_index + np.arange(spectra.shape[0])
            for ia, (alpha, i0p, i0m, wp, wm) in enumerate(alpha_data):
                if len(i0p) == 0:
                    continue

                # Interpolate sidebands, demodulate, then average the cyclic moments.
                zp = (1.0 - wp) * spectra[:, i0p] + wp * spectra[:, i0p + 1]
                zm = (1.0 - wm) * spectra[:, i0m] + wm * spectra[:, i0m + 1]
                phase = np.exp(-1j * 2 * np.pi * alpha * frame_indices / self.source.sample_freq)
                cross = np.mean(zp * np.conj(zm) * phase[:, np.newaxis], axis=0)
                pp = np.mean(np.abs(zp) ** 2, axis=0)
                pm = np.mean(np.abs(zm) ** 2, axis=0)
                score[ia] = np.mean(np.abs(cross) ** 2 / (pp * pm + self.eps))

            out.append(score)
            if len(out) == num:
                yield np.asarray(out)
                out = []
            frame_index += spectra.shape[0]
        if out:
            yield np.asarray(out)


class PeakRPM(TimeOut):
    """Convert cyclic score spectra to RPM estimates.

    Each input score spectrum is reduced to the cyclic frequency with the
    strongest score. The selected cyclic frequency is converted from Hz to RPM.
    """

    #: Cyclic score source with one channel and :attr:`freqs` in Hz.
    source = Instance(SpectraGenerator)

    #: Number of RPM estimate channels.
    num_channels = Property()

    #: A unique identifier for the object, based on its properties. (read-only)
    digest = Property(depends_on=['source.digest'])

    @cached_property
    def _get_digest(self):
        return digest(self)

    def _get_num_channels(self):
        return 1

    def result(self, num):
        """Yield RPM estimates.

        Parameters
        ----------
        num : int
            Number of RPM estimates per yielded block.

        Yields
        ------
        ndarray
            RPM estimates with shape ``(num, 1)``. The final yielded block may
            contain fewer than ``num`` estimates.
        """
        alpha_grid = self.source.freqs
        if self.source.num_channels != 1:
            msg = 'source must have one score channel.'
            raise ValueError(msg)

        for scores in self.source.result(num):
            rpm = np.empty((scores.shape[0], 1))
            for row_index, score in enumerate(scores):
                imax = int(np.argmax(score))
                alpha = float(alpha_grid[imax])
                if 0 < imax < len(alpha_grid) - 1:
                    # Refine the peak location with a three-point parabola.
                    y0, y1, y2 = score[imax - 1 : imax + 2]
                    denom = y0 - 2.0 * y1 + y2
                    if denom != 0.0:
                        offset = 0.5 * (y0 - y2) / denom
                        if abs(offset) <= 1.0:
                            alpha += float(offset * (alpha_grid[1] - alpha_grid[0]))
                rpm[row_index, 0] = alpha * 60.0
            yield rpm
