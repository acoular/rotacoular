# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
"""Trigger detection for time-domain signals.

.. autosummary::
    :toctree: generated/

    EdgeTrigger
    TriggerAngle
"""

# acoular imports
from acoular.base import SamplesGenerator, TimeOut
from acoular.internal import digest

import numpy as np
from traits.api import Bool, Float, Instance, Int, Property, cached_property


class EdgeTrigger(TimeOut):
    """Detect threshold crossings in a time-domain source signal."""

    #: The input data source.
    source = Instance(SamplesGenerator)

    #: If ``True``, detect rising edges; otherwise detect falling edges.
    rising = Bool(True)

    #: Threshold value for edge detection.
    threshold = Float(1.0)

    #: A unique identifier for the object, based on its properties. (read-only)
    digest = Property(depends_on=['source.digest', 'rising', 'threshold'])

    @cached_property
    def _get_digest(self):
        return digest(self)

    def result(self, num):
        """Yield a signal that is one at threshold crossings and zero otherwise.

        Parameters
        ----------
        num : :obj:`int`
            Number of samples per block.

        Yields
        ------
        :class:`numpy.ndarray`
            Blocks with the same shape as the source data.
        """
        last_sample = None
        threshold = self.threshold
        for block in self.source.result(num):
            previous = np.empty_like(block)
            previous[0] = block[0] if last_sample is None else last_sample
            previous[1:] = block[:-1]

            if self.rising:
                yield ((previous < threshold) & (block >= threshold)).astype(block.dtype)
            else:
                yield ((previous > threshold) & (block <= threshold)).astype(block.dtype)

            last_sample = block[-1].copy()


class TriggerAngle(TimeOut):
    """Estimate rotation angle from an edge trigger stream."""

    #: The input trigger stream. Non-zero samples are interpreted as trigger events.
    source = Instance(SamplesGenerator)

    #: Rotation angle at the first trigger event, in radians.
    offset = Float(0.0)

    #: If true, angles decrease for clockwise rotation as viewed from the positive axis end.
    clockwise = Bool(False)

    #: Number of equidistant trigger events per revolution.
    num_per_rev = Int(1)

    #: Factor by which the output sample rate is lower than the source sample rate.
    decimation_factor = Float(1.0)

    #: Sampling frequency of output signal.
    sample_freq = Property(depends_on=['source.sample_freq', 'decimation_factor'])

    #: Number of output samples.
    num_samples = Property(depends_on=['source.num_samples', 'decimation_factor'])

    #: A unique identifier for the object, based on its properties. (read-only)
    digest = Property(depends_on=['source.digest', 'offset', 'clockwise', 'num_per_rev', 'decimation_factor'])

    @cached_property
    def _get_digest(self):
        return digest(self)

    def _get_sample_freq(self):
        self._validate_traits()
        return self.source.sample_freq / self.decimation_factor

    def _get_num_samples(self):
        self._validate_traits()
        if self.source.num_samples < 0:
            return self.source.num_samples
        return int(np.ceil(self.source.num_samples / self.decimation_factor))

    def _validate_traits(self):
        if self.decimation_factor <= 0.0:
            msg = 'decimation_factor must be greater than zero.'
            raise ValueError(msg)
        if self.num_per_rev <= 0:
            msg = 'num_per_rev must be greater than zero.'
            raise ValueError(msg)

    def _angle_block(self, sample_positions, trigger_samples, final_sample=None):
        angles = np.empty((sample_positions.size, self.num_channels), dtype=float)
        direction = -1.0 if self.clockwise else 1.0
        angle_step = direction * 2.0 * np.pi / self.num_per_rev
        first_sample = 0.0
        last_sample = sample_positions[-1] if final_sample is None else final_sample

        for channel, samples in enumerate(trigger_samples):
            samples = np.asarray(samples, dtype=float)
            trigger_angles = self.offset + np.arange(samples.size, dtype=float) * angle_step
            support_samples = [*samples]
            support_angles = [*trigger_angles]
            first_slope = (trigger_angles[1] - trigger_angles[0]) / (samples[1] - samples[0])
            last_slope = (trigger_angles[-1] - trigger_angles[-2]) / (samples[-1] - samples[-2])

            if first_sample < samples[0]:
                support_samples.insert(0, first_sample)
                support_angles.insert(0, trigger_angles[0] + (first_sample - samples[0]) * first_slope)
            if last_sample > samples[-1]:
                support_samples.append(last_sample)
                support_angles.append(trigger_angles[-1] + (last_sample - samples[-1]) * last_slope)

            angles[:, channel] = np.interp(sample_positions, support_samples, support_angles)
        return angles

    def result(self, num):
        """Yield estimated rotation angle blocks.

        Parameters
        ----------
        num : :obj:`int`
            Number of samples per block.

        Yields
        ------
        :class:`numpy.ndarray`
            Angle blocks with shape (``num``, :attr:`num_channels`). The final block may be shorter.
        """
        self._validate_traits()
        trigger_samples = [[] for _ in range(self.source.num_channels)]
        out = []
        out_index = 0
        source_offset = 0

        for block in self.source.result(num):
            for channel in range(block.shape[1]):
                trigger_samples[channel].extend((np.flatnonzero(block[:, channel]) + source_offset).tolist())
            source_offset += block.shape[0]
            out_index = self._append_ready_samples(trigger_samples, out_index, out)
            while len(out) >= num:
                yield np.asarray(out[:num])
                del out[:num]

        final_sample = source_offset - 1
        if final_sample < 0:
            return
        if any(len(channel_samples) < 2 for channel_samples in trigger_samples):
            msg = 'Need at least two trigger samples per channel.'
            raise ValueError(msg)
        self._append_ready_samples(trigger_samples, out_index, out, final_sample=final_sample)
        for start in range(0, len(out), num):
            yield np.asarray(out[start : start + num])

    def _append_ready_samples(self, trigger_samples, out_index, out, final_sample=None):
        if any(len(channel_samples) < 2 for channel_samples in trigger_samples):
            return out_index
        ready_until = final_sample
        if ready_until is None:
            ready_until = min(channel_samples[-1] for channel_samples in trigger_samples)

        sample_positions = []
        while True:
            if self.source.num_samples >= 0 and out_index >= self.num_samples:
                break
            sample_position = out_index * self.decimation_factor
            if sample_position > ready_until:
                break
            sample_positions.append(sample_position)
            out_index += 1

        if sample_positions:
            out.extend(self._angle_block(np.asarray(sample_positions), trigger_samples, final_sample))
        return out_index

