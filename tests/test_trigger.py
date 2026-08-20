"""Tests for trigger detection."""

import acoular as ac
import numpy as np
from acoular.base import SamplesGenerator
from traits.api import CInt, Float

from rotacoular import EdgeTrigger, TriggerAngle


def test_edge_trigger_rising_and_falling():
    data = np.array(
        [
            [0.0, 2.0],
            [1.0, 1.0],
            [2.0, 0.0],
            [0.0, 2.0],
        ]
    )
    source = ac.TimeSamples(data=data, sample_freq=10.0)

    rising = np.concatenate(list(EdgeTrigger(source=source, threshold=1.0).result(2)))
    falling = np.concatenate(list(EdgeTrigger(source=source, threshold=1.0, rising=False).result(3)))

    assert np.array_equal(
        rising,
        np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 0.0],
                [0.0, 1.0],
            ]
        ),
    )
    assert np.array_equal(
        falling,
        np.array(
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [1.0, 0.0],
            ]
        ),
    )


def test_trigger_angle_interpolates_and_decimates():
    triggers = np.zeros((9, 2))
    triggers[[1, 5], 0] = 1.0
    triggers[[2, 6], 1] = 1.0
    source = ac.TimeSamples(data=triggers, sample_freq=8.0)

    angle = TriggerAngle(
        source=source,
        offset=0.5,
        num_per_rev=2,
        decimation_factor=2.0,
    )
    result = np.concatenate(list(angle.result(3)))

    assert angle.sample_freq == 4.0
    assert angle.num_samples == 5
    assert np.allclose(result[:, 0], 0.5 + (np.arange(5) * 2.0 - 1.0) * np.pi / 4.0)
    assert np.allclose(result[:, 1], 0.5 + (np.arange(5) * 2.0 - 2.0) * np.pi / 4.0)


class InfiniteTriggerSource(SamplesGenerator):
    """Small endless trigger source for streaming tests."""

    sample_freq = Float(8.0)
    num_channels = CInt(1)
    num_samples = CInt(-1)

    def result(self, num):
        index = 0
        while True:
            block = np.zeros((num, 1))
            samples = np.arange(index, index + num)
            block[((samples - 1) % 4) == 0, 0] = 1.0
            index += num
            yield block


def test_trigger_angle_streams_from_infinite_source():
    angle = TriggerAngle(source=InfiniteTriggerSource())
    generator = angle.result(3)

    first = next(generator)
    second = next(generator)

    assert angle.sample_freq == 8.0
    assert angle.num_samples == -1
    assert np.allclose(first[:, 0], (np.arange(3) - 1.0) * np.pi / 2.0)
    assert np.allclose(second[:, 0], (np.arange(3, 6) - 1.0) * np.pi / 2.0)

