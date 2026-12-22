# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
"""Extends Acoular for rotating sources.

.. autosummary::
    :toctree: generated/

    cyclic
    foo
    interpolation
    trigger
"""

from .cyclic import BlockCyclicScore, CyclicScore, PeakRPM, ShortTimeFFTOut
from .interpolation import RotatingInterpolator, RotatingPlanarInterpolator, RotatingPlanarLinearInterpolator
from .trigger import EdgeTrigger, TriggerAngle
