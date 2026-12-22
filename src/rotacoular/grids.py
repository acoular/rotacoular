# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
"""Grid geometries for rotating-source analysis.

.. autosummary::
    :toctree: generated/

    ConcentricCircleGrid
"""

from itertools import accumulate, pairwise

import numpy as np
from acoular.base import AcoularBase
from acoular.grids import Grid
from traits.api import Property, Range, Tuple, property_depends_on


class ConcentricCircleGrid(Grid):
    """Arrange points on equally spaced concentric circles in a plane.

    The radii start at :attr:`r_min` and advance by :attr:`increment` up to
    :attr:`r_max`. Each positive-radius ring has the nearest integer to its
    circumference divided by the increment, with at least one point. Ring zero
    starts at azimuth zero and each successive ring advances that starting angle
    by the golden angle. A zero-radius ring contains only the center point.

    Azimuth zero is the projection of global +x onto the plane, or projected
    +y when the normal is parallel to x. Positive azimuth follows the right-hand
    rule about :attr:`normal`. :attr:`rings` lists the polar coordinates from
    the innermost ring outward. :attr:`ring_slices` gives the corresponding
    column ranges in :attr:`pos` and in flat beamforming maps on this grid.
    """

    #: Radius of the innermost ring in metres.
    r_min = Range(low=0.0, value=0.0)

    #: Upper bound on the ring radii in metres.
    r_max = Range(low=0.0, value=1.0)

    #: Radial spacing and target arc spacing in metres.
    increment = Range(low=0.0, value=0.1, exclude_low=True)

    #: Cartesian coordinates of the center in metres.
    center = Tuple((0.0, 0.0, 0.0))

    #: Nonzero Cartesian normal to the plane. Its magnitude does not set the grid scale.
    normal = Tuple((0.0, 0.0, 1.0))

    #: Tuple of (radius, azimuths) pairs. Azimuths increase in radians without wrapping.
    rings = Property()

    #: Tuple of slices indexing the points on each ring in the flattened grid.
    ring_slices = Property()

    #: Identifier for the radial spacing, center, and orientation.
    digest = Property(
        fget=AcoularBase._get_digest,
        depends_on=['r_min', 'r_max', 'increment', 'center', 'normal'],
    )

    @property_depends_on(['r_min', 'r_max', 'increment'])
    def _get_rings(self):
        """Compute the radii and ordered azimuths of the rings."""
        if self.r_max < self.r_min:
            msg = 'r_max must be greater than or equal to r_min.'
            raise ValueError(msg)

        steps = (self.r_max - self.r_min) / self.increment
        last_index = int(steps)
        # Include the last ring when rounding places it one float above r_max.
        next_radius = self.r_min + (last_index + 1) * self.increment
        if steps > last_index and next_radius <= np.nextafter(self.r_max, np.inf):
            last_index += 1
        golden_angle = np.pi * (3.0 - np.sqrt(5.0))
        rings = []
        for index in range(last_index + 1):
            radius = min(self.r_min + index * self.increment, self.r_max)
            count = max(1, round(2.0 * np.pi * radius / self.increment))
            azimuths = index * golden_angle + (2.0 * np.pi / count) * np.arange(count)
            azimuths.setflags(write=False)
            rings.append((radius, azimuths))
        return tuple(rings)

    @property_depends_on(['rings'])
    def _get_ring_slices(self):
        """Locate each ring's contiguous range in the flattened grid."""
        offsets = accumulate((len(azimuths) for _, azimuths in self.rings), initial=0)
        return tuple(slice(start, stop) for start, stop in pairwise(offsets))

    @property_depends_on(['ring_slices'])
    def _get_size(self):
        """Return the total number of points across all rings."""
        return self.ring_slices[-1].stop

    @property_depends_on(['size'])
    def _get_shape(self):
        """Return the flat shape of the grid, since ring lengths vary."""
        return (self.size,)

    @property_depends_on(['digest'])
    def _get_pos(self):
        """Convert the ring coordinates to Cartesian columns in their original order."""
        normal = np.asarray(self.normal, dtype=float)
        length = np.hypot.reduce(normal)
        if length == 0.0:
            msg = 'normal must be nonzero.'
            raise ValueError(msg)
        normal /= length
        # The cross product avoids subtracting nearly parallel vectors.
        tangent = np.cross(normal, (1.0, 0.0, 0.0))
        if not tangent.any():
            tangent = np.cross(normal, (0.0, 1.0, 0.0))
        tangent /= np.hypot.reduce(tangent)
        zero_azimuth = np.cross(tangent, normal)

        center = np.asarray(self.center)[:, None]
        positions = np.empty((3, self.size))
        for (radius, azimuths), columns in zip(self.rings, self.ring_slices, strict=True):
            positions[:, columns] = center + radius * (
                np.outer(zero_azimuth, np.cos(azimuths)) + np.outer(tangent, np.sin(azimuths))
            )
        return positions
