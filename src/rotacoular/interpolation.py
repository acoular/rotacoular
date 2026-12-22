# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
"""Spatial interpolation for virtual rotating microphone arrays.

.. autosummary::
    :toctree: generated/

    RotatingInterpolator
    RotatingPlanarInterpolator
    RotatingPlanarLinearInterpolator
    RotatingConcentricCircleInterpolator
"""

from abc import abstractmethod
from itertools import zip_longest

import numpy as np
from acoular.base import AcoularBase, SamplesGenerator, TimeOut
from acoular.microphones import MicGeom
from scipy.ndimage import spline_filter1d
from scipy.spatial import Delaunay, QhullError
from traits.api import CArray, Enum, Instance, Property, Range

from .grids import ConcentricCircleGrid


_ROTATION_DEPENDENCIES = [
    'source.digest',
    'angle_source.digest',
    'mics.digest',
    'mics_virtual.digest',
    'axis_point',
    'axis_direction',
]


def _validate_streams(source, angle_source):
    """Check that the data stream has one synchronized angle per sample."""
    if angle_source.num_channels != 1:
        msg = 'The angle source must have exactly one channel.'
        raise ValueError(msg)
    if source.sample_freq != angle_source.sample_freq:
        msg = 'The sample frequencies of source and angle_source must match.'
        raise ValueError(msg)
    sample_count = source.num_samples
    angle_count = angle_source.num_samples
    if sample_count >= 0 and angle_count >= 0 and sample_count != angle_count:
        msg = 'The data and angle streams must have the same number of samples.'
        raise ValueError(msg)


def _paired_blocks(source, angle_source, num):
    """Yield matching data and angle blocks of up to ``num`` samples."""
    for samples, angles in zip_longest(source.result(num), angle_source.result(num)):
        if samples is None or angles is None or len(samples) != len(angles):
            msg = 'The data and angle streams must have the same number of samples.'
            raise ValueError(msg)
        yield samples, angles


class RotatingInterpolator(TimeOut):
    """Base class for interpolating time samples at rotating virtual microphones.

    Positive angles rotate the virtual geometry by the right-hand rule about the
    axis line. At zero angle, the virtual positions are used as supplied.
    The angle and microphone streams must start at the same sample and use the
    same sample frequency. Both streams must yield blocks of the requested size,
    except for a possibly shorter final block. Input columns correspond to the
    active physical microphones in :attr:`mics`, in geometry order.
    """

    #: Time-domain microphone data, with one column per active physical microphone.
    source = Instance(SamplesGenerator)

    #: Single-channel stream of rotation angles in radians, e.g. :class:`~rotacoular.trigger.TriggerAngle`.
    angle_source = Instance(SamplesGenerator)

    #: Physical microphone geometry.
    mics = Instance(MicGeom)

    #: Virtual microphone geometry at zero angle. Defaults to :attr:`mics` when omitted.
    mics_virtual = Instance(MicGeom)

    #: A point on the rotation axis in microphone coordinates.
    axis_point = CArray(dtype=float, shape=(3,), value=(0.0, 0.0, 0.0))

    #: Nonzero direction of the rotation axis in microphone coordinates, normalized before use.
    axis_direction = CArray(dtype=float, shape=(3,), value=(0.0, 0.0, 1.0))

    #: Number of active virtual microphones in the output.
    num_channels = Property(depends_on=['mics.num_mics', 'mics_virtual.num_mics'])

    #: Identifier for the input streams, geometries, and rotation axis.
    digest = Property(fget=AcoularBase._get_digest, depends_on=_ROTATION_DEPENDENCIES)

    def _get_num_channels(self):
        """Count the active microphones in the output geometry.

        Use the physical geometry when no virtual geometry is configured.
        Return zero if no geometry is available.
        """
        geometry = self.mics if self.mics_virtual is None else self.mics_virtual
        return 0 if geometry is None else geometry.num_mics

    def _validate_inputs(self):
        """Validate the required inputs and their stream metadata.

        Raises
        ------
        ValueError
            If a required input is missing, either stream has an incompatible
            channel count, the sample frequencies differ, or both sample counts
            are known and differ.
        """
        if self.source is None or self.angle_source is None or self.mics is None:
            msg = 'source, angle_source, and mics are required.'
            raise ValueError(msg)
        if self.source.num_channels != self.mics.num_mics:
            msg = 'The source channel count must match the number of active physical microphones.'
            raise ValueError(msg)
        _validate_streams(self.source, self.angle_source)

    @abstractmethod
    def _prepare_interpolation(self, physical, virtual, axis_direction):
        """Prepare an interpolator for the configured geometries and rotation axis.

        Parameters
        ----------
        physical : numpy.ndarray
            Active physical microphone positions in world coordinates, with shape
            ``(n_physical, 3)``. The row order matches the input sample columns.
        virtual : numpy.ndarray
            Active virtual microphone positions at zero angle in world coordinates,
            with shape ``(n_virtual, 3)``. The row order defines the output columns.
        axis_direction : numpy.ndarray
            Unit vector along the rotation axis in world coordinates, with shape ``(3,)``.

        Returns
        -------
        callable
            A function taking microphone samples of shape ``(n_samples, n_physical)``
            and rotated virtual positions of shape ``(n_samples, n_virtual, 3)`` in world
            coordinates. It returns samples of shape ``(n_samples, n_virtual)``.
        """

    def result(self, num=128):
        """Yield blocks of interpolated samples in active virtual microphone order.

        For each sample, rotate the virtual geometry by the corresponding angle
        and interpolate the measured data at the resulting positions.

        Parameters
        ----------
        num : int, optional
            Positive number of samples to request from each stream and yield per
            output block. The final block may be shorter. Defaults to 128.

        Yields
        ------
        numpy.ndarray
            Blocks of shape ``(samples, num_channels)``.
        """
        self._validate_inputs()

        physical = self.mics.pos.T
        virtual = physical if self.mics_virtual is None else self.mics_virtual.pos.T
        direction = self.axis_direction / np.linalg.norm(self.axis_direction)
        interpolate = self._prepare_interpolation(physical, virtual, direction)

        # Displacement from the chosen point on the axis to each virtual microphone.
        relative = virtual - self.axis_point
        # Component along the axis, which stays fixed during rotation.
        parallel = (relative @ direction)[:, np.newaxis] * direction
        # Perpendicular displacement from the axis to each virtual microphone.
        radial = relative - parallel
        # The radial vector turned 90 degrees in the positive rotation direction.
        tangent = np.cross(direction, relative)
        for samples, angles in _paired_blocks(self.source, self.angle_source, num):
            angles = angles[:, :, np.newaxis].astype(float, copy=False)
            rotated = virtual + (np.cos(angles) - 1.0) * radial + np.sin(angles) * tangent
            yield interpolate(samples, rotated)


class RotatingPlanarInterpolator(RotatingInterpolator):
    """Base class for rotating interpolation in a common microphone plane.

    The rotation axis must be perpendicular to the plane. Both geometries use
    3D world coordinates, which are projected into a shared 2D coordinate basis.
    """

    def _prepare_interpolation(self, physical, virtual, axis_direction):
        """Validate the shared plane and prepare interpolation in its 2D basis.

        Parameters
        ----------
        physical : numpy.ndarray
            Active physical microphone positions in world coordinates, with shape
            ``(n_physical, 3)``. These positions define the plane and its basis.
        virtual : numpy.ndarray
            Active virtual microphone positions at zero angle in world coordinates,
            with shape ``(n_virtual, 3)``. They must lie in the physical microphone plane.
        axis_direction : numpy.ndarray
            Unit vector along the rotation axis in world coordinates, with shape ``(3,)``.
            It must be perpendicular to the microphone plane.

        Returns
        -------
        callable
            A function that projects the rotated virtual positions into the same basis as
            the physical positions and evaluates the planar interpolator there.
        """
        if len(physical) < 3:
            msg = 'Planar interpolation requires at least three active physical microphones.'
            raise ValueError(msg)

        origin = physical.mean(axis=0)
        centered = physical - origin
        _, spread, axes = np.linalg.svd(centered, full_matrices=False)
        if spread[1] <= spread[0] * max(centered.shape) * np.finfo(float).eps:
            msg = 'The active physical microphone positions must be non-collinear.'
            raise ValueError(msg)

        normal = axes[2]
        tolerance = np.linalg.norm(centered, axis=1).max() * 1e-8
        if np.any(np.abs(centered @ normal) > tolerance):
            msg = 'The active physical microphone positions must be planar.'
            raise ValueError(msg)
        if np.any(np.abs((virtual - origin) @ normal) > tolerance):
            msg = 'The active virtual microphones must lie in the physical microphone plane.'
            raise ValueError(msg)

        basis = axes[:2].T
        interpolate = self._prepare_planar_interpolation(centered @ basis)

        def interpolate_rotated(samples, rotated):
            """Project a block of rotated positions into the plane and interpolate.

            Parameters
            ----------
            samples : numpy.ndarray
                Measured samples of shape ``(n_samples, n_physical)`` in physical
                microphone order.
            rotated : numpy.ndarray
                Rotated virtual positions in world coordinates, with shape
                ``(n_samples, n_virtual, 3)``.

            Returns
            -------
            numpy.ndarray
                Interpolated samples of shape ``(n_samples, n_virtual)``.
            """
            return interpolate(samples, (rotated - origin) @ basis)

        return interpolate_rotated

    @abstractmethod
    def _prepare_planar_interpolation(self, physical):
        """Prepare a method-specific interpolator from projected physical positions.

        Parameters
        ----------
        physical : numpy.ndarray
            Active physical microphone positions in the shared planar basis, with
            shape ``(n_physical, 2)``. The row order matches the input sample columns.

        Returns
        -------
        callable
            A function taking samples of shape ``(n_samples, n_physical)`` and
            projected query positions of shape ``(n_samples, n_virtual, 2)`` in the
            same basis. It returns samples of shape ``(n_samples, n_virtual)``.
        """


class RotatingPlanarLinearInterpolator(RotatingPlanarInterpolator):
    """Interpolate rotating virtual microphones using planar Delaunay triangles.

    Expand the physical hull about the mean active microphone position by
    :attr:`ghost_scale` and add a zero-valued vertex at each expanded boundary position.
    Use one Delaunay triangulation of the physical and ghost vertices and combine
    their samples using barycentric weights. The added vertices can change the
    triangulation inside the physical hull. A virtual position beyond the expanded
    hull raises a :class:`ValueError`.
    """

    #: Expansion factor for the ghost vertices about the mean microphone position. Must exceed 1.
    ghost_scale = Range(low=1.0, value=10.0, exclude_low=True)

    #: Identifier including the ghost scale.
    digest = Property(fget=AcoularBase._get_digest, depends_on=[*_ROTATION_DEPENDENCIES, 'ghost_scale'])

    def _prepare_planar_interpolation(self, physical):
        """Build a Delaunay triangulation with zero-valued ghost vertices.

        Parameters
        ----------
        physical : numpy.ndarray
            Active physical microphone positions in the shared planar basis, with
            shape ``(n_physical, 2)``. Each row supplies a distinct triangulation vertex.

        Returns
        -------
        callable
            A function that evaluates sample blocks using barycentric weights and
            raises an error if any query lies outside the expanded convex hull.
        """
        if len(np.unique(physical, axis=0)) != len(physical):
            msg = 'Planar linear interpolation requires distinct physical microphone positions.'
            raise ValueError(msg)
        try:
            physical_mesh = Delaunay(physical)
            hull_positions = physical[np.unique(physical_mesh.convex_hull)]
            center = physical.mean(axis=0)
            ghost_positions = center + self.ghost_scale * (hull_positions - center)
            mesh = Delaunay(np.vstack((physical, ghost_positions)))
        except QhullError as error:
            msg = 'The active physical microphone positions could not be triangulated.'
            raise ValueError(msg) from error
        if np.any(mesh.coplanar[:, 0] < len(physical)):
            msg = 'The planar triangulation could not distinguish all active physical microphones.'
            raise ValueError(msg)
        # All ghost vertices share a single zero-valued sample column.
        sample_columns = np.minimum(mesh.simplices, len(physical))

        def interpolate(samples, queries):
            """Evaluate each planar query using the matching row of measured samples.

            Parameters
            ----------
            samples : numpy.ndarray
                Measured samples of shape ``(n_samples, n_physical)``. The columns
                follow the physical microphone order. Ghost samples are supplied as zeros.
            queries : numpy.ndarray
                Rotated virtual microphone positions in the triangulation's planar
                basis, with shape ``(n_samples, n_virtual, 2)``.

            Returns
            -------
            numpy.ndarray
                Interpolated samples of shape ``(n_samples, n_virtual)``.

            Raises
            ------
            ValueError
                If any query lies outside the expanded convex hull.
            """
            # SciPy returns -1 for queries outside the expanded hull.
            triangles = mesh.find_simplex(queries)
            outside = triangles == -1
            if outside.any():
                row, channel = np.unravel_index(outside.argmax(), outside.shape)
                msg = (
                    f'Virtual microphone {channel} at sample {row} in the block lies outside the expanded convex hull.'
                )
                raise ValueError(msg)

            # Subtract the triangle's third vertex and apply SciPy's transform
            # to get the first two barycentric weights. All three sum to one.
            transforms = mesh.transform[triangles]
            offsets = queries - transforms[..., 2, :]
            first_weights = np.einsum('...ij,...j->...i', transforms[..., :2, :], offsets)
            weights = np.concatenate((first_weights, 1.0 - first_weights.sum(axis=-1, keepdims=True)), axis=-1)

            # Gather three vertex values from the matching time sample. Every
            # ghost vertex maps to the single zero column appended here.
            padded_samples = np.pad(samples, ((0, 0), (0, 1)))
            rows = np.arange(len(samples))[:, np.newaxis, np.newaxis]
            values = padded_samples[rows, sample_columns[triangles]]
            return np.einsum('...i,...i->...', values, weights)

        return interpolate


def _ring_indices(angles, count):
    """Return the lower sample index and fractional offset for each rotated point.

    ``angles`` contains one wrapped angle in radians per row. ``count`` is
    the number of equidistant points on the ring.
    """
    offsets = angles * (count / (2.0 * np.pi))
    lower = offsets.astype(np.intp)
    return (lower + np.arange(count)) % count, offsets - lower


def _linear_ring(samples, angles):
    """Blend neighboring points of each sample row at its wrapped angle."""
    count = samples.shape[1]
    indices, fraction = _ring_indices(angles, count)
    left = np.take_along_axis(samples, indices, axis=1)
    right = np.take_along_axis(samples, (indices + 1) % count, axis=1)
    return (1.0 - fraction) * left + fraction * right


def _cubic_ring(samples, angles):
    """Evaluate a periodic cubic spline for each sample row at its wrapped angle."""
    count = samples.shape[1]
    indices, fraction = _ring_indices(angles, count)
    coefficients = spline_filter1d(samples, axis=1, mode='grid-wrap')
    complement = 1.0 - fraction
    # The four cubic B-spline weights are shared by all points in a row.
    weights = (
        complement**3 / 6.0,
        (4.0 - 6.0 * fraction**2 + 3.0 * fraction**3) / 6.0,
        (4.0 - 6.0 * complement**2 + 3.0 * complement**3) / 6.0,
        fraction**3 / 6.0,
    )
    return sum(
        weight * np.take_along_axis(coefficients, (indices + offset) % count, axis=1)
        for offset, weight in zip((-1, 0, 1, 2), weights, strict=True)
    )


def _fourier_ring(samples, angles):
    """Shift each sample row by its wrapped angle using Fourier interpolation."""
    count = samples.shape[1]
    spectrum = np.fft.rfft(samples, axis=1)
    spectrum *= np.exp(1j * angles * np.arange(spectrum.shape[1]))
    if count % 2 == 0:
        # The unpaired Nyquist term represents a real cosine at fractional shifts.
        spectrum[:, -1] = spectrum[:, -1].real
    return np.fft.irfft(spectrum, n=count, axis=1)


class RotatingConcentricCircleInterpolator(TimeOut):
    """Rotate samples on a concentric grid by interpolating each ring in azimuth.

    At output azimuth ``phi``, read the input at ``phi + angle`` on the same
    ring. Positive angles follow the right-hand rule about the grid normal
    through its center. Both streams start at the same sample and have the same
    sampling rate. The input and output data columns follow :attr:`grid` order.

    The linear, periodic cubic spline, and Fourier methods wrap at the seam.
    Single-point rings pass through unchanged. Cubic and Fourier interpolation
    can produce values beyond the input range.
    """

    #: Real-valued data with one column per point in :attr:`grid`.
    source = Instance(SamplesGenerator)

    #: Single-channel stream of rotation angles in radians.
    angle_source = Instance(SamplesGenerator)

    #: The common input and output grid. Its center and normal define the rotation axis.
    grid = Instance(ConcentricCircleGrid)

    #: Periodic interpolation method. The default is ``'linear'``.
    method = Enum('linear', 'cubic', 'fourier')

    #: Number of output channels, equal to the number of grid points.
    num_channels = Property(depends_on=['grid.size'])

    #: Identifier for the input streams, grid, and interpolation method.
    digest = Property(
        fget=AcoularBase._get_digest, depends_on=['source.digest', 'angle_source.digest', 'grid.digest', 'method']
    )

    def _get_num_channels(self):
        """Return the number of grid points, or zero when no grid is assigned."""
        return 0 if self.grid is None else self.grid.size

    def result(self, num=128):
        """Yield blocks of interpolated samples in the grid's column order.

        Parameters
        ----------
        num : int, optional
            Number of samples to request from each stream and yield per block.
            The final block may contain fewer samples. Defaults to 128.

        Yields
        ------
        numpy.ndarray
            Real-valued blocks of shape ``(samples, grid.size)``.
        """
        if self.source is None or self.angle_source is None or self.grid is None:
            msg = 'source, angle_source, and grid are required.'
            raise ValueError(msg)
        if self.source.num_channels != self.grid.size:
            msg = 'The source channel count must match the number of grid points.'
            raise ValueError(msg)
        _validate_streams(self.source, self.angle_source)

        interpolate = {'linear': _linear_ring, 'cubic': _cubic_ring, 'fourier': _fourier_ring}[self.method]
        rings = self.grid.ring_slices
        for samples, angles in _paired_blocks(self.source, self.angle_source, num):
            wrapped = angles.astype(float, copy=False) % (2.0 * np.pi)
            result = np.empty(samples.shape, dtype=float)
            for ring in rings:
                values = samples[:, ring]
                result[:, ring] = values if values.shape[1] == 1 else interpolate(values, wrapped)
            yield result
