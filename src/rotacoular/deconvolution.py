# ------------------------------------------------------------------------------
# Copyright (c) Acoular Development Team.
# ------------------------------------------------------------------------------
"""Deconvolution of streamed beamforming maps.

.. autosummary::
    :toctree: generated/

    BeamformingMapDeconvolver
"""

import numpy as np
from acoular.base import AcoularBase, SamplesGenerator, TimeOut
from acoular.fastFuncs import damasSolverGaussSeidel
from acoular.fbeamform import PointSpreadFunction
from scipy import linalg as spla
from scipy.optimize import minimize
from traits.api import Enum, Instance, Property, Range, property_depends_on


_BAND_DEPENDENCIES = ['psf.digest', 'psf.grid_indices', 'f_min', 'f_max', 'num_frequencies']


class BeamformingMapDeconvolver(TimeOut):
    """Deconvolve each beamforming map in a stream with a common band-averaged PSF.

    Supply the measured maps in linear power units, with one column per point
    of the PSF steering grid. A single map can be passed as a one-row
    :class:`~acoular.sources.TimeSamples` source. The output has one column
    per entry of ``psf.grid_indices``, in the given order. An empty selection
    uses all grid points. The acquired PSF responses define the output power
    units and should match the beamforming used to produce the input maps.

    The matrix is averaged uniformly per hertz over the band in linear power
    and cached in memory. Frequencies are evaluated on a copy of the supplied
    PSF configuration. DAMAS fits the observation rows at the candidate source
    positions. Elastic net fits all observation rows.
    """

    #: Input beamforming maps in linear power units.
    source = Instance(SamplesGenerator)

    #: Acoular point spread function, including subclasses with custom responses.
    psf = Instance(PointSpreadFunction)

    #: Lower band edge in Hz. Equal edges select a single frequency.
    f_min = Range(low=0.0, value=1000.0)

    #: Upper band edge in Hz.
    f_max = Range(low=0.0, value=1000.0)

    #: Number of equally spaced frequencies for a finite-width band.
    num_frequencies = Range(low=1, value=5)

    #: Nonnegative deconvolution method.
    method = Enum('damas', 'elastic_net')

    #: Number of DAMAS Gauss-Seidel iterations.
    n_iter = Range(low=1, value=100)

    #: Relaxation factor for DAMAS updates.
    damp = Range(low=0.0, high=1.0, value=1.0, exclude_low=True)

    #: Elastic-net L1 strength as a fraction of the all-zero solution threshold.
    l1 = Range(low=0.0, value=0.01)

    #: Elastic-net L2 strength relative to the largest singular value of the PSF matrix.
    ridge = Range(low=0.0, value=0.01)

    #: Number of candidate source positions represented in the output maps.
    num_channels = Property(depends_on=['psf.grid_indices', 'psf.steer.grid.size'])

    #: Identifier for the input maps, PSF band, and solver settings.
    digest = Property(
        fget=AcoularBase._get_digest,
        depends_on=['source.digest', *_BAND_DEPENDENCIES, 'method', 'n_iter', 'damp', 'l1', 'ridge'],
    )

    _band_psf = Property()

    def _get_num_channels(self):
        """Return the number of selected source positions, or the full grid size."""
        if self.psf is None:
            return 0
        return self.psf.grid_indices.size or self.psf.steer.grid.size

    @property_depends_on(_BAND_DEPENDENCIES)
    def _get__band_psf(self):
        """Evaluate and cache the linear-power mean of the configured PSF band."""
        if self.f_max < self.f_min:
            msg = 'f_max must be greater than or equal to f_min.'
            raise ValueError(msg)
        if self.f_min == self.f_max:
            frequencies = np.array([self.f_min])
        else:
            if self.num_frequencies < 2:
                msg = 'A finite-width band requires at least two frequency samples.'
                raise ValueError(msg)
            frequencies = np.linspace(self.f_min, self.f_max, self.num_frequencies)

        # Skip calculated properties when cloning so the original PSF is never evaluated.
        settings = [name for name in self.psf.copyable_trait_names() if name not in {'psf', 'digest'}]
        provider = self.psf.clone_traits(traits=settings)
        weights = np.ones(frequencies.size)
        if weights.size > 1:
            weights[[0, -1]] = 0.5
        weights /= weights.sum()

        matrix = np.zeros((provider.steer.grid.size, self.num_channels))
        for frequency, weight in zip(frequencies, weights, strict=True):
            provider.freq = frequency
            response = provider.psf
            if response.shape != matrix.shape:
                msg = f'The PSF returned shape {response.shape}. Expected {matrix.shape}.'
                raise ValueError(msg)
            matrix += weight * response
        if not np.isfinite(matrix).all():
            msg = 'The band-averaged PSF must contain finite values.'
            raise ValueError(msg)
        return matrix

    def _prepare_damas(self, matrix, indices):
        """Prepare DAMAS for the PSF matrix and its ordered source indices."""
        system = matrix[indices]
        diagonal = system.diagonal().copy()
        if not np.all(diagonal > 0.0):
            msg = 'DAMAS requires a positive PSF response at every source position.'
            raise ValueError(msg)
        # Acoular's kernel assumes a unit diagonal. Scale the corresponding data rows too.
        system /= diagonal[:, None]
        n_iter, damp = self.n_iter, self.damp

        def solve(block):
            """Return one DAMAS solution per measured map in ``block``."""
            dirty = block[:, indices] / diagonal
            recovered = np.zeros_like(dirty)
            damasSolverGaussSeidel(system, dirty, n_iter, damp, recovered)
            return recovered

        return solve

    def _prepare_elastic_net(self, matrix):
        """Prepare reusable normal equations for nonnegative elastic-net fitting."""
        gram = matrix.T @ matrix
        last = gram.shape[0] - 1
        spectral_power = spla.eigvalsh(gram, subset_by_index=(last, last))[0]
        if spectral_power <= 0.0:
            msg = 'The PSF matrix has no nonzero response.'
            raise ValueError(msg)
        operator_norm = np.sqrt(spectral_power)
        gram /= spectral_power
        gram.flat[:: gram.shape[0] + 1] += self.ridge**2
        l1 = self.l1
        bounds = [(0.0, None)] * gram.shape[0]

        def objective(power, rhs):
            """Return the elastic-net objective and gradient for scaled source powers."""
            quadratic = gram @ power
            return power @ (0.5 * quadratic - rhs), quadratic - rhs

        def solve(block):
            """Solve each measured map in ``block`` with independently scaled tolerances."""
            recovered = np.zeros((len(block), gram.shape[0]))
            for index, measured in enumerate(block):
                measured_norm = spla.norm(measured)
                if measured_norm:
                    rhs = matrix.T @ (measured / measured_norm) / operator_norm
                    # The L1 norm of nonnegative powers is their sum, with a constant gradient.
                    rhs -= l1 * max(rhs.max(), 0.0)

                    result = minimize(
                        objective,
                        np.zeros_like(rhs),
                        args=(rhs,),
                        method='L-BFGS-B',
                        jac=True,
                        bounds=bounds,
                        options={'ftol': 1e-13, 'gtol': 1e-9, 'maxiter': 2000},
                    )
                    if not result.success:
                        msg = f'The elastic-net solver did not converge. {result.message}'
                        raise RuntimeError(msg)
                    recovered[index] = result.x * (measured_norm / operator_norm)
            return recovered

        return solve

    def result(self, num=128):
        """Yield blocks containing one deconvolved power map per input row.

        Parameters
        ----------
        num : int, optional
            Number of maps to request from the source per block. The final
            block may be shorter. Defaults to 128.

        Yields
        ------
        numpy.ndarray
            Maps of shape ``(samples, num_channels)`` in selected source order.
        """
        if self.source is None or self.psf is None:
            msg = 'source and psf are required.'
            raise ValueError(msg)
        grid_size = self.psf.steer.grid.size
        if grid_size == 0 or self.source.num_channels != grid_size:
            msg = 'The source must have one channel per point of a nonempty PSF steering grid.'
            raise ValueError(msg)
        indices = self.psf.grid_indices
        if indices.ndim != 1 or np.any((indices < -grid_size) | (indices >= grid_size)):
            msg = 'PSF grid_indices must be a one-dimensional array of valid grid indices.'
            raise ValueError(msg)

        matrix = self._band_psf
        if self.method == 'damas':
            solve = self._prepare_damas(matrix, indices if indices.size else np.arange(grid_size))
        else:
            solve = self._prepare_elastic_net(matrix)
        for block in self.source.result(num):
            yield solve(block)
