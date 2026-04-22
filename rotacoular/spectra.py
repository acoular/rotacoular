# -*- coding: utf-8 -*-
# pylint: disable-msg=E0611, E1101, E1103, C0103, R0901, R0902, R0903, R0904
# pylint: disable-msg=W0232
# ------------------------------------------------------------------------------
# Copyright (c) 2007-2021, Acoular Development Team.
# ------------------------------------------------------------------------------
"""Estimation of power spectra and related tools

.. autosummary::
    :toctree: generated/

    PowerSpectraComplex
    PowerSpectraDR
"""


import numpy as np

from traits.api import Int, Property, cached_property, property_depends_on

from acoular.internal import digest
from acoular.spectra import PowerSpectra as acPowerSpectra
from acoular.fastFuncs import calcCSM


class PowerSpectra(acPowerSpectra):
    def calc_csm(self):
        """
        Calculate the CSM for the given source data.

        This method computes the CSM by performing a block-wise Fast Fourier Transform (FFT) on the
        source data, applying a window function, and averaging the results. Only the upper
        triangular part of the matrix is computed for efficiency, and the lower triangular part is
        constructed via transposition and complex conjugation.

        Returns
        -------
        :obj:`numpy.ndarray`
            The computed cross spectral matrix as an array of shape ``(n, m, m)`` of complex values
            for ``n`` frequencies and ``m`` channels as in :attr:`~BaseSpectra.num_channels`.

        Examples
        --------
        >>> import numpy as np
        >>> from acoular import TimeSamples
        >>> from acoular.spectra import PowerSpectra
        >>>
        >>> data = np.random.rand(1000, 4)
        >>> ts = TimeSamples(data=data, sample_freq=51200)
        >>> print(ts.num_channels, ts.num_samples, ts.sample_freq)
        4 1000 51200.0
        >>> ps = PowerSpectra(source=ts, block_size=128, window='Blackman')
        >>> ps.csm.shape
        (65, 4, 4)
        """
        t = self.source
        wind = self.window_(self.block_size)
        weight = np.dot(wind, wind)
        wind = wind[np.newaxis, :].swapaxes(0, 1)
        numfreq = int(self.block_size / 2 + 1)
        csm_shape = (numfreq, t.num_channels, t.num_channels)
        csm_upper = np.zeros(csm_shape, dtype=self.precision)
        # get time data blockwise
        # use faster rfft if input is real, otherwise full fft
        if self.source_isreal:
            fft_func = np.fft.rfft
        else:
            fft_func = np.fft.fft

        for data in self._get_source_data():
            ft = fft_func(data * wind, None, 0).astype(self.precision)
            calcCSM(
                csm_upper, ft
            )  # only upper triangular part of matrix is calculated (for speed reasons)

        # create the full csm matrix via transposing and complex conj.
        csm_lower = csm_upper.conj().transpose(0, 2, 1)
        [
            np.fill_diagonal(csm_lower[cntFreq, :, :], 0)
            for cntFreq in range(csm_lower.shape[0])
        ]
        csm = csm_lower + csm_upper
        # onesided spectrum: multiplication by 2.0=sqrt(2)^2
        return csm * (2.0 / self.block_size / weight / self.num_blocks)

    #: --------------------------------
    # TODO: This should be done by checking source.dtype or so in the future
    source_isreal = Property(desc="check if source type is real")

    @cached_property
    def _get_source_isreal(self):
        return np.isrealobj(next(self.source.result(1)))

    #  --------------------------------

    # generator that yields the time data blocks for every channel (with optional overlap)
    def _get_source_data(self):
        bs = self.block_size
        if self.source_isreal:
            temp = np.empty((2 * bs, self.num_channels))
        else:
            temp = np.empty((2 * bs, self.num_channels), dtype=complex)
        pos = bs
        posinc = bs / self.overlap_
        for data_block in self.source.result(bs):
            ns = data_block.shape[0]
            temp[bs : bs + ns] = data_block  # fill from right
            while pos + bs <= bs + ns:
                yield temp[int(pos) : int(pos + bs)]
                pos += posinc
            else:
                temp[0:bs] = temp[bs:]  # copy to left
                pos -= bs


class PowerSpectraDR(PowerSpectra):
    #: Number of iterations for CSM approximation.
    n_iter = Int(50, desc="number of iterations for CSM approximation")

    # internal identifier
    digest = Property(
        depends_on=[
            "source.digest",
            "block_size",
            "window",
            "overlap",
            "precision",
            "n_iter",
        ],
    )

    @cached_property
    def _get_digest(self):
        return digest(self)

    @property_depends_on("digest")
    def _get_csm(self):
        # my csm recon algo
        # csm = self.calc_csm()
        fullcsm = self.calc_csm()
        csm = fullcsm[self.ind_low : self.ind_high]
        nc = csm.shape[-1]
        idiag = np.arange(nc)
        # calculate amplitude of entries
        for ind in range(csm.shape[0]):
            ac = np.absolute(csm[ind])
            # get csm diagonal
            dia = np.diag(ac)
            # get position and value of maximum in diagonal (position maybe not needed)
            # indmaxdia = argmax(dia)
            # max_dia = dia[indmaxdia]
            max_dia = max(dia)
            # get maximum from off-diagonal values
            max_off = (ac - np.diag(dia)).max()
            # calculate 1st diag approximation with correction factor
            new_dia = dia * (max_off / max_dia)
            # loop to approximate further
            for i in range(self.n_iter):
                # from diag new theoretical mode amplitudes
                mode_amps = new_dia**0.5
                # calculate csm amp estimate
                new_ac = mode_amps[:, np.newaxis] * mode_amps[np.newaxis, :]
                # calculate difference to actual csm
                diff = ac - new_ac  # probably mostly positive vals
                # set diag of diff to 0 (this is unwanted info)
                diff[idiag, idiag] = 0
                # correct diagonal by average offset
                new_dia += np.sum(diff, axis=0) / (nc - 1)
                # set negative values to zero
                new_dia[new_dia < 0] = 0
            # set approximated new diag into csm
            csm[ind, idiag, idiag] = new_dia
        fullcsm[self.ind_low : self.ind_high] = csm
        return fullcsm
