####################################################################################################
#                                          convention.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-30                                                                              #
#                                                                                                  #
# Purpose: The one definition of how FIDs relate to spectra and to the ppm axis, which is that of  #
#          the NIfTI-MRS standard (Appendix A): the frame the FIDs are in, the transform between   #
#          FID and spectrum, and the frequency and chemical shift of every spectral point.         #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
import numpy as np

from nifti_mrs_plus import ops


#***************#
#   constants   #
#***************#
# the chemical shift at the spectrometer frequency, in ppm, where the header gives none
# (SpecFreqChemShift): water for protons and deuterium, zero for carbon and phosphorus
CENTRE_PPM = {"1H": 4.65, "2H": 4.8, "13C": 0.0, "31P": 0.0}


#***********#
#   frame   #
#***********#
def reframe(x):
    """Between the standard's frame and the one a NIFTI_MRS object indexes in.

    NIfTI-MRS stores FIDs in a right-handed frame, and the tensors of this package are in that
    frame, as stored. Indexing a NIFTI_MRS object of the nifti_mrs package conjugates, into the
    left-handed frame FSL-MRS works in. The two differ by complex conjugation, which is its own
    inverse, so this one function goes either way.

    Args:
        x: Complex tensor on any backend, in either frame.

    Returns:
        The same data in the other frame.
    """
    return ops.conj(x)


#***************#
#   transform   #
#***************#
def to_spectrum(fid, axis=-1):
    """The spectrum of FIDs in the standard's frame.

    The plain discrete Fourier transform the standard defines,
    A_k = sum_m a_m e^{-2 pi i m k / n}, with the zero frequency moved to the centre, so the
    points run along "hz_axis" and "ppm_axis".

    Args:
        fid: Complex tensor on any backend.
        axis: The spectral axis: 4 in a batch of this package, 3 in one NIfTI-MRS array.

    Returns:
        Complex tensor with the shape of *fid*.
    """
    return _along(lambda x: ops.fftshift(ops.fft(x)), fid, axis)


def to_fid(spectrum, axis=-1):
    """Inverse of "to_spectrum"."""
    return _along(lambda x: ops.ifft(ops.ifftshift(x)), spectrum, axis)


def _along(transform, x, axis):
    """Apply a last-axis transform along *axis*: the backends' FFT takes no axis."""
    rank = len(ops.shape(x))
    axis %= rank
    if axis == rank - 1:
        return transform(x)
    forward = [d for d in range(rank) if d != axis] + [axis]
    back = list(range(axis)) + [rank - 1] + list(range(axis, rank - 1))
    return ops.transpose(transform(ops.transpose(x, forward)), back)


#**********#
#   axes   #
#**********#
def hz_axis(n, dwelltime):
    """Frequency of each point of a spectrum from "to_spectrum", in hertz, ascending.

    The standard's absolute frequency scale, increasing from left to right, relative to the
    spectrometer frequency.

    Args:
        n: Number of spectral points.
        dwelltime: Dwell time in seconds.

    Returns:
        Float array (n,).
    """
    return np.fft.fftshift(np.fft.fftfreq(n, dwelltime))


def ppm_axis(n, dwelltime, frequency, nucleus="1H", centre=None):
    """Chemical shift of each point of a spectrum from "to_spectrum", in ppm, descending.

    With omega = -gamma B0, a higher frequency on the absolute scale is a lower chemical shift
    for a nucleus of positive gyromagnetic ratio, so ppm falls where "hz_axis" rises.

    Args:
        n: Number of spectral points.
        dwelltime: Dwell time in seconds.
        frequency: Spectrometer frequency in megahertz.
        nucleus: Resonant nucleus, e.g. "1H"; picks the default *centre*.
        centre: Chemical shift at the spectrometer frequency in ppm, the header's
            SpecFreqChemShift where it has one. Defaults to "CENTRE_PPM" of the nucleus.

    Returns:
        Float array (n,).
    """
    if centre is None:
        centre = CENTRE_PPM[nucleus]
    return centre - hz_axis(n, dwelltime) / frequency
