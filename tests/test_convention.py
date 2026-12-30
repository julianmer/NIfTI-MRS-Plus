####################################################################################################
#                                       test_convention.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-12-30                                                                              #
#                                                                                                  #
# Purpose: Tests that the package follows the NIfTI-MRS standard's convention: the batched tensor  #
#          is what the file stores, a line lands at its chemical shift, and the transform and      #
#          axes are the standard's on every available backend.                                     #
#                                                                                                  #
####################################################################################################

import importlib.util

import nibabel as nib
import numpy as np
import pytest

from nifti_mrs.create_nmrs import gen_nifti_mrs
from nifti_mrs_plus import NIfTI_MRS_Plus, Backend
from nifti_mrs_plus.convention import (CENTRE_PPM, hz_axis, ppm_axis, reframe, to_fid,
                                       to_spectrum)
from nifti_mrs_plus.ops import to_numpy


N, DWELL, F0 = 2048, 1 / 2000, 123.2
_rng = np.random.default_rng(0)

BACKENDS = [Backend.NUMPY] + [backend for backend, module in (
    (Backend.PYTORCH, "torch"), (Backend.JAX, "jax"), (Backend.TENSORFLOW, "tensorflow"))
    if importlib.util.find_spec(module)]


def stored_line(ppm):
    """The FID of a proton line at *ppm*, as the standard stores it.

    A lower chemical shift is a higher frequency on the absolute scale, and a positive relative
    frequency rotates counter-clockwise (Appendix A).
    """
    t = np.arange(N) * DWELL
    return np.exp(2j * np.pi * (CENTRE_PPM["1H"] - ppm) * F0 * t - t / 0.1)


def batch_storing(stored):
    """A batch of one NIFTI_MRS object whose file holds *stored*, (N,)."""
    # gen_nifti_mrs takes the data as a NIFTI_MRS object indexes it
    nifti = gen_nifti_mrs(reframe(stored).reshape(1, 1, 1, -1), dwelltime=DWELL, spec_freq=F0)
    return NIfTI_MRS_Plus([nifti])


def in_file(batch, tmp_path):
    """What the first subject's saved file holds."""
    path = batch.save_nifti(str(tmp_path))[0]
    return np.asanyarray(nib.load(path).dataobj)


# ── frame ─────────────────────────────────────────────────────────────────────

class TestFrame:

    def test_tensor_is_what_the_file_stores(self, tmp_path):
        stored = stored_line(2.01)
        batch = batch_storing(stored)
        np.testing.assert_allclose(batch.numpy()[0].ravel(), stored)
        np.testing.assert_allclose(in_file(batch, tmp_path), batch.numpy()[0])

    def test_tensor_conjugates_what_an_object_indexes(self, nifti_mrs_plus):
        np.testing.assert_array_equal(nifti_mrs_plus.numpy()[0],
                                      np.conj(nifti_mrs_plus.nifti_list[0][:]))

    def test_set_data_reaches_the_file(self, tmp_path):
        batch = batch_storing(stored_line(2.01))
        new = stored_line(3.03).reshape(1, 1, 1, 1, -1)
        batch.set_data(new)
        np.testing.assert_allclose(in_file(batch, tmp_path).ravel(), new.ravel())

    def test_resized_data_reaches_the_file(self, tmp_path):
        batch = batch_storing(stored_line(2.01))
        new = stored_line(3.03)[:N // 2].reshape(1, 1, 1, 1, -1)
        batch.set_data(new)
        np.testing.assert_allclose(in_file(batch, tmp_path).ravel(), new.ravel())

    def test_values_assigned_to_a_tensor_batch_are_in_its_frame(self, dummy_nifti_list):
        batch = NIfTI_MRS_Plus(dummy_nifti_list, backend=Backend.NUMPY)
        values = _rng.standard_normal(10) + 1j * _rng.standard_normal(10)
        batch.numpy()
        batch[:, :, :, :, 5:15] = np.broadcast_to(values[:, None, None], (5, 1, 1, 1, 10, 8, 16))
        np.testing.assert_allclose(batch.numpy()[2, 0, 0, 0, 5:15, 3, 7], values)
        reread = NIfTI_MRS_Plus(batch.nifti_list).numpy()
        np.testing.assert_allclose(reread[2, 0, 0, 0, 5:15, 3, 7], values)

    def test_values_assigned_to_a_list_batch_are_in_its_frame(self, dummy_nifti_list):
        batch = NIfTI_MRS_Plus(dummy_nifti_list, backend=Backend.NIFTI_LIST)
        values = _rng.standard_normal(10) + 1j * _rng.standard_normal(10)
        batch[:, :, :, 5:15] = values[:, None, None]       # indexes each object, no batch axis
        np.testing.assert_allclose(batch.numpy()[2, 0, 0, 0, 5:15, 3, 7], values)

    def test_hdf5_round_trips_and_marks_its_frame(self, nifti_mrs_plus, tmp_path):
        h5py = pytest.importorskip("h5py")
        path = tmp_path / "batch.h5"
        nifti_mrs_plus.save_hdf5(str(path))
        with h5py.File(path, "r") as f:
            assert f.attrs["frame"] == "nifti-mrs"
            np.testing.assert_array_equal(f["data"][:], nifti_mrs_plus.numpy())
        np.testing.assert_allclose(NIfTI_MRS_Plus.load_hdf5(str(path)).numpy(),
                                   nifti_mrs_plus.numpy())

    def test_hdf5_from_before_the_frame_loads_the_same_data(self, nifti_mrs_plus, tmp_path):
        """Files written before 0.3.0 hold the data as a NIFTI_MRS object indexes it."""
        h5py = pytest.importorskip("h5py")
        path = tmp_path / "old.h5"
        nifti_mrs_plus.save_hdf5(str(path))
        with h5py.File(path, "r+") as f:
            del f.attrs["frame"]
            f["data"][...] = np.conj(f["data"][:])
        np.testing.assert_allclose(NIfTI_MRS_Plus.load_hdf5(str(path)).numpy(),
                                   nifti_mrs_plus.numpy())


# ── transform ─────────────────────────────────────────────────────────────────

class TestTransform:

    @pytest.mark.parametrize("ppm", [1.3, 2.01, 3.03, 4.65, 7.9])
    def test_line_lands_at_its_chemical_shift(self, ppm):
        batch = batch_storing(stored_line(ppm))
        spectrum = to_spectrum(batch.numpy(), axis=4)[0].ravel()
        axis = ppm_axis(N, batch.dwelltime, batch.spectrometer_frequency[0], batch.nucleus[0])
        assert abs(axis[np.argmax(np.abs(spectrum))] - ppm) <= 1 / (N * DWELL * F0)
        assert spectrum[np.argmax(np.abs(spectrum))].real > 0      # in absorption

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_is_the_standards_transform(self, dummy_nifti_list, backend):
        batch = NIfTI_MRS_Plus(dummy_nifti_list)
        expected = np.fft.fftshift(np.fft.fft(batch.numpy(), axis=4), axes=4)
        spectrum = to_spectrum(batch.get_data(backend, dtype="complex128"), axis=4)
        np.testing.assert_allclose(to_numpy(spectrum), expected, rtol=1e-4, atol=1e-3)

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_round_trip(self, dummy_nifti_list, backend):
        fid = NIfTI_MRS_Plus(dummy_nifti_list).get_data(backend, dtype="complex128")
        back = to_fid(to_spectrum(fid, axis=4), axis=4)
        np.testing.assert_allclose(to_numpy(back), to_numpy(fid), rtol=1e-4, atol=1e-4)

    def test_last_axis_by_default(self):
        x = _rng.standard_normal((3, N)) + 1j * _rng.standard_normal((3, N))
        np.testing.assert_allclose(to_spectrum(x), np.fft.fftshift(np.fft.fft(x), axes=-1))


# ── axes ──────────────────────────────────────────────────────────────────────

class TestAxes:

    def test_hz_ascends_on_the_transforms_grid(self):
        hz = hz_axis(N, DWELL)
        assert np.all(np.diff(hz) > 0)
        np.testing.assert_allclose(hz, np.fft.fftshift(np.fft.fftfreq(N, DWELL)))

    def test_ppm_descends_from_the_centre(self):
        ppm = ppm_axis(N, DWELL, F0)
        assert np.all(np.diff(ppm) < 0)
        assert ppm[N // 2] == CENTRE_PPM["1H"]

    def test_centre_follows_the_nucleus_or_the_header(self):
        assert ppm_axis(N, DWELL, F0, nucleus="31P")[N // 2] == 0.0
        assert ppm_axis(N, DWELL, F0, centre=4.7)[N // 2] == 4.7
