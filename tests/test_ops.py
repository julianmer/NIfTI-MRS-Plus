####################################################################################################
#                                          test_ops.py                                             #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-06-27                                                                              #
#                                                                                                  #
# Purpose: Tests for the nifti_mrs_plus.ops module — fft/ifft/fftshift, to_numpy, and              #
#          match_backend, covering all available array backends.                                   #
#                                                                                                  #
####################################################################################################

import pytest
import numpy as np

from nifti_mrs_plus.ops import (fft, ifft, fftshift, ifftshift, to_numpy, match_backend, clip,
                                 take_along)


N = 128
_rng = np.random.default_rng(42)
X_NP = _rng.random(N).astype(np.float32) + 1j * _rng.random(N).astype(np.float32)


# ── NumPy ─────────────────────────────────────────────────────────────────────

class TestBackendsNumpy:

    def test_fft_roundtrip(self):
        out = ifft(fft(X_NP))
        np.testing.assert_allclose(np.real(out), np.real(X_NP), atol=1e-5)

    def test_fftshift_roundtrip(self):
        np.testing.assert_allclose(ifftshift(fftshift(X_NP)), X_NP, atol=1e-7)

    def test_fft_shape(self):
        assert fft(X_NP).shape == X_NP.shape

    def test_to_numpy_passthrough(self):
        out = to_numpy(X_NP)
        assert isinstance(out, np.ndarray)
        np.testing.assert_array_equal(out, X_NP)

    def test_match_backend_numpy(self):
        ref = np.zeros(4, dtype=np.float32)
        param = np.array([1.0, 2.0, 3.0, 4.0])
        out = match_backend(param, ref)
        assert isinstance(out, np.ndarray)


# ── PyTorch ───────────────────────────────────────────────────────────────────

class TestBackendsTorch:

    def setup_method(self):
        self.torch = pytest.importorskip("torch")

    def _x(self):
        return self.torch.from_numpy(X_NP.copy())

    def test_fft_roundtrip(self):
        x = self._x()
        out = ifft(fft(x))
        np.testing.assert_allclose(to_numpy(out).real, X_NP.real, atol=1e-5)

    def test_fftshift_roundtrip(self):
        x = self._x()
        np.testing.assert_allclose(to_numpy(ifftshift(fftshift(x))), X_NP, atol=1e-6)

    def test_to_numpy(self):
        x = self._x()
        out = to_numpy(x)
        assert isinstance(out, np.ndarray)
        np.testing.assert_array_almost_equal(out, X_NP)

    def test_match_backend(self):
        ref = self.torch.zeros(4)
        param = np.array([1.0, 2.0, 3.0, 4.0])
        out = match_backend(param, ref)
        assert isinstance(out, self.torch.Tensor)


# ── JAX ───────────────────────────────────────────────────────────────────────

class TestBackendsJax:

    def setup_method(self):
        self.jnp = pytest.importorskip("jax.numpy")

    def _x(self):
        return self.jnp.array(X_NP)

    def test_fft_roundtrip(self):
        x = self._x()
        out = ifft(fft(x))
        np.testing.assert_allclose(np.asarray(out).real, X_NP.real, atol=1e-5)

    def test_fftshift_roundtrip(self):
        x = self._x()
        np.testing.assert_allclose(np.asarray(ifftshift(fftshift(x))), X_NP, atol=1e-6)

    def test_to_numpy(self):
        x = self._x()
        out = to_numpy(x)
        assert isinstance(out, np.ndarray)

    def test_match_backend(self):
        ref = self.jnp.zeros(4)
        param = np.array([1.0, 2.0, 3.0, 4.0])
        out = match_backend(param, ref)
        assert hasattr(out, 'device')   # jax array


# ── TensorFlow ────────────────────────────────────────────────────────────────

class TestBackendsTensorflow:

    def setup_method(self):
        self.tf = pytest.importorskip("tensorflow")

    def _x(self):
        return self.tf.constant(X_NP)

    def test_fft_roundtrip(self):
        x = self._x()
        out = ifft(fft(x))
        np.testing.assert_allclose(to_numpy(out).real, X_NP.real, atol=1e-5)

    def test_fftshift_roundtrip(self):
        x = self._x()
        np.testing.assert_allclose(to_numpy(ifftshift(fftshift(x))), X_NP, atol=1e-6)

    def test_to_numpy(self):
        x = self._x()
        out = to_numpy(x)
        assert isinstance(out, np.ndarray)

    def test_match_backend(self):
        ref = self.tf.zeros(4)
        param = np.array([1.0, 2.0, 3.0, 4.0])
        out = match_backend(param, ref)
        assert isinstance(out, self.tf.Tensor)

    @pytest.mark.parametrize("fn", [fft, ifft, fftshift, ifftshift])
    def test_stays_a_tf_tensor(self, fn):
        """TF input must not silently fall through to the numpy branch.

        Before ops.py grew TensorFlow branches, every one of these dropped a TF
        tensor into "np.fft.*", which coerces via "__array__" and discards
        the graph. The roundtrip tests could not see it because they compare
        through "to_numpy".
        """
        assert isinstance(fn(self._x()), self.tf.Tensor)

    @pytest.mark.parametrize("n", [8, 9])
    def test_shift_matches_numpy_for_odd_and_even(self, n):
        """fftshift and ifftshift differ only for odd n -- pin both."""
        x = _rng.random(n) + 1j * _rng.random(n)
        xt = self.tf.constant(x.astype(np.complex64))
        np.testing.assert_array_equal(to_numpy(fftshift(xt)), np.fft.fftshift(x).astype(np.complex64))
        np.testing.assert_array_equal(to_numpy(ifftshift(xt)), np.fft.ifftshift(x).astype(np.complex64))

    @pytest.mark.parametrize("lo, hi", [(0.2, None), (None, 0.7), (0.2, 0.7)])
    def test_clip_with_an_open_bound(self, lo, hi):
        """None leaves that side open, as numpy.clip and torch.clamp do."""
        x = _rng.random(N)
        np.testing.assert_allclose(to_numpy(clip(self.tf.constant(x), lo, hi)), np.clip(x, lo, hi))

    @pytest.mark.parametrize("axis", [0, 1, 2, -1])
    def test_take_along_matches_numpy(self, axis):
        """Per-element indices along any axis, with the shape numpy.take_along_axis gives."""
        x = _rng.random((2, 3, 5))
        indices = np.argsort(x, axis=axis)[(slice(None),) * (axis % 3) + (slice(0, 1),)]
        out = to_numpy(take_along(self.tf.constant(x), indices, axis))
        np.testing.assert_array_equal(out, np.take_along_axis(x, indices, axis=axis))


# ── precision ─────────────────────────────────────────────────────────────────

class TestPrecision:
    """The ops keep the precision they are given, on NumPy as on every other backend."""

    @pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
    @pytest.mark.parametrize("fn", [fft, ifft])
    def test_numpy_transforms_keep_the_precision(self, fn, dtype):
        """NumPy's own FFT returns complex128 for complex64 input; these must not."""
        assert fn(X_NP.astype(dtype)).dtype == dtype

    @pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
    def test_numpy_nd_transforms_keep_the_precision(self, dtype):
        from nifti_mrs_plus.ops import fftn, ifftn
        x = np.ones((4, 4), dtype)
        assert fftn(x, axes=(0, 1)).dtype == dtype and ifftn(x, axes=(0, 1)).dtype == dtype

    def test_single_precision_transform_matches_double(self):
        np.testing.assert_allclose(fft(X_NP), np.fft.fft(X_NP.astype(np.complex128)), rtol=1e-5)

    @pytest.mark.parametrize("ref, expected", [
        (np.ones(2, np.complex128), np.float64), (np.ones(2, np.float64), np.float64),
        (np.ones(2, np.complex64), np.float32), (np.arange(2), np.float32), (None, np.float32)])
    def test_array_helpers_follow_the_reference_precision(self, ref, expected):
        from nifti_mrs_plus.ops import arange_like, asarray_like, full_like_shape, linspace_like
        for out in (arange_like(ref, 3), linspace_like(ref, 0.0, 1.0, 3),
                    full_like_shape(ref, (2,), 0.5), asarray_like(ref, [1.0, 2.0])):
            assert out.dtype == expected

    def test_an_explicit_dtype_still_wins(self):
        from nifti_mrs_plus.ops import arange_like
        assert arange_like(np.ones(2, np.complex128), 3, dtype="float32").dtype == np.float32


class TestRandomPrecision:
    """Random draws come in the precision of the data they are drawn for."""

    @pytest.mark.parametrize("like, expected", [(np.ones(2, np.complex128), np.float64),
                                                (np.ones(2, np.complex64), np.float32),
                                                (None, np.float32)])
    def test_draws_follow_like(self, like, expected):
        from nifti_mrs_plus.random import SeedGenerator
        rng = SeedGenerator(0)
        assert rng.normal((3,), like=like).dtype == expected
        assert rng.uniform((3,), like=like).dtype == expected
