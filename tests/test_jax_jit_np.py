import unittest

import jax
import jax.numpy as jnp
import numpy as np

from dgppo.utils.utils import jax_jit_np


class JitNumpyTest(unittest.TestCase):
    def test_static_position(self):
        def repeat(x, count):
            return jnp.repeat(x, count)

        run = jax_jit_np(repeat, static_argnums=(1,))
        result = run(jnp.array([1, 2]), 2)
        self.assertIsInstance(result, np.ndarray)
        np.testing.assert_array_equal(result, [1, 1, 2, 2])

    def test_static_name(self):
        def select(x, *, reverse):
            return x[::-1] if reverse else x

        run = jax_jit_np(select, static_argnames=("reverse",))
        np.testing.assert_array_equal(run(jnp.arange(3), reverse=True), [2, 1, 0])

    def test_explicit_device(self):
        run = jax_jit_np(lambda x: x + 1, device=jax.devices("cpu")[0])
        np.testing.assert_array_equal(run(jnp.arange(2)), [1, 2])
