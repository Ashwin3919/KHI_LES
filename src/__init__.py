"""CompressibleFVD_LesKHI — 2D compressible Euler / LES KHI solver package."""

import jax

# Enable 64-bit floats globally so numerics match the original numpy behaviour.
# Must be set before any jax.numpy operations are executed.
jax.config.update("jax_enable_x64", True)
