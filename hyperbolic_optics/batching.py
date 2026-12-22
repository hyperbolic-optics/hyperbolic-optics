"""Memory-bounded first derivatives for independent wavelength sweeps."""

from operator import index

import jax
import jax.numpy as jnp


def mean_value_and_grad(spectrum, parameters, wavelengths, *, chunk_size):
    """Return mean spectral objective and its gradient with respect to parameters.

    spectrum(parameters, wavelengths) must return one real scalar per
    wavelength, independent of the other wavelengths in the batch. Parameters
    may be a pytree of floating-point arrays. Close over spectrum and the
    positive integer chunk_size when using jax.jit. The last block repeats
    the last wavelength for padding and excludes duplicates from the mean.

    Reverse-mode differentiation happens inside each block. Only running
    sums of the value and parameter derivatives persist across blocks.
    This routine targets first derivatives, not a full spectrum or Jacobian.
    """
    size = index(chunk_size)
    w = jnp.asarray(wavelengths)
    if size < 1 or w.ndim != 1 or not w.size:
        raise ValueError("Use a positive chunk size and nonempty wavelength vector")
    size = min(size, w.size)
    pad = (-w.size) % size
    blocks = jnp.pad(w, (0, pad), mode="edge").reshape(-1, size)
    valid = (jnp.arange(w.size + pad) < w.size).reshape(-1, size)

    def objective(params, block, mask):
        values = jnp.asarray(spectrum(params, block))
        if values.shape != block.shape or not jnp.issubdtype(values.dtype, jnp.floating):
            raise ValueError("Expected one real floating-point value per wavelength")
        return jnp.where(mask, values, 0).sum()

    evaluate = jax.value_and_grad(objective)

    def accumulate(total, inputs):
        increment = evaluate(parameters, *inputs)
        return jax.tree.map(jnp.add, total, increment), None

    shapes = jax.eval_shape(evaluate, parameters, blocks[0], valid[0])
    initial = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shapes)
    total, _ = jax.lax.scan(accumulate, initial, (blocks, valid))
    return jax.tree.map(lambda x: x / w.size, total)
