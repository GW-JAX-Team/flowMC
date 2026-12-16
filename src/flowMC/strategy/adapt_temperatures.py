import logging

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, Key

from flowMC.resource.base import Resource
from flowMC.resource.buffers import Buffer
from flowMC.strategy.base import Strategy
from flowMC.utils.logging import enable_verbose_logging

logger = logging.getLogger(__name__)


class AdaptTemperatures(Strategy):
    """Adapt a parallel-tempering temperature ladder toward equal swap acceptance.

    Reads the swap acceptance flags that ``ParallelTempering`` stored in its last call
    and moves the intermediate temperatures. The first and last temperatures stay fixed.
    """

    temperature_buffer_name: str
    swap_acceptance_buffer_name: str
    adaptation_rate: float
    adaptation_lag: int
    _call_count: int

    def __init__(
        self,
        temperature_buffer_name: str,
        swap_acceptance_buffer_name: str,
        adaptation_rate: float = 2.0,
        adaptation_lag: int = 10,
        verbose: bool = False,
    ) -> None:
        r"""Initialize the temperature adaptation strategy.

        The rate of the $n$-th adaptation, counting from $n = 0$, is
        $r \cdot \ell / (n + \ell)$ with $r$ = ``adaptation_rate`` and
        $\ell$ = ``adaptation_lag``.

        Args:
            temperature_buffer_name: Resource key for the temperature buffer.
            swap_acceptance_buffer_name: Resource key for the swap acceptance buffer.
            adaptation_rate: Rate of the first adaptation: the change in the log of
                each temperature gap per unit of swap acceptance. Defaults to 2.0.
            adaptation_lag: Number of adaptations after which the rate has halved.
                Defaults to 10.
            verbose: Enable debug logging. Defaults to False.

        Raises:
            ValueError: If adaptation_rate is not finite and positive, or
                adaptation_lag is not a positive integer.
        """
        if not 0 < adaptation_rate < float("inf"):
            raise ValueError(
                f"adaptation_rate ({adaptation_rate}) must be finite and positive."
            )
        if not isinstance(adaptation_lag, int) or adaptation_lag < 1:
            raise ValueError(
                f"adaptation_lag ({adaptation_lag}) must be a positive integer."
            )
        self.temperature_buffer_name = temperature_buffer_name
        self.swap_acceptance_buffer_name = swap_acceptance_buffer_name
        self.adaptation_rate = adaptation_rate
        self.adaptation_lag = adaptation_lag
        self._call_count = 0
        if verbose:
            enable_verbose_logging(logger)

    def __call__(
        self,
        rng_key: Key[Array, ""],
        resources: dict[str, Resource],
        initial_position: Float[Array, "n_chains n_dim"],
        data: dict,
    ) -> tuple[
        Key[Array, ""],
        dict[str, Resource],
        Float[Array, "n_chains n_dim"],
    ]:
        """Update the temperature buffer using the latest swap acceptance flags.

        Args:
            rng_key: JAX PRNG key.
            resources: Dictionary containing the temperature and swap acceptance buffers.
            initial_position: Current positions of the cold chains.
            data: Additional data (unused).

        Returns:
            Tuple of (rng_key, resources, initial_position).
        """
        temperatures = resources[self.temperature_buffer_name]
        assert isinstance(temperatures, Buffer)
        swap_acceptance = resources[self.swap_acceptance_buffer_name]
        assert isinstance(swap_acceptance, Buffer)

        new_temperatures = eqx.filter_jit(self._adapt_temperature)(
            temperatures.data, swap_acceptance.data, jnp.asarray(self._call_count)
        )
        temperatures.update_buffer(new_temperatures, 0)
        self._call_count += 1
        logger.debug("Adapted temperature ladder: %s", new_temperatures)

        return rng_key, resources, initial_position

    def _adapt_temperature(
        self,
        temperatures: Float[Array, " n_temps"],
        swap_acceptance: Float[Array, "n_chains n_exchanges"],
        n_adaptations: Int[Array, ""],
    ) -> Float[Array, " n_temps"]:
        """Move temperatures toward equal neighbouring swap acceptance with fixed endpoints.

        Args:
            temperatures: Current temperatures.
            swap_acceptance: Swap acceptance flags for each chain and adjacent pair.
            n_adaptations: Number of earlier adaptations.

        Returns:
            Updated temperatures.
        """
        acceptance_rate = jnp.mean(swap_acceptance, axis=0)
        rate = (
            self.adaptation_rate
            * self.adaptation_lag
            / (n_adaptations + self.adaptation_lag)
        )
        log_scale = rate * acceptance_rate
        gaps = jnp.diff(temperatures) * jnp.exp(log_scale - jnp.max(log_scale))
        total = jnp.sum(gaps)
        safe_total = jnp.where(total > 0, total, 1.0)
        interior = (
            temperatures[0]
            + (temperatures[-1] - temperatures[0]) * (jnp.cumsum(gaps)[:-1] / safe_total)
        )
        new_temperatures = temperatures.at[1:-1].set(
            jnp.minimum(interior, temperatures[-1])
        )
        return jnp.where(total > 0, new_temperatures, temperatures)
