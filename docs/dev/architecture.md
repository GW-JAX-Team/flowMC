# Architecture

flowMC builds a sampler from two kinds of objects: **resources**, which hold the state of the run, and **strategies**, which act on them one after another.
You change the algorithm by changing the resources, the strategies or their order; `Sampler` itself stays the same.

## Resources

A resource is anything that strategies read or update:

| Resource | Holds |
| --- | --- |
| `LogPDF`, `TemperedPDF` | The target: a JAX function `f(x, data)` that returns the log density at a single point `x` |
| `GaussianRandomWalk`, `MALA`, `HMC`, `NFProposal` | A proposal kernel and its settings, such as the step size |
| `RealNVP`, `MaskedCouplingRQSpline`, `FlowMatchingModel` | A flow model |
| `Optimizer` | The optimizer of a flow model and its state |
| `Buffer` | An array filled during the run, such as the chain positions |
| `State` | Flags and names that change during the run, such as whether the sampler is in the training phase |

## Strategies

A strategy performs one step of the algorithm, such as moving the chains or training the flow.
`Sampler` calls it as an ordinary Python function, outside `jax.jit`, so it can use Python loops, logging and `if` statements.
Expensive numerical work inside a strategy should be compiled with JAX, as the built-in strategies do.

Strategies refer to resources by name.
For example, `TrainModel("model", "positions_training", "optimizer")` trains the resource `"model"` on the samples in `"positions_training"`, using `"optimizer"`.

The stepping strategies `TakeSerialSteps` and `TakeGroupSteps` find their buffers through a `State`, which maps a key such as `"target_positions"` to the name of a buffer.
The bundles switch from the training buffers to the production buffers by changing the buffer names in the `State`.

## The sampling loop

`strategy_order` lists the names of the strategies to run; a name that appears several times runs several times.
Without early stopping and checkpoints, `Sampler.sample` is this loop:

```python
for name in strategy_order:
    rng_key, resources, positions = strategies[name](
        rng_key, resources, positions, data
    )
```

A `ResourceStrategyBundle` provides the `resources`, `strategies` and `strategy_order` of a complete algorithm.
The steps that the built-in bundles run are listed in [Bundles](../notes/bundles.md#sampling-loop-structure).

### Early stopping and checkpoints

Both depend on a strategy named `"reset_steppers"`, which marks the end of the training phase:

- **Early stopping:** once a strategy sets `"early_stopped"` to `True` in a `State`, the remaining strategies before `"reset_steppers"` are skipped.
  If there is no `"reset_steppers"`, the run ends there.
- **Checkpoints:** the sampler writes one at the end of a training loop, if at least `checkpoint_interval` seconds have passed since the last one.
  It finds the loops from the names that repeat before `"reset_steppers"`, so a name may appear only once per loop.
  If there is no `"reset_steppers"`, no checkpoint is written.

A checkpoint does not store the attributes you add to your own strategy, so keep anything that must survive a restart in a resource.

## Adding a strategy

Subclass `Strategy`, and return the random key, the resources and the chain positions from `__call__`, whether or not you changed them:

```python
from flowMC.strategy.base import Strategy


class PrintLogProb(Strategy):
    def __init__(self, buffer_name):
        self.buffer_name = buffer_name

    def __call__(self, rng_key, resources, initial_position, data):
        log_prob = resources[self.buffer_name].data
        print(f"Mean log density: {log_prob.mean():.2f}")
        return rng_key, resources, initial_position
```

`__init__` is required even if it does nothing.

To use the strategy with a bundle, add it to `bundle.strategies` and put its name in `bundle.strategy_order`.
Here it runs once, at the end:

```python
bundle.strategies["print_log_prob"] = PrintLogProb("log_prob_production")
bundle.strategy_order.append("print_log_prob")
```

The [Custom Sampling Strategy](../tutorials/custom_strategy.md) tutorial builds a sampler from its own resources and strategies, without a bundle.
