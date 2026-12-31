# Tutorials

Complete worked examples, from simplest to most involved.
If you are new to flowMC, start with the first one.

- **[Step-by-Step Example](dualmoon)** — A complete run on a five-dimensional distribution with several modes: defining the target, sampling with `RQSpline_MALA_Bundle`, and checking the result with the training loss, acceptance rates, and $\hat{R}$.
- **[Parallel Tempering](parallel_tempering)** — How MALA chains get stuck in separate modes, and how to add parallel tempering by hand or with `RQSpline_MALA_PT_Bundle`.
- **[Custom Sampling Strategy](custom_strategy)** — Building your own strategy: an optimization phase before sampling, for chains that start far from the target.
