# FAQ

## My local sampler is not accepting

This usually means you are setting the step size of the local sampler to be too big.
Try reducing the step size in your local sampler.

Alternatively, this could also mean your sampler is proposing in a region where the target log-PDF is ill-defined (i.e. NaN either in `logpdf` or its derivative if you are using a gradient-based local sampler).
It is worth making sure your `logpdf` is well-defined across the entire region you are sampling.

## My local sampler only accepts with a very small step size, which makes my chains very correlated

This usually indicates that some of your parameters are much better measured than others.
Since taking a small step in those directions will already change your `logpdf` value by a lot, the exploration power of the local sampler in other parameters is limited by those which are well measured.
The local samplers can scale their steps separately for each parameter: set the scales by hand, or let the bundles adapt them during training.
If you know the scale of each parameter ahead of time, reparameterizing them to maintain roughly equal scale across parameters also helps.

## The normalizing flow's training loss is exploding or not decreasing

This usually means your learning rate used for training the normalizing flow is too large.
Try reducing the learning rate by a factor of ten.

Another reason for a flat loss is that your local sampler is not accepting at all, so the flow is trained on samples that barely move away from the initial positions of the chains.

## The sampler seems stuck before it starts sampling

JAX compiles the sampling steps the first time they run, so the sampler is not stuck but compiling.
Depending on how you code up your `logpdf` function, the compilation can take a while.

## The compilation is slow

If you have a `logpdf` with many operations, JAX will take a long time to compile the code.
This is worst when your computational graph uses Python loops that call a function many times.
Replacing those loops with `jax.lax.scan` usually helps; see [low-overhead training loops](https://docs.kidger.site/equinox/tricks/#low-overhead-training-loops).

## I am running out of GPU memory

Shrink how much work runs simultaneously: lower `n_NFproposal_batch_size` first, then set `chain_batch_size`.
See [Reduce GPU Memory Use](how-to/reduce_gpu_memory.md).
