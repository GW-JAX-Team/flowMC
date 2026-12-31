# Reduce GPU Memory Use

If a run fails because the GPU is out of memory, evaluate `logpdf` at fewer points at once.
Two bundle arguments (e.g. of `RQSpline_MALA_Bundle`) control this; see the [Hyperparameter Reference](../notes/hyperparameters.md) for details.

## Where the memory goes

The local steps of a loop run one after another, and each evaluates `logpdf` at one point per chain, so at `n_chains` points at once; MALA and HMC also evaluate its gradient there.
The global steps of a loop evaluate `logpdf` at all `n_global_steps` flow proposals of every chain at once, so at `n_chains * n_global_steps` points, unless `n_NFproposal_batch_size` is smaller than `n_global_steps`.
The global steps therefore usually set the peak, unless the gradient of `logpdf` is much more expensive than `logpdf` itself.

## Lower the NF proposal batch size

`n_NFproposal_batch_size` caps how many proposals per chain the global steps evaluate at once, so they evaluate at most `n_chains * n_NFproposal_batch_size` points.
It only has an effect when it is below `n_global_steps`, and the default `10000` is usually above it, so set it lower.
Try this first if the global steps run out of memory: the local steps stay fully parallel.

## Batch the chains

`chain_batch_size` makes the local and global steps process the chains in sequential sub-batches of that size.
Each local step then evaluates `logpdf` at `chain_batch_size` points at once, and the global steps at `chain_batch_size * min(n_global_steps, n_NFproposal_batch_size)` points.
Use it when the local steps run out of memory, where lowering `n_NFproposal_batch_size` does not help.
Sub-batching only happens when `chain_batch_size` is positive and less than `n_chains`; the default `0` processes all chains in one `vmap`.
In the parallel-tempering bundles, the tempering step ignores `chain_batch_size`: it evaluates `logpdf` for all chains at every temperature at once.
