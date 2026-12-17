# SPDX-License-Identifier: Apache-2.0
"""Runtime-prior chunk attention, vendored from nkilib (nki-library).

Source: nkilib/core/attention/attention_segmented_cte.py and
fused_segmented_attention.py of the nki-library build in the Neuron SDK 2.34
image (segmented_cte_rt.py and fused_segmented_rt.py here). The relative
imports now name nkilib, except the pair's own import of each other.

The kernel attends a prefill chunk over its paged cached prior and, causally,
over itself. The number of prior segments is computed on device from
``prior_tokens`` and held in a register, so the loop runs only over the live
prior blocks and one graph serves any prior up to the block table width.

Entitlement per TP rank and layer (Llama-3.1-8B TP4: 8 q heads, 2 kv heads,
d 128; chunk C, prior P): PE work 4 * 8 * 128 * C * (P + C / 2) FLOP, HBM
traffic 1024 * P + 5120 * C bytes (prior K/V, chunk K/V, Q, output in bf16).
At 128 TF/s and 622 GB/s per rank:

    C     P      GFLOP   PE us   MB     HBM us
    1024  0       2.15     17     5.2     8.4
    1024  1000    6.34     50     6.3    10.1
    1024  4096   19.33    151     9.4    15.2
    1024  9184   40.67    318    14.7    23.5
    4096  0      34.36    268    21.0    33.7
    4096  4096  103.08    805    25.2    40.5
    4096  9184  188.44   1472    30.4    48.8

PE bound at every point; the static prior bucket instead pays the bucket's
PE work (C=1024 at bucket 9216: 40.8 GFLOP, 319 us floor) at every prior.

Changes from nkilib: ``token_rows`` (the paged cache row of each prior token,
from ``paged_token_rows``) lets each 128-row V tile load as one row gather
instead of one DMA per KV block. K keeps the nkilib block path; an indirect
dma_transpose for K simulated correctly but measured slower on device.

Measured on trn2, one LNC2 rank, median of 5, rel err <= 6.4e-3 against fp32
(us; "static" is the masked static kernel, attention_cte, at the bucket):

    C     P      runtime seg 2048  seg 4096  static exact  static 9216
    1024  0           235              -          -           847
    1024  4096        629            594        435           849
    1024  8192       1007            958        754           845
    4096  0           797              -          -          2952
    4096  4096       1980           1895       1633          2951
    4096  8192          -           2980       2746          2950

The runtime kernel costs more per prior token than the static kernel, so it
beats a static bucket only well below the bucket's length: against the 9216
bucket the crossover is near P = 6000 at C = 1024 and P = 8000 at C = 4096.
``prefill_runtime_prior_max`` keeps static buckets for priors above it.
Limits: priors must be whole KV blocks, and stale cache values in the last,
partly live segment must be finite (they are masked, and 0 * inf is NaN), as
for the nkilib segmented kernel.
"""

from .segmented_cte_rt import attention_segmented_cte as attention_runtime_prior_cte

__all__ = ["attention_runtime_prior_cte"]
