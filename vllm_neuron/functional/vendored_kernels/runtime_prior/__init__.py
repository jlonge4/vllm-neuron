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
"""

from .segmented_cte_rt import attention_segmented_cte as attention_runtime_prior_cte

__all__ = ["attention_runtime_prior_cte"]
