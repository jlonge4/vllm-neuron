# SPDX-License-Identifier: Apache-2.0
"""
Bucket generation and validation utilities for Neuron.

This module provides utilities for managing buckets used in Neuron's
compiled model execution :
- num_batched_tokens_buckets: Prefill segment sizes (token counts)
- num_seqs_buckets: Decode batch sizes (request counts)
"""

import logging
import math
from typing import Any

logger = logging.getLogger(__name__)


# =============================================================================
# Supported bucket sizes
# =============================================================================

# KV segment sizes supported by the segmented attention NKI kernel. Capped at
# 8192 by kernel SBUF capacity: a segment's KV tile has to be resident, so the
# ceiling is a hardware limit, not a tuning choice.
SUPPORTED_KV_SEGMENT_SIZES = {512, 1024, 2048, 4096, 8192}
# Note: max_num_batched_tokens (the chunked-prefill Q chunk size) is a
# *separate* axis with no equivalent ceiling. The segment size bounds the KV
# tile the kernel iterates over; max_num_batched_tokens bounds how many query
# tokens one scheduler step submits, and is not SBUF-limited.


# =============================================================================
# Default Bucket Generation
# =============================================================================


def get_default_num_batched_tokens_buckets(max_num_batched_tokens: int) -> list[int]:
    """Generate default prefill token buckets (powers of 2 starting from 128).

    Args:
        max_num_batched_tokens: Maximum number of batched tokens (must be last bucket).

    Returns:
        List of power-of-2 bucket sizes ending with max_num_batched_tokens.
        e.g., [128, 256, 512, 1024, 2048] for max_num_batched_tokens=2048
    """
    buckets = []
    bucket = 128
    while bucket < max_num_batched_tokens:
        buckets.append(bucket)
        bucket *= 2

    # Always add max_num_batched_tokens as the last bucket
    buckets.append(max_num_batched_tokens)
    return buckets


def get_default_kv_segment_size_buckets(
    max_num_batched_tokens: int,
    max_model_len: int,
) -> list[int] | None:
    """Pick the default kv_segment_size_buckets when the user didn't set them.

    The default mirrors the Q axis: one segment size equal to
    ``max_num_batched_tokens``, intersected with
    ``SUPPORTED_KV_SEGMENT_SIZES``. ``max_num_batched_tokens`` is always the
    largest ``num_batched_tokens`` bucket, and the caller collapses the Q
    buckets onto this same value when it too is defaulted, so every defaulted
    compile target lands on the diagonal ``q_active == kv_segment_size``.

    Decoupling the two axes is deliberately opt-in: set
    ``kv_segment_size_buckets`` explicitly to compile off-diagonal pairs.
    Defaulting to the whole supported set instead multiplies the prefill
    compile matrix by ``len(SUPPORTED_KV_SEGMENT_SIZES)`` for every existing
    caller, because ``_prefill_compile_targets`` takes the cartesian product of
    the two lists. Warmup then traces all of those graphs in one parallel pass
    and dies on the shared-compile lock ("Shared compilation timeout after
    600s") before a single request is served.

    Args:
        max_num_batched_tokens: Q chunk size, i.e. the largest prefill bucket.
        max_model_len: Maximum sequence length the model accepts.

    Returns:
        ``[max_num_batched_tokens]``, or None to leave segmented prefill off
        when there is no diagonal target to compile:

        - ``max_num_batched_tokens >= max_model_len``: prefill is single-shot,
          so there is never prior KV to segment over.
        - ``max_num_batched_tokens`` is not a supported segment size: the only
          available segment sizes would all be off-diagonal, and that is the
          caller's choice to make explicitly rather than ours to infer.

    Example:
        >>> get_default_kv_segment_size_buckets(1024, 16384)
        [1024]
        >>> get_default_kv_segment_size_buckets(10240, 10240) is None
        True
        >>> get_default_kv_segment_size_buckets(3000, 16384) is None
        True
    """
    if max_num_batched_tokens >= max_model_len:
        return None
    if max_num_batched_tokens not in SUPPORTED_KV_SEGMENT_SIZES:
        return None
    return [max_num_batched_tokens]


def segmented_prefill_enabled(
    neuron_config_dict: dict,
    max_num_batched_tokens: int,
    max_model_len: int,
    cache_dtype: str | None,
) -> bool:
    """Return True if the model runner uses segmented prefill for this config.

    This is the decision of ``NeuronModelRunner`` for
    ``kv_segment_size_buckets``: explicit buckets turn segmented prefill on,
    an FP8 KV cache without the packed layout keeps it off, and otherwise the
    default from :func:`get_default_kv_segment_size_buckets` applies. Keep the
    two in step. Request validation uses this function, because it runs in the
    frontend process, before a model runner exists.

    Without segmented prefill, a prefill step attends only to its own tokens.
    So the prompt must prefill in one step.

    Args:
        neuron_config_dict: The ``neuron_config`` dict of ``additional_config``.
        max_num_batched_tokens: The scheduler token budget of one step.
        max_model_len: The maximum model length.
        cache_dtype: ``cache_config.cache_dtype``.

    Returns:
        True when the model runner uses segmented prefill.

    Example:
        >>> segmented_prefill_enabled({}, 8192, 49152, "auto")
        True
        >>> segmented_prefill_enabled({}, 8192, 8192, "auto")
        False
        >>> segmented_prefill_enabled({}, 8192, 49152, "fp8_e4m3")
        False
    """
    if "kv_segment_size_buckets" in neuron_config_dict:
        return True
    kv_is_fp8 = isinstance(cache_dtype, str) and cache_dtype.startswith("fp8")
    if kv_is_fp8 and not neuron_config_dict.get("fp8_packed_kv", False):
        return False
    return (
        get_default_kv_segment_size_buckets(max_num_batched_tokens, max_model_len)
        is not None
    )


def get_default_num_seqs_buckets(max_num_seqs: int) -> list[int]:
    """Generate default decode batch size buckets (powers of 2 starting from 1).

    Args:
        max_num_seqs: Maximum number of sequences (must be last bucket).

    Returns:
        List of power-of-2 bucket sizes ending with max_num_seqs.
        e.g., [1, 2, 4, 8] for max_num_seqs=8
    """
    buckets = []
    size = 1
    while size < max_num_seqs:
        buckets.append(size)
        size *= 2

    # Always add max_num_seqs as the last bucket
    buckets.append(max_num_seqs)
    return buckets


def next_power_of_2(n: int) -> int:
    """Return the smallest power of 2 >= n.

    Args:
        n: Input value.

    Returns:
        Smallest power of 2 that is >= n.
        e.g., next_power_of_2(5) = 8, next_power_of_2(8) = 8
    """
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def get_default_num_encoder_input_buckets(
    max_bucket: int, encoder_attention_block_size: int
) -> list[int]:
    """Generate default encoder token buckets (power-of-2 from block_size up to max_bucket).

    Args:
        max_bucket: Maximum bucket size (largest bucket).
        encoder_attention_block_size: Starting bucket size.

    Returns:
        List of power-of-2 bucket sizes ending with max_bucket.
        e.g., [2048, 4096, 8192, 16384, 32768, 65536] for max_bucket=65536
    """
    buckets = []
    bucket = encoder_attention_block_size
    while bucket < max_bucket:
        buckets.append(bucket)
        bucket *= 2
    buckets.append(max_bucket)
    return buckets


# =============================================================================
# DCP Bucket Alignment
# =============================================================================


def align_prefill_buckets_for_dcp(
    buckets: list[int],
    dcp_stride: int,
) -> list[int]:
    """Filter prefill buckets to those divisible by the DCP shard stride.

    DCP prefill reshapes the token dim as ``(S // dcp_stride, dcp, interleave)``
    to select this rank's slice, so ``S % dcp_stride == 0`` is required — a
    violating bucket crashes at warmup/runtime. ``dcp_stride <= 1`` = no-op.

    Args:
        buckets: Resolved prefill bucket list (ascending, non-empty).
        dcp_stride: ``decode_context_parallel_size * block_size``.
            For non-DCP configs pass 1.

    Returns:
        Subset of ``buckets`` where every entry divides evenly by
        ``dcp_stride``, preserving the original order.

    Raises:
        ValueError: If no bucket is divisible by ``dcp_stride`` (config
            incompatible with DCP prefill), or if the last (``max_num_batched_tokens``)
            isn't — dropping it would silently cap prefill. Other misaligned
            buckets are dropped with a warning.
    """
    if dcp_stride <= 1:
        return buckets

    aligned = [b for b in buckets if b % dcp_stride == 0]
    if not aligned:
        raise ValueError(
            f"No prefill buckets are divisible by the DCP shard stride "
            f"(decode_context_parallel_size * block_size = {dcp_stride}). "
            f"Buckets: {buckets}. Either reduce decode_context_parallel_size, "
            f"reduce block_size, or set num_batched_tokens_buckets to values "
            f"that are multiples of {dcp_stride}."
        )

    # The last bucket is max_num_batched_tokens (validate_num_batched_tokens_buckets).
    # Silently dropping it would cap prefill below the scheduler's max; fail loud instead.
    if aligned[-1] != buckets[-1]:
        raise ValueError(
            f"The largest prefill bucket (max_num_batched_tokens = {buckets[-1]}) "
            f"is not divisible by the DCP shard stride "
            f"(decode_context_parallel_size * block_size = {dcp_stride}), so it "
            f"cannot be used with DCP prefill. Set max_num_batched_tokens (or the "
            f"last num_batched_tokens_buckets entry) to a multiple of {dcp_stride}, "
            f"or reduce decode_context_parallel_size / block_size."
        )

    if len(aligned) < len(buckets):
        logger.warning(
            "DCP prefill alignment: dropped %d bucket(s) not divisible by %d. "
            "Remaining: %s (from %s)",
            len(buckets) - len(aligned),
            dcp_stride,
            aligned,
            buckets,
        )

    return aligned


# =============================================================================
# Bucket Validation
# =============================================================================


def validate_num_batched_tokens_buckets(
    buckets: Any,
    max_num_batched_tokens: int,
) -> list[int]:
    """Validate prefill token bucket configuration.

    Validates that:
    1. Bucket list is not empty
    2. All values are positive integers
    3. Values are in strictly ascending order
    4. Last bucket equals max_num_batched_tokens

    Args:
        buckets: List of bucket sizes to validate.
        max_num_batched_tokens: Expected value of the last bucket.

    Returns:
        The validated bucket list.

    Raises:
        ValueError: If validation fails.
    """
    param_name = "num_batched_tokens_buckets"

    if not buckets:
        raise ValueError(f"{param_name} cannot be empty")

    if not isinstance(buckets, list):
        raise ValueError(f"{param_name} must be a list, got {type(buckets).__name__}")

    # Check all values are positive integers
    for i, bucket in enumerate(buckets):
        if not isinstance(bucket, int):
            raise ValueError(f"{param_name}[{i}] must be an integer, got {bucket}")
        if bucket <= 0:
            raise ValueError(f"{param_name}[{i}] must be positive, got {bucket}")

    # Check strictly ascending order
    for i in range(1, len(buckets)):
        if buckets[i] <= buckets[i - 1]:
            raise ValueError(
                f"{param_name} must be in strictly ascending order, got {buckets}"
            )

    # Check last bucket matches max_num_batched_tokens
    if buckets[-1] != max_num_batched_tokens:
        raise ValueError(
            f"Last bucket in {param_name} must equal max_num_batched_tokens "
            f"({max_num_batched_tokens}), got {buckets[-1]}"
        )

    return buckets


def resolve_num_batched_tokens_buckets(
    max_num_batched_tokens: int,
    *,
    configured_buckets: Any = None,
    use_configured_buckets: bool = False,
    auto_buckets: list[int] | None = None,
    dcp_stride: int = 1,
) -> list[int]:
    """Resolve and DCP-align the prefill token buckets in one place.

    Explicit user configuration takes precedence over segmented-prefill
    defaults, which take precedence over the standard power-of-two defaults.
    ``use_configured_buckets`` distinguishes an absent setting from an explicit
    invalid value such as ``None``.

    Args:
        max_num_batched_tokens: Required value of the largest bucket.
        configured_buckets: User-provided bucket list, when configured.
        use_configured_buckets: Whether ``configured_buckets`` was explicitly set.
        auto_buckets: Optional segmented-prefill bucket list.
        dcp_stride: DCP size multiplied by cache block size, or 1 without DCP.

    Returns:
        The selected, validated, and DCP-aligned bucket list.

    Example:
        ``resolve_num_batched_tokens_buckets(2048, dcp_stride=512)`` returns
        ``[512, 1024, 2048]``.
    """
    if use_configured_buckets:
        buckets = validate_num_batched_tokens_buckets(
            configured_buckets, max_num_batched_tokens
        )
    elif auto_buckets is not None:
        buckets = auto_buckets
    else:
        buckets = get_default_num_batched_tokens_buckets(max_num_batched_tokens)

    return align_prefill_buckets_for_dcp(buckets, dcp_stride)


def validate_num_seqs_buckets(
    buckets: Any,
    max_num_seqs: int,
) -> list[int]:
    """Validate decode batch size bucket configuration.

    Validates that:
    1. Bucket list is not empty
    2. All values are positive integers
    3. Values are in strictly ascending order
    4. Last bucket equals max_num_seqs

    Args:
        buckets: List of bucket sizes to validate.
        max_num_seqs: Expected value of the last bucket.

    Returns:
        The validated bucket list.

    Raises:
        ValueError: If validation fails.
    """
    param_name = "num_seqs_buckets"

    if not buckets:
        raise ValueError(f"{param_name} cannot be empty")

    if not isinstance(buckets, list):
        raise ValueError(f"{param_name} must be a list, got {type(buckets).__name__}")

    # Check all values are positive integers
    for i, bucket in enumerate(buckets):
        if not isinstance(bucket, int):
            raise ValueError(f"{param_name}[{i}] must be an integer, got {bucket}")
        if bucket <= 0:
            raise ValueError(f"{param_name}[{i}] must be positive, got {bucket}")

    # Check strictly ascending order
    for i in range(1, len(buckets)):
        if buckets[i] <= buckets[i - 1]:
            raise ValueError(
                f"{param_name} must be in strictly ascending order, got {buckets}"
            )

    # Check last bucket matches max_num_seqs
    if buckets[-1] != max_num_seqs:
        raise ValueError(
            f"Last bucket in {param_name} must equal max_num_seqs "
            f"({max_num_seqs}), got {buckets[-1]}"
        )

    return buckets


def validate_kv_segment_size_buckets(buckets: Any) -> list[int]:
    """Validate kv_segment_size_buckets configuration for segmented prefill.

    Validates:
        1. Bucket list is a non-empty list of integers.
        2. Buckets are in strictly ascending order.
        3. Each value is one of the sizes supported by the segmented attention
           NKI kernel. Currently supported: 512, 1024, 2048, 4096, 8192.

    Args:
        buckets: List of segment size buckets to validate.

    Returns:
        The validated bucket list.

    Raises:
        ValueError: If validation fails.

    Example:
        >>> validate_kv_segment_size_buckets([2048])
        [2048]
        >>> validate_kv_segment_size_buckets([1024, 2048, 4096])
        [1024, 2048, 4096]
    """
    param_name = "kv_segment_size_buckets"

    if not isinstance(buckets, list) or len(buckets) == 0:
        raise ValueError(f"{param_name} must be a non-empty list")

    for i, s in enumerate(buckets):
        if not isinstance(s, int):
            raise ValueError(f"{param_name}[{i}] must be an integer, got {s}")

    for i in range(1, len(buckets)):
        if buckets[i] <= buckets[i - 1]:
            raise ValueError(
                f"{param_name} must be in strictly ascending order, got {buckets}"
            )

    for i, s in enumerate(buckets):
        if s not in SUPPORTED_KV_SEGMENT_SIZES:
            raise ValueError(
                f"{param_name}[{i}] = {s} is not a supported segment size. "
                f"The segmented attention kernel only supports: "
                f"{SUPPORTED_KV_SEGMENT_SIZES}. "
                f"Please use one of these values."
            )

    return buckets


# NKI attention kernel tile constraint: SBUF partition count. The decode
# block-table seq dim must be a multiple of P_MAX // block_size (same constant
# `_compute_swa_num_blocks` rounds to), and the segmented prefill kernel tiles
# Q over the same partition axis, so a Q chunk must be a multiple of it too.
_ATTENTION_KERNEL_PMAX = 128

# Backwards-compatible alias. Kept because the decode-side call sites read as
# "decode context length" and renaming them is churn unrelated to this change.
_DECODE_CONTEXT_LENGTH_PMAX = _ATTENTION_KERNEL_PMAX


def segmented_prefill_supports_q_len(q_len: int) -> bool:
    """Whether a Q chunk of ``q_len`` tokens can use the segmented kernel.

    The segmented attention kernel tiles Q over SBUF partitions, so the query
    sequence length must be a multiple of ``P_MAX = 128``; a shorter chunk
    fails kernel validation with ``[NCC_INKI016] Query seqlen N must be a
    multiple of 128``.

    This only became reachable once the Q axis
    (``num_batched_tokens_buckets``) was decoupled from the KV segment axis
    (``kv_segment_size_buckets``). While the two were one axis, ``q_active``
    *was* ``kv_segment_size``, whose smallest supported value is 512 — so Q
    was a multiple of 128 by construction and the constraint could not be
    violated. Decoupling lets a small explicit Q bucket (e.g. 16) pair with a
    512 segment, which the kernel rejects.

    Default Q buckets start at 128 (``get_default_num_batched_tokens_buckets``)
    and double, so only an explicitly configured sub-128 bucket can fail this.

    Args:
        q_len: Padded number of active query tokens in the step.

    Returns:
        ``True`` if the segmented kernel accepts this Q length.

    Example:
        >>> segmented_prefill_supports_q_len(512)
        True
        >>> segmented_prefill_supports_q_len(16)
        False
    """
    return q_len % _ATTENTION_KERNEL_PMAX == 0


def validate_decode_context_length_buckets(
    buckets: Any,
    max_model_len: int,
) -> list[int]:
    """Validate decode_context_length_buckets configuration.

    Validates that:
        1. Bucket list is a non-empty list of positive ints in strictly
           ascending order.
        2. Every value is strictly less than ``max_model_len``. Equality
           is redundant — the ``max_model_len`` fallback NEFF is always
           compiled separately.
        3. Every value is divisible by ``P_MAX = 128`` (the NKI attention
           kernel tile constraint).

    Args:
        buckets: List of decode context length bucket sizes to validate.
        max_model_len: Model's maximum sequence length.

    Returns:
        The validated bucket list.

    Raises:
        ValueError: If validation fails.

    Example:
        >>> validate_decode_context_length_buckets([2048, 4096], max_model_len=16384)
        [2048, 4096]
    """
    param_name = "decode_context_length_buckets"

    if not isinstance(buckets, list):
        raise ValueError(f"{param_name} must be a list, got {type(buckets).__name__}")
    if len(buckets) == 0:
        raise ValueError(f"{param_name} must be a non-empty list")

    for i, bucket in enumerate(buckets):
        if not isinstance(bucket, int) or isinstance(bucket, bool):
            raise ValueError(f"{param_name}[{i}] must be an integer, got {bucket!r}")
        if bucket <= 0:
            raise ValueError(f"{param_name}[{i}] must be positive, got {bucket}")

    for i in range(1, len(buckets)):
        if buckets[i] <= buckets[i - 1]:
            raise ValueError(
                f"{param_name} must be in strictly ascending order, got {buckets}"
            )

    for i, bucket in enumerate(buckets):
        if bucket >= max_model_len:
            raise ValueError(
                f"{param_name}[{i}]={bucket} must be strictly less than "
                f"max_model_len={max_model_len}; max_model_len is the "
                f"implicit fallback bucket."
            )
        if bucket % _DECODE_CONTEXT_LENGTH_PMAX != 0:
            raise ValueError(
                f"{param_name}[{i}]={bucket} must be divisible by "
                f"{_DECODE_CONTEXT_LENGTH_PMAX} to satisfy the attention "
                f"kernel tile constraint."
            )

    return buckets


# =============================================================================
# Bucket Lookup
# =============================================================================


def get_bucket_for_count(count: int, buckets: list[int]) -> int:
    """Find the smallest bucket that can accommodate the given count.

    Args:
        count: The count to find a bucket for.
        buckets: List of bucket sizes in ascending order.

    Returns:
        The smallest bucket size >= count, or the largest bucket if count
        exceeds all buckets.

    Example:
        >>> get_bucket_for_count(100, [128, 256, 512, 1024])
        128
        >>> get_bucket_for_count(128, [128, 256, 512, 1024])
        128
        >>> get_bucket_for_count(129, [128, 256, 512, 1024])
        256
        >>> get_bucket_for_count(2000, [128, 256, 512, 1024])
        1024
    """
    if not buckets:
        raise ValueError("Bucket list cannot be empty")

    if count <= 0:
        logger.warning("Count is %d, returning smallest bucket", count)
        return buckets[0]

    for bucket in buckets:
        if bucket >= count:
            return bucket

    # Count exceeds all buckets, return largest
    logger.warning(
        "Count %d exceeds all buckets %s, returning largest bucket %d",
        count,
        buckets,
        buckets[-1],
    )
    return buckets[-1]


def pick_kv_segment_size(
    cached_seq_len: int,
    kv_segment_size_buckets: list[int],
) -> int:
    """Pick kv_segment_size for a prefill step.

    Picks the segment size that minimizes kernel launches over the prior
    cache, preferring alignment and fewer kernel iterations.

        - If cached_seq_len == 0, return kv_segment_size_buckets[0]
          (no prior to iterate over, launch overhead dominates).
        - Otherwise, score each candidate by
          (num_segments, tail_waste, -kv_segment_size) and pick the
          lexicographically smallest:
            num_segments = ceil(cached_seq_len / kv_segment_size)
            tail_waste = num_segments * kv_segment_size - cached_seq_len
          This yields fewer launches first, then less wasted-tail FLOPs, then
          larger segment sizes as a final tie-break.

    num_batched_tokens is chosen independently by the scheduler's Q padding
    (get_bucket_for_count on num_batched_tokens_buckets). The two dimensions
    are orthogonal: num_segments, tail_waste, and launch overhead all depend
    only on cached_seq_len and kv_segment_size, not on the active Q size.

    Args:
        cached_seq_len: Number of prior (already-cached) KV tokens.
        kv_segment_size_buckets: Compiled KV segment sizes (ascending).

    Returns:
        The selected kv_segment_size.

    Example:
        >>> pick_kv_segment_size(0, [1024, 2048])
        1024
        >>> pick_kv_segment_size(4096, [1024, 2048])
        2048
        >>> pick_kv_segment_size(1500, [1024, 2048, 4096])
        2048
    """
    if not kv_segment_size_buckets:
        raise ValueError("kv_segment_size_buckets cannot be empty")

    if cached_seq_len <= 0:
        return kv_segment_size_buckets[0]

    def _score(kv_segment_size: int) -> tuple[int, int, int]:
        num_segments = (cached_seq_len + kv_segment_size - 1) // kv_segment_size
        tail_waste = num_segments * kv_segment_size - cached_seq_len
        return num_segments, tail_waste, -kv_segment_size

    return min(kv_segment_size_buckets, key=_score)


def get_decode_padded_batch_size(
    num_reqs: int,
    max_query_len: int,
    num_seqs_buckets: list[int],
    decode_token_threshold: int = 1,
) -> int:
    """Calculate padded batch size for decode phase to match compiled buckets.

    Applies during decode. For non-spec decode, `max_query_len == 1`. For
    spec decode, `max_query_len` can be up to `1 + num_speculative_tokens`;
    pass that value via `decode_token_threshold`. Returns `num_reqs`
    unchanged for prefill (query len exceeds the decode cap) or when no
    buckets are configured.

    Args:
        num_reqs: Actual number of requests in the batch.
        max_query_len: Maximum query length (<=decode_token_threshold
            for decode, >decode_token_threshold for prefill).
        num_seqs_buckets: Compiled decode batch size buckets.
        decode_token_threshold: Largest query length still considered
            decode (1 + num_speculative_tokens when spec decode is on,
            else 1).

    Returns:
        Padded batch size matching the next compiled bucket.

    Example:
        >>> get_decode_padded_batch_size(3, max_query_len=1, num_seqs_buckets=[1, 2, 4, 8])
        4
        >>> get_decode_padded_batch_size(3, max_query_len=256, num_seqs_buckets=[1, 2, 4, 8])
        3
        >>> get_decode_padded_batch_size(1, max_query_len=4, num_seqs_buckets=[2],
        ...     decode_token_threshold=4)
        2
    """
    if (
        max_query_len < 1
        or max_query_len > decode_token_threshold
        or not num_seqs_buckets
    ):
        return num_reqs

    return get_bucket_for_count(num_reqs, num_seqs_buckets)


def resolve_mixed_chunk_buckets(
    configured: Any,
    long_prefill_token_threshold: int,
    block_size: int,
    segmented: bool = True,
) -> list[int]:
    """Validate the chunk sizes of the mixed prefill and decode graphs.

    A mixed step runs one prefill chunk of ``C`` padded tokens and the running
    decode rows in one graph. A chunk after a cached prefix goes through the
    segmented attention kernel, so with segmented variants ``C`` must be a
    multiple of the kernel Q tile (128). Without them (``segmented`` False)
    every mixed chunk is a first segment and runs flash attention, which takes
    any length, so ``C`` can be, for example, 992: with up to 32 decode rows
    the C + B rows then fit 1024, the MLP row tile limit. Each chunk
    after the first starts where the previous one ended, so ``C`` must also be
    a multiple of the KV block size: the segmented kernel gives wrong output
    without an error when a chunk starts inside a block. In a step with
    running decodes the scheduler caps the chunk at the largest bucket. With no
    decode running the prompt prefills under ``long_prefill_token_threshold``
    alone (whole, when the budget holds it), so the largest bucket must not
    exceed the threshold.

    Args:
        configured: ``neuron_config.mixed_chunk_buckets``, or None.
        long_prefill_token_threshold: The scheduler's per-request chunk cap.
        block_size: The KV cache block size.
        segmented: Whether mixed graphs for chunks after a cached prefix
            (segmented attention) are compiled (``mixed_segmented_variants``).

    Returns:
        The ascending chunk sizes.

    Raises:
        ValueError: If a value breaks one of the rules above.

    Example:
        >>> resolve_mixed_chunk_buckets(None, 512, 32)
        [512]
        >>> resolve_mixed_chunk_buckets([256, 512], 512, 32)
        [256, 512]
        >>> resolve_mixed_chunk_buckets([992], 992, 32, segmented=False)
        [992]
        >>> resolve_mixed_chunk_buckets([4096], 8192, 32)
        [4096]
    """
    if not long_prefill_token_threshold or long_prefill_token_threshold <= 0:
        raise ValueError(
            "mixed_batching needs --long-prefill-token-threshold set to the chunk "
            "size C, for example 512."
        )
    buckets = [long_prefill_token_threshold] if configured is None else list(configured)
    if not buckets or not all(isinstance(b, int) and b > 0 for b in buckets):
        raise ValueError(
            f"mixed_chunk_buckets must be a non-empty list of positive ints, got "
            f"{configured!r}"
        )
    if buckets != sorted(set(buckets)):
        raise ValueError(
            f"mixed_chunk_buckets must be strictly ascending, got {buckets}"
        )
    for bucket in buckets:
        if segmented and bucket % _ATTENTION_KERNEL_PMAX:
            raise ValueError(
                f"mixed chunk bucket {bucket} is not a multiple of "
                f"{_ATTENTION_KERNEL_PMAX}, the segmented attention Q tile."
            )
        if bucket % block_size:
            raise ValueError(
                f"mixed chunk bucket {bucket} is not a multiple of the KV block "
                f"size {block_size}. A chunk that starts inside a KV block gets "
                "wrong segmented attention."
            )
    if buckets[-1] > long_prefill_token_threshold:
        raise ValueError(
            f"The largest mixed chunk bucket ({buckets[-1]}) must not exceed "
            f"long_prefill_token_threshold ({long_prefill_token_threshold})."
        )
    return buckets


def mixed_decode_buckets(
    num_seqs_buckets: list[int],
    lnc: int,
    sp_degree: int = 1,
    allowed: list[int] | None = None,
) -> list[int]:
    """Return the decode row buckets a mixed graph can use at one LNC degree.

    A mixed step runs the MLP once over all ``C + B`` rows. At more than 96
    rows nkilib takes its CTE MLP kernel, which shards the rows across the
    ``lnc`` cores of a logical core and asserts that the row count divides by
    ``lnc``. ``C`` is a multiple of 128, so ``C + B`` divides when ``B`` does.
    A sequence-parallel mixed step (``sp_degree`` = TP) also splits the rows
    evenly across the TP ranks, so ``B`` must be a multiple of both.
    A step with fewer decode rows than the smallest kept bucket pads up to it.

    Args:
        num_seqs_buckets: The ascending decode row buckets.
        lnc: The logical NeuronCore degree (1 or 2).
        sp_degree: The TP degree for a sequence-parallel mixed step, else 1.
        allowed: ``neuron_config.mixed_decode_row_buckets``, or None. When
            set, only these buckets get mixed graphs. Each must be a kept
            bucket, and the largest must be the largest kept bucket so that
            every decode row count still fits.

    Returns:
        The buckets in ``num_seqs_buckets`` that are multiples of ``lnc``.

    Raises:
        ValueError: If no bucket is a multiple of ``lnc``.

    Example:
        >>> mixed_decode_buckets([1, 2, 4, 8], 2)
        [2, 4, 8]
        >>> mixed_decode_buckets([1, 2, 4, 8], 1)
        [1, 2, 4, 8]
        >>> mixed_decode_buckets([1, 2, 4, 8], 2, sp_degree=4)
        [4, 8]
        >>> mixed_decode_buckets([1, 2, 4, 8, 16], 2, allowed=[4, 16])
        [4, 16]
    """
    multiple = math.lcm(lnc, sp_degree)
    buckets = [b for b in num_seqs_buckets if b % multiple == 0]
    if not buckets:
        raise ValueError(
            f"mixed_batching at LNC{lnc} (sequence-parallel degree {sp_degree}) needs a "
            f"num_seqs_buckets value that is a multiple of {multiple} (the MLP kernel "
            f"splits the C + B rows across the {lnc} cores, and a sequence-parallel "
            f"step splits them across the ranks); got {list(num_seqs_buckets)}."
        )
    if allowed is None:
        return buckets
    chosen = sorted(set(allowed))
    extra = [b for b in chosen if b not in buckets]
    if not chosen or extra:
        raise ValueError(
            f"mixed_decode_row_buckets {list(allowed)} must be a non-empty subset of "
            f"the mixed-eligible decode buckets {buckets}; not eligible: {extra}."
        )
    if chosen[-1] != buckets[-1]:
        raise ValueError(
            f"The largest mixed_decode_row_buckets value ({chosen[-1]}) must be "
            f"{buckets[-1]}, the largest eligible decode bucket, so every decode "
            "row count fits a mixed graph."
        )
    return chosen


# =============================================================================
# Other Utils
# =============================================================================


def get_max_num_batched_tokens(
    configured_value: int,
    max_model_len: int,
) -> int:
    """Clamp max_num_batched_tokens to not exceed max_model_len.

    Args:
        configured_value: The configured max_num_batched_tokens from scheduler config.
        max_model_len: The maximum model sequence length.

    Returns:
        min(configured_value, max_model_len).
    """
    return min(configured_value, max_model_len)
