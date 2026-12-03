# DeepSeek V4.1 decode L2-only cache on HCU

This forward port of [SGLang PR #38292](https://github.com/sgl-project/sglang/pull/38292)
receives the long-history C1/C2 KV and indexer buffers into the decode rank's own
HiCache host pool. It allocates FULL GPU rows after RDMA completes and restores
the buffers before decode consumes them. The target SWA request window, pending
compression state, uncompressed DSpark draft SWA tail, and PD hidden-state
protocol stay on the device.

## Requirements and flags

The validated deployment uses HCU, DTK 26.04.1, FP8 KV, DSpark block size 5,
one TP8/EP8/CP8 prefill node and one TP8/EP8/attention-DP8 decode node. Decode
uses full CUDA graphs with maximum batch size 16 per attention DP rank. The
configured context length is 1,048,576; actual concurrency is constrained by the
separate FULL, SWA, request-state and host pools.

Keep prefill radix cache enabled. For decode, export:

```bash
export HSA_USERPTR_FOR_PAGED_MEM=0
export SGLANG_EXPERIMENTAL_DSV4_DECODE_RADIX_CACHE=1
export SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE=1
```

Add these arguments to the existing model and parallelism configuration:

```bash
--disaggregation-mode decode \
--disaggregation-transfer-backend mooncake \
--disaggregation-decode-enable-radix-cache \
--disaggregation-decode-l2-only-radix-cache \
--enable-hierarchical-cache \
--hicache-mem-layout layer_first \
--hicache-ratio 1.0 \
--hicache-write-policy write_through \
--enable-encoder-swa-bounded-replay
```

This implementation validates DeepSeek V4.1 request-window SWA with PP=1. It
rejects HiSparse, L3 storage, role switching, extra draft KV wire entries and
other staging/host-receive modes. Mooncake was exercised on HCU. NIXL passes
configuration validation but was not exercised in the recorded deployment.
V4 host pools do not support `--hicache-size`; use the ratio setting.

For an A/B comparison, keep decode radix and HiCache enabled in both arms and
omit only `--disaggregation-decode-l2-only-radix-cache` in the baseline. Disabling
decode radix changes the prefix-cache behavior and is a different comparison.

## Ownership and observability

The live SWA tail stays request-owned when a prompt is donated to radix. Duplicate
FULL prefix merges must not discard that tail's private mapping. Host buffers
and request slots remain owned until both transfer acknowledgement and local
DMA completion permit release. HCU allocation and pointer translation reuse
main's loaded HIP runtime resolver rather than opening a second runtime.

The optional `SGLANG_L2_BENCH_PROBE_DIR` enables per-rank CPU-side accounting at
most once per second. It is off by default. It records allocator capacity/free
space, protected/evictable radix tokens, host staging, GPU receive reservation
and queue lengths without copying device tensors for sampling.

## Interpreting capacity and performance

L2-only postpones GPU allocation; it does not automatically shrink or enlarge a
preallocated GPU KV pool. Host space is shared by prefix copies and incoming
suffixes. A host/device ratio of 1 can move the admission bottleneck to host
memory. On a staging allocation shortfall, the upstream reclaim sequence is
host eviction, evictable GPU eviction, then host eviction again before retry.
The GPU eviction makes eligible dual-resident nodes into host-only leaves;
in-flight prefix locks remain protected. Size the host pool with both prefix
retention and in-flight staging in mind, respecting the node's shared GTT budget.

Donated-prefix SWA cleanup passes one representative per full page to the
set-shaped free API. Passing every token duplicates each page expansion and
creates a roughly 2 GiB indexing temporary for a 1M prefix at page size 256.
The representative path retains sparse/tombstoned-page handling and keeps the
live request tail outside the donated prefix. This cleanup applies in both
receive modes; it does not change KV-pool capacity.

A 128K-input/1K-output test with 64K token hits reduced non-evictable FULL GPU
occupancy in the original deployment, while end-to-end latency and throughput
remained limited by a busy single prefill node. It did not establish a maximum
simultaneous decode concurrency or numerical equivalence of long generations.

Run the focused unit tests in the HCU runtime environment:

```bash
python3 test/registered/unit/disaggregation/test_decode_l2_only_v41.py -v
python3 test/registered/unit/disaggregation/test_decode_hicache_tree_core.py -v
```
