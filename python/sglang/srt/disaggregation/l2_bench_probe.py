"""Optional 1 Hz CPU-side accounting for the L2-only A/B experiment.

No device synchronization or tensor copies are performed. Each DP rank writes
its own file. This module is inactive unless the benchmark env is provided.
"""

import json
import os
import time
from pathlib import Path

from sglang.srt.runtime_context import get_parallel


def sample(s):
    now = time.monotonic()
    if now < getattr(s, "_l2_bench_next", 0):
        return
    s._l2_bench_next = now + 1
    try:
        p = s.disagg_decode_prealloc_queue
        t = s.disagg_decode_transfer_queue
        a = p.token_to_kv_pool_allocator
        tree = s.tree_cache
        if not hasattr(s, "_l2_bench_file"):
            from sglang.srt.disaggregation.utils import get_kv_transfer_buf_infos

            folder = Path(os.environ["SGLANG_L2_BENCH_PROBE_DIR"])
            folder.mkdir(parents=True, exist_ok=True)
            s._l2_bench_file = (
                folder / f"dp-{get_parallel().dp_rank}-pid-{os.getpid()}.jsonl"
            ).open("a", buffering=1)
            _, lengths, _ = get_kv_transfer_buf_infos(p.token_to_kv_pool)
            s._l2_bench_bytes = sum(lengths)
        r = {
            "time": time.time(),
            "pid": os.getpid(),
            "dp_rank": get_parallel().dp_rank,
            "l2_only": p._l2_only,
            "full_capacity": a.full_attn_allocator.size,
            "full_free": a.full_available_size(),
            "full_evictable": tree.full_evictable_size(),
            "full_protected": tree.full_protected_size(),
            "swa_free": a.swa_available_size(),
            "full_wire_buffer_bytes": s._l2_bench_bytes,
            "prealloc_queue": len(p.queue),
            "transfer_queue": len(t.queue),
            "waiting_queue": len(s.waiting_queue),
            "running": len(s.running_batch.reqs),
            "staged_host_tokens": 0,
            "staged_gpu_tokens": 0,
            "pending_staged_requests": 0,
            "device_receive_reserved_tokens": 0,
        }
        for dr in t.queue:
            stage = getattr(dr, "l2_only_stage", None)
            if stage is not None and not stage.committed and not stage.released:
                r["pending_staged_requests"] += 1
                if stage.host_indices is not None:
                    r["staged_host_tokens"] += len(stage.host_indices)
                if stage.device_indices is not None:
                    r["staged_gpu_tokens"] += len(stage.device_indices)
            elif stage is None:
                pm = getattr(dr, "prefix_match", None)
                # Incremental receive/loadback slots reserved before decode in B.
                r["device_receive_reserved_tokens"] += max(
                    0, dr.req.kv.kv_allocated_len - (pm.l1_prefix_len if pm else 0)
                )
        from sglang.srt.mem_cache.hicache_storage import PoolName

        host = tree.host_pool_group.get_pool(PoolName.KV)
        r["host_capacity"] = host.logical_size
        r["host_free"] = host.available_size()
        s._l2_bench_file.write(json.dumps(r) + "\n")
    except Exception as e:
        # A failed observer must never alter serving progress.
        if not getattr(s, "_l2_bench_error", False):
            import logging

            logging.getLogger(__name__).warning("L2 benchmark observer failed: %r", e)
            s._l2_bench_error = True
