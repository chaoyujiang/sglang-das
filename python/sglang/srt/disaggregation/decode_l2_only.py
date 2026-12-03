"""PR #38292, forward-ported for the V4.1 C1/C2 + request-window layout.

Only the long-history FULL KV/indexer regions land in host memory. Request
state, the target SWA ring, draft SWA tail and PD hidden rows retain their
existing wire protocol. No FULL device rows are allocated before RDMA ends.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.distributed as dist

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode_hicache_mixin import HiCacheRestoreResult
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.runtime_context import get_disagg

logger = logging.getLogger(__name__)


def _aligned(n: int, page_size: int) -> int:
    return (n + page_size - 1) // page_size * page_size


@dataclass
class L2OnlyStage:
    host_indices: torch.Tensor
    delta_len: int
    prefix_len: int
    fill_len: int
    swa_start: int
    swa_indices: torch.Tensor
    host_lock_node: Any = None
    host_lock_params: Any = None
    device_indices: Optional[torch.Tensor] = None
    consumer_index: int = -1
    queued: bool = False
    mapped: bool = False
    committed: bool = False
    released: bool = False


def v41_host_wire_buffers(group, device_ptrs, item_lens):
    """Match by physical buffer address; C2 indexer pages are FULL-page views.

    Never zip pool enumeration order with wire order: C1, C2 and their indexers
    have different layer-sharing maps and different native page dimensions.
    """
    by_ptr = {}
    for entry in group.entries:
        host = entry.host_pool
        buffers = getattr(host, "device_buffers", ())
        refs = getattr(host, "data_refs", ())
        if not buffers:
            continue
        if host.layout != "layer_first" or len(buffers) != len(refs):
            raise ValueError("L2-Only requires per-layer contiguous V4.1 host mirrors")
        for device, mirror in zip(buffers, refs, strict=True):
            if not mirror.is_contiguous() or mirror.shape[1] != host.item_bytes:
                raise ValueError("V4.1 host transfer page ABI mismatch")
            value = (mirror.data_ptr(), mirror.nbytes, host.item_bytes)
            ptr = device.data_ptr()
            if ptr in by_ptr and by_ptr[ptr] != value:
                raise ValueError("Ambiguous V4.1 host mirror")
            by_ptr[ptr] = value
    matched = []
    for ptr, item_len in zip(device_ptrs, item_lens, strict=True):
        value = by_ptr.get(ptr)
        if value is None or value[2] != item_len:
            raise ValueError(f"No ABI-compatible V4.1 host mirror for KV region {ptr}")
        matched.append(value)
    return tuple([value[column] for value in matched] for column in range(3))


class DecodeL2OnlyPreallocMixin:
    def _init_l2_only(self):
        self._l2_only = get_disagg().disaggregation_decode_l2_only_radix_cache

    def _configure_l2_only_wire(self, kv_args):
        if not self._l2_only:
            return
        pool = self.token_to_kv_pool
        if (
            getattr(pool, "request_window", None) is None
            or getattr(pool, "swa_kv_pool", None) is not None
            or not hasattr(self.token_to_kv_pool_allocator, "full_attn_allocator")
            or getattr(self.token_to_kv_pool_allocator, "swa_req_ring", False)
            or kv_args.num_draft_entries
        ):
            raise ValueError(
                "V4.1 L2-Only requires request-window SWA and uncompressed DSpark draft"
            )
        group = self.tree_cache.host_pool_group
        kv_args.kv_data_ptrs, kv_args.kv_data_lens, kv_args.kv_item_lens = (
            v41_host_wire_buffers(group, kv_args.kv_data_ptrs, kv_args.kv_item_lens)
        )
        kv_args.kv_data_mem_kinds = ["DRAM"] * len(kv_args.kv_data_ptrs)
        self.l2_only_host_pool = group.get_pool(PoolName.KV)
        logger.info(
            "V4.1 L2-Only: %d FULL KV/indexer host regions; SWA and request state stay on device",
            len(kv_args.kv_data_ptrs),
        )

    def _pre_alloc_l2_only(self, dr, prefix_indices, prefix_len, total_prefix_len, pm):
        req = dr.req
        page_size = self.token_to_kv_pool_allocator.page_size
        fill_len = self._pre_alloc_fill_len(req)
        assert total_prefix_len % page_size == 0
        delta_len = fill_len - total_prefix_len
        host_len = _aligned(delta_len, page_size)
        host_node = host_params = None
        if pm is not None and pm.l2_host_hit_length > 0:
            # Pin before host eviction; a matched L2 prefix is part of the promise to P.
            from sglang.srt.mem_cache.common import match_kv_cache

            rematch = match_kv_cache(
                req,
                self.tree_cache,
                req.origin_input_ids,
                cow_mamba=False,
                max_prefix_len=total_prefix_len,
            )
            host_node = rematch.best_match_node
            host_params = self.tree_cache.inc_host_lock_ref(host_node).to_dec_params()
            req.last_node = pm.last_device_node
            req.prefix_len = prefix_len
        host = self.l2_only_host_pool.alloc(host_len)
        if host is None:
            shortfall = host_len - self.l2_only_host_pool.available_size()
            self.tree_cache.evict_host(shortfall)
            # Host-only eviction skips nodes that still have GPU copies. Drop
            # evictable device copies so those host leaves can be reclaimed.
            # Prefixes pinned by in-flight requests remain protected.
            self.tree_cache.evict(EvictParams(num_tokens=shortfall))
            self.tree_cache.evict_host(shortfall)
            host = self.l2_only_host_pool.alloc(host_len)
        allocator = self.token_to_kv_pool_allocator
        swa_len = self._swa_tail_len(fill_len)
        swa_start = fill_len - swa_len
        swa = (
            None
            if host is None
            else allocator.swa_attn_allocator.alloc(_aligned(swa_len, page_size))
        )
        resources_ok = host is not None and swa is not None
        ok = torch.tensor([int(resources_ok)], dtype=torch.int64)
        self.tree_cache._all_reduce_attn_groups(ok, dist.ReduceOp.MIN)
        if not bool(ok.item()):
            if host is not None:
                self.l2_only_host_pool.free(host)
            if swa is not None:
                allocator.swa_attn_allocator.free(swa)
            if host_node is not None:
                self.tree_cache.dec_host_lock_ref(host_node, host_params)
            return None
        slots = self.req_to_token_pool.alloc([req])
        assert slots is not None
        if prefix_len:
            self.req_to_token_pool.write(
                (req.kv.req_pool_idx, slice(0, prefix_len)), prefix_indices
            )
        req.kv.kv_committed_len = req.kv.kv_allocated_len = fill_len
        req.kv.set_evicted_seqlen(ComponentType.SWA, swa_start)
        req.full_untruncated_fill_ids = req.origin_input_ids + req.output_ids
        req.dsv4_decode_radix_cache_prompt_len = fill_len
        # Cache only the history before the separately owned live SWA tail.
        # This also prevents a duplicate FULL merge from losing a SWA mapping.
        req.dsv4_decode_radix_cache_prompt_limit = swa_start
        req.dsv4_decode_radix_cache_prompt_once = True
        req.skip_radix_cache_insert = True
        req.prefix_len = prefix_len
        req.extend_end = fill_len
        dr.l2_only_stage = L2OnlyStage(
            host,
            delta_len,
            total_prefix_len,
            fill_len,
            swa_start,
            swa,
            host_node,
            host_params,
        )
        logger.info(
            "L2-Only stage rid=%s l1=%d prefix=%d host_delta=%d full_device_alloc=0 swa=%d",
            req.rid,
            prefix_len,
            total_prefix_len,
            host_len,
            len(swa),
        )
        return host[:delta_len]


class DecodeL2OnlyTransferMixin:
    def _init_l2_only(self):
        self._l2_only = get_disagg().disaggregation_decode_l2_only_radix_cache
        self.l2_only_pending_frees = []

    def _l2_full_allocator(self):
        allocator = self.tree_cache.token_to_kv_pool_allocator
        return allocator.full_attn_allocator

    def _l2_reduce(self, values):
        value = torch.tensor(values, dtype=torch.int64)
        self.tree_cache._all_reduce_attn_groups(value, dist.ReduceOp.MIN)
        return value.tolist()

    def _l2_dma_done(self, stage):
        return not stage.queued or (
            stage.consumer_index >= 0
            and self.tree_cache.is_load_back_event_done(stage.consumer_index)
        )

    def _l2_publish_mapping(self, dr):
        stage = dr.l2_only_stage
        if stage.mapped:
            return
        req = dr.req
        pm = dr.prefix_match
        if pm is not None and pm.needs_local_restore:
            self.tree_cache.req_to_token_pool.write(
                (req.kv.req_pool_idx, slice(pm.l1_prefix_len, pm.decode_prefix_len)),
                dr.hicache_restored_kv_indices,
            )
        row = self.tree_cache.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        row[stage.prefix_len : stage.fill_len] = stage.device_indices[: stage.delta_len]
        allocator = self.tree_cache.token_to_kv_pool_allocator
        # New FULL pages may contain old SWA mappings from an earlier owner.
        allocator.clear_full_to_swa_mapping(stage.device_indices)
        tail = row[stage.swa_start : stage.fill_len]
        allocator.set_full_to_swa_mapping(tail, stage.swa_indices[: len(tail)])
        stage.mapped = True
        logger.info(
            "L2-Only restored rid=%s full=%d prefix_restore=%d swa=%d",
            req.rid,
            len(stage.device_indices),
            pm.restore_token_count if pm is not None else 0,
            len(tail),
        )

    def _process_hicache_local_restores(self, decode_reqs):
        if not self._l2_only:
            return super()._process_hicache_local_restores(decode_reqs)
        self._drain_l2_only_pending_frees()
        cc = self.tree_cache.cache_controller
        # Every rank joins each collective, even when its local queue is empty.
        active = [
            dr
            for dr in decode_reqs
            if dr.hicache_restore_status == HiCacheRestoreResult.PENDING
        ]
        count = self._l2_reduce([len(active), -len(active)])
        if count[0] != -count[1]:
            # The following receiver poll propagates a rank-local failure.
            return
        candidates = []
        for dr in active:
            stage = dr.l2_only_stage
            if stage is None:
                raise RuntimeError("L2-Only receiver without a staging owner")
            if stage.queued:
                # Events have rank-local timing; only publish READY jointly.
                if self._l2_reduce([int(self._l2_dma_done(stage))])[0]:
                    self._l2_publish_mapping(dr)
                    dr.hicache_restore_status = HiCacheRestoreResult.READY
            else:
                candidates.append(dr)
        n = len(candidates)
        gate = self._l2_reduce([int(self.tree_cache.has_free_load_back_slot()), n, -n])
        if not gate[0] or gate[1] != -gate[2] or not n:
            return
        ready = self._l2_reduce(
            [int(dr.kv_receiver.poll() == KVPoll.Success) for dr in candidates]
        )
        allocator = self._l2_full_allocator()
        ledger = self._l2_reduce(
            [allocator.available_size() + self.tree_cache.full_evictable_size()]
        )[0]
        queued = []
        for dr, received in zip(candidates, ready, strict=True):
            if not received:
                continue
            stage = dr.l2_only_stage
            pm = dr.prefix_match
            demand = len(stage.host_indices) + (pm.restore_token_count if pm else 0)
            # Leave a page of decode growth per running/restoring request.
            running = len(self.scheduler.running_batch.reqs) + len(queued) + 1
            reserve = running * self.tree_cache.page_size
            if ledger < demand + reserve:
                continue
            shortfall = demand + reserve - allocator.available_size()
            if shortfall > 0:
                self.tree_cache.evict_for_alloc(EvictParams(num_tokens=shortfall))
            extra = [
                PoolTransfer(name=spec.pool_name, indices_from_pool=PoolName.KV)
                for spec in self.tree_cache.sidecar_pool_specs
                if spec.indices_from_pool == PoolName.KV
            ]
            before = len(cc.load_queue)
            device = cc.load(stage.host_indices, node_id=-1, extra_pools=extra)
            ok = self._l2_reduce([int(device is not None)])[0]
            if not ok:
                if device is not None:
                    del cc.load_queue[before:]
                    allocator.free(device)
                continue
            stage.device_indices = device
            # Current tree API returns a length and TreeLock, unlike the PR's receipt API.
            if pm is not None and pm.needs_local_restore:
                super()._try_hicache_queue_load_back(dr)
                failed = dr.hicache_restore_status == HiCacheRestoreResult.FAILED
                if self._l2_reduce([int(not failed)])[0] == 0:
                    # Tail remains queued so its buffers live until its DMA completes.
                    dr.hicache_restore_status = HiCacheRestoreResult.FAILED
            dr.hicache_restore_status = (
                HiCacheRestoreResult.FAILED
                if dr.hicache_restore_status == HiCacheRestoreResult.FAILED
                else HiCacheRestoreResult.PENDING
            )
            stage.queued = True
            queued.append(dr)
            ledger -= demand
        if queued:
            consumer = self.tree_cache.ready_to_load_host_cache()
            if consumer < 0:
                raise RuntimeError("L2-Only queued restore without a DMA consumer")
            for dr in queued:
                dr.l2_only_stage.consumer_index = consumer
                dr.hicache_load_consumer_index = consumer

    def _commit_hicache_local_restore_to_req(self, dr):
        stage = dr.l2_only_stage
        if stage is None:
            return super()._commit_hicache_local_restore_to_req(dr)
        assert stage.mapped and self._l2_dma_done(stage)
        super()._commit_hicache_local_restore_to_req(dr)
        self._l2_unpin_host(stage)
        self.tree_cache.host_pool_group.get_pool(PoolName.KV).free(stage.host_indices)
        stage.host_indices = None
        stage.device_indices = None  # FULL and SWA ownership now belongs to req.
        stage.committed = True

    def _l2_unpin_host(self, stage):
        if stage.host_lock_node is not None:
            self.tree_cache.dec_host_lock_ref(
                stage.host_lock_node, stage.host_lock_params
            )
            stage.host_lock_node = stage.host_lock_params = None

    def _clean_hicache_prefetch_resources(self, dr):
        if dr.l2_only_stage is None or dr.l2_only_stage.committed:
            return super()._clean_hicache_prefetch_resources(dr)
        # Failure is observed before the remote sender necessarily stops writing.
        # _release_request runs after the peer-drain gate, then after H2D completion.

    def _l2_release_uncommitted(self, dr):
        stage = dr.l2_only_stage
        if stage.released:
            return
        assert self._l2_dma_done(stage)
        allocator = self.tree_cache.token_to_kv_pool_allocator
        if stage.device_indices is not None:
            allocator.clear_full_to_swa_mapping(stage.device_indices)
            self._l2_full_allocator().free(stage.device_indices)
            stage.device_indices = None
        allocator.swa_attn_allocator.free(stage.swa_indices)
        stage.swa_indices = None
        self.tree_cache.host_pool_group.get_pool(PoolName.KV).free(stage.host_indices)
        stage.host_indices = None
        self._l2_unpin_host(stage)
        super()._clean_hicache_prefetch_resources(dr)
        self.tree_cache.unlock(dr.req.lock)
        dr.req.lock = None
        self.tree_cache.req_to_token_pool.free(dr.req)
        dr.req.kv.mark_kv_released()
        stage.released = True

    def _release_request(self, dr):
        stage = dr.l2_only_stage
        if stage is None or stage.committed:
            return super()._release_request(dr)
        if not self._l2_reduce([int(self._l2_dma_done(stage))])[0]:
            if not any(item is dr for item in self.l2_only_pending_frees):
                self.l2_only_pending_frees.append(dr)
            return
        self._l2_release_uncommitted(dr)

    def _drain_l2_only_pending_frees(self):
        if not self._l2_only:
            return
        pending = []
        count = self._l2_reduce(
            [len(self.l2_only_pending_frees), -len(self.l2_only_pending_frees)]
        )
        if count[0] != -count[1]:
            raise RuntimeError(
                "L2-Only pending release order diverged across attention ranks"
            )
        ready = (
            self._l2_reduce(
                [
                    int(self._l2_dma_done(dr.l2_only_stage))
                    for dr in self.l2_only_pending_frees
                ]
            )
            if count[0]
            else []
        )
        for dr, done in zip(self.l2_only_pending_frees, ready, strict=True):
            if done:
                self._l2_release_uncommitted(dr)
            else:
                pending.append(dr)
        self.l2_only_pending_frees = pending

    def resolve_deferred_releases(self):
        self._drain_l2_only_pending_frees()
        return super().resolve_deferred_releases()

    def has_pending_deferred_releases(self):
        return (
            bool(self.l2_only_pending_frees) or super().has_pending_deferred_releases()
        )
