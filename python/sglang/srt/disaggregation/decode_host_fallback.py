"""Request-local host staging for V4.1 FULL KV and its indexer pages."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.srt.managers.cache_controller import CacheOperation
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

if TYPE_CHECKING:
    import torch


class DecodeHostKVStage:
    def __init__(
        self,
        host_indices: torch.Tensor,
        fill_len: int,
        swa_indices: torch.Tensor | None,
        swa_start: int,
    ):
        self.host_indices = host_indices
        self.fill_len = fill_len
        self.swa_indices = swa_indices
        self.swa_start = swa_start
        self.copy_event = None

    def start_copy(self, cache, full_indices: torch.Tensor) -> None:
        sidecars = [
            PoolTransfer(
                name=spec.pool_name,
                host_indices=self.host_indices,
                device_indices=full_indices,
                indices_from_pool=PoolName.KV,
            )
            for spec in cache.sidecar_pool_specs
            if spec.indices_from_pool == PoolName.KV
        ]
        controller = cache.cache_controller
        operation = CacheOperation(
            self.host_indices, full_indices, node_id=-1, pool_transfers=sidecars
        )
        host, device, sidecars = controller._move_op_indices(operation)
        completion = controller.l2_transfer_engine.submit_host_to_device(
            controller._l2_load_transfers(host, device, sidecars),
            transfer_layer_id_max=controller.transfer_layer_id_max,
        )
        self.copy_event = completion.finish_event


def v41_host_wire_buffers(cache, device_ptrs, item_lens):
    """Pair wire entries by physical address, including shared C1/C2 indexers."""
    group = cache.host_pool_group
    names = [PoolName.KV] + [
        spec.pool_name
        for spec in cache.sidecar_pool_specs
        if spec.indices_from_pool == PoolName.KV
    ]
    host_by_device = {}
    for name in names:
        pool = group.get_pool(name)
        buffers = getattr(pool, "device_buffers", ())
        if not buffers:
            continue
        mirrors = pool.data_refs
        if (
            pool.layout != "layer_first"
            or not pool.pin_memory
            or len(buffers) != len(mirrors)
        ):
            raise ValueError("V4.1 host fallback requires pinned per-layer mirrors.")
        for device, host in zip(buffers, mirrors, strict=True):
            if not host.is_contiguous() or host[0].nbytes != pool.item_bytes:
                raise ValueError("V4.1 host KV mirror has an incompatible page stride.")
            key = (device.data_ptr(), pool.item_bytes)
            region = (host.data_ptr(), host.nbytes)
            if host_by_device.setdefault(key, region) != region:
                raise ValueError("Multiple V4.1 host mirrors for one wire entry.")

    regions = [
        host_by_device.get(entry) for entry in zip(device_ptrs, item_lens, strict=True)
    ]
    if not regions or any(region is None for region in regions):
        raise ValueError("No matching host mirror for a V4.1 FULL KV wire entry.")
    pointers, lengths = zip(*regions, strict=True)
    return list(pointers), list(lengths)
