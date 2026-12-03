"""Lifetime and wire-ABI tests for V4.1 L2-only PD decode."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodeHiCacheTransferMixin,
    DecodePrefixMatch,
    HiCacheRestoreResult,
)
from sglang.srt.disaggregation.decode_l2_only import (
    DecodeL2OnlyPreallocMixin,
    DecodeL2OnlyTransferMixin,
    L2OnlyStage,
    v41_host_wire_buffers,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class WireTests(unittest.TestCase):
    def test_wire_uses_buffer_identity_and_full_page_units(self):
        # Simulate a C1 row and a grouped C2 indexer page, in reversed wire order.
        a, b = (
            torch.empty((4, 608), dtype=torch.uint8),
            torch.empty((4, 1152), dtype=torch.uint8),
        )
        ha, hb = (
            torch.empty((8, 608), dtype=torch.uint8),
            torch.empty((8, 1152), dtype=torch.uint8),
        )
        group = NS(
            entries=[
                NS(
                    host_pool=NS(
                        layout="layer_first",
                        device_buffers=[a],
                        data_refs=[ha],
                        item_bytes=608,
                    )
                ),
                NS(
                    host_pool=NS(
                        layout="layer_first",
                        device_buffers=[b],
                        data_refs=[hb],
                        item_bytes=1152,
                    )
                ),
            ]
        )
        ptrs, sizes, items = v41_host_wire_buffers(
            group, [b.data_ptr(), a.data_ptr()], [1152, 608]
        )
        self.assertEqual(ptrs, [hb.data_ptr(), ha.data_ptr()])
        self.assertEqual(sizes, [hb.nbytes, ha.nbytes])
        self.assertEqual(items, [1152, 608])
        with self.assertRaises(ValueError):
            v41_host_wire_buffers(group, [b.data_ptr()], [608])
        with self.assertRaises(ValueError):
            v41_host_wire_buffers(group, [12345], [1152])


class HostRuntimeTests(unittest.TestCase):
    def test_allocator_reuses_mains_loaded_runtime_resolver(self):
        from sglang.srt.mem_cache.pool_host import common

        runtime = MagicMock()
        with (
            patch(
                "sglang.srt.distributed.device_communicators.cuda_wrapper.get_loaded_hip_runtime",
                return_value=runtime,
            ) as resolve,
            patch.object(common.ctypes, "CDLL") as load,
        ):
            self.assertIs(common._hip_runtime.__wrapped__(), runtime)
            resolve.assert_called_once_with()
            load.assert_not_called()
            self.assertEqual(
                runtime.hipHostGetDevicePointer.restype, common.ctypes.c_int
            )

    def test_pointer_translation_uses_the_allocation_runtime(self):
        from sglang.srt.mem_cache.pool_host import common

        runtime = MagicMock()

        def translate(destination, host_pointer, flags):
            common.ctypes.cast(
                destination, common.ctypes.POINTER(common.ctypes.c_void_p)
            )[0] = 0x123400000000
            self.assertEqual(host_pointer.value, 0x567800000000)
            self.assertEqual(flags.value, 0)
            return 0

        runtime.hipHostGetDevicePointer.side_effect = translate
        with (
            patch.object(common, "_HIP_RT", None),
            patch.object(common, "_hip_runtime", return_value=runtime) as resolve,
        ):
            self.assertEqual(
                common._hip_host_get_device_pointer(0x567800000000), 0x123400000000
            )
            resolve.assert_called_once_with()
            common._hip_host_get_device_pointer(0x567800000000)
            resolve.assert_called_once_with()


class AdmissionTests(unittest.TestCase):
    def make_queue(self, host_ok=True, swa_ok=True):
        q = DecodeL2OnlyPreallocMixin()
        host = NS(
            alloc=MagicMock(return_value=torch.arange(32, 48) if host_ok else None),
            free=MagicMock(),
            available_size=MagicMock(return_value=8),
        )
        swa = NS(
            alloc=MagicMock(return_value=torch.arange(64, 80) if swa_ok else None),
            free=MagicMock(),
        )
        full = NS(
            alloc=MagicMock(side_effect=AssertionError("FULL allocation at admission"))
        )
        q.token_to_kv_pool_allocator = NS(
            page_size=16, swa_attn_allocator=swa, full_attn_allocator=full
        )
        q.tree_cache = NS(
            _all_reduce_attn_groups=lambda *a: None,
            evict_host=MagicMock(),
            evict=MagicMock(),
        )
        q.req_to_token_pool = NS(alloc=MagicMock(return_value=[1]), write=MagicMock())
        q.l2_only_host_pool = host
        q._pre_alloc_fill_len = lambda req: 48
        q._swa_tail_len = lambda length: 16
        req = NS(
            rid="r",
            origin_input_ids=list(range(48)),
            output_ids=[],
            kv=NS(req_pool_idx=1, set_evicted_seqlen=MagicMock()),
        )
        return q, NS(req=req, l2_only_stage=None), host, swa, full

    def test_admission_stages_delta_without_allocating_full(self):
        q, dr, host, swa, full = self.make_queue()
        result = q._pre_alloc_l2_only(dr, torch.arange(32), 32, 32, None)
        self.assertEqual(result.tolist(), list(range(32, 48)))
        full.alloc.assert_not_called()
        self.assertIsNone(dr.l2_only_stage.device_indices)
        self.assertEqual(dr.l2_only_stage.swa_start, 32)
        self.assertEqual(dr.req.dsv4_decode_radix_cache_prompt_limit, 32)
        self.assertEqual(dr.req.kv.kv_allocated_len, 48)
        q.tree_cache.evict_host.assert_not_called()
        q.tree_cache.evict.assert_not_called()

    def test_host_shortfall_reclaims_gpu_backed_host_leaves_before_retry(self):
        q, dr, host, swa, full = self.make_queue()
        state = {"gpu_copy": True, "free": 8}
        events = []

        def allocate(length):
            events.append(("alloc", length))
            return torch.arange(32, 48) if state["free"] >= length else None

        def evict_host(length):
            events.append(("host", length))
            if not state["gpu_copy"]:
                state["free"] += length

        def evict_device(params):
            events.append(("device", params.num_tokens))
            state["gpu_copy"] = False

        host.alloc.side_effect = allocate
        host.available_size.side_effect = lambda: state["free"]
        q.tree_cache.evict_host.side_effect = evict_host
        q.tree_cache.evict.side_effect = evict_device
        result = q._pre_alloc_l2_only(dr, torch.arange(32), 32, 32, None)
        self.assertEqual(result.tolist(), list(range(32, 48)))
        self.assertEqual(
            events,
            [("alloc", 16), ("host", 8), ("device", 8), ("host", 8), ("alloc", 16)],
        )
        full.alloc.assert_not_called()

    def test_unreclaimable_host_shortfall_does_not_claim_swa_or_request(self):
        q, dr, host, swa, full = self.make_queue(host_ok=False)
        self.assertIsNone(q._pre_alloc_l2_only(dr, None, 0, 32, None))
        self.assertEqual(host.alloc.call_count, 2)
        self.assertEqual(q.tree_cache.evict_host.call_count, 2)
        self.assertEqual(q.tree_cache.evict.call_args.args[0].num_tokens, 8)
        swa.alloc.assert_not_called()
        q.req_to_token_pool.alloc.assert_not_called()
        self.assertIsNone(dr.l2_only_stage)

    def test_host_prefix_lock_survives_reclaim_and_is_released_on_shortfall(self):
        q, dr, host, swa, full = self.make_queue(host_ok=False)
        node, params = object(), object()
        q.tree_cache.inc_host_lock_ref = MagicMock(
            return_value=NS(to_dec_params=lambda: params)
        )
        q.tree_cache.dec_host_lock_ref = MagicMock()

        def reclaim(length):
            q.tree_cache.inc_host_lock_ref.assert_called_once_with(node)
            q.tree_cache.dec_host_lock_ref.assert_not_called()

        q.tree_cache.evict_host.side_effect = reclaim
        with patch(
            "sglang.srt.mem_cache.common.match_kv_cache",
            return_value=NS(best_match_node=node),
        ):
            self.assertIsNone(
                q._pre_alloc_l2_only(
                    dr,
                    torch.arange(16),
                    16,
                    32,
                    NS(l2_host_hit_length=16, last_device_node=object()),
                )
            )
        q.tree_cache.dec_host_lock_ref.assert_called_once_with(node, params)
        q.req_to_token_pool.alloc.assert_not_called()

    def test_swa_shortfall_rolls_back_host_without_claiming_request(self):
        q, dr, host, swa, full = self.make_queue(swa_ok=False)
        self.assertIsNone(q._pre_alloc_l2_only(dr, None, 0, 32, None))
        host.free.assert_called_once()
        q.req_to_token_pool.alloc.assert_not_called()

    def test_peer_shortfall_rolls_back_both_local_resources(self):
        q, dr, host, swa, full = self.make_queue()
        q.tree_cache._all_reduce_attn_groups = lambda tensor, op: tensor.zero_()
        self.assertIsNone(q._pre_alloc_l2_only(dr, None, 0, 32, None))
        host.free.assert_called_once()
        swa.free.assert_called_once()
        q.req_to_token_pool.alloc.assert_not_called()


class LifetimeTests(unittest.TestCase):
    def test_disabled_mode_needs_no_hicache_controller_or_collectives(self):
        q = DecodeL2OnlyTransferMixin()
        q._l2_only = False
        q.tree_cache = object()
        q._drain_l2_only_pending_frees()

    def test_abort_defers_host_device_and_request_release_until_dma_done(self):
        q = DecodeL2OnlyTransferMixin()
        q._l2_only = True
        q.l2_only_pending_frees = []
        q._l2_reduce = lambda values: values
        stage = L2OnlyStage(
            torch.arange(16),
            16,
            0,
            16,
            0,
            torch.arange(16),
            device_indices=torch.arange(16),
            queued=True,
            consumer_index=0,
        )
        dr = NS(l2_only_stage=stage)
        q.tree_cache = NS(is_load_back_event_done=lambda index: False)
        q._l2_release_uncommitted = MagicMock()
        q._release_request(dr)
        q._release_request(dr)
        q._l2_release_uncommitted.assert_not_called()
        self.assertEqual(q.l2_only_pending_frees, [dr])
        q._drain_l2_only_pending_frees()
        q._l2_release_uncommitted.assert_not_called()
        q.tree_cache.is_load_back_event_done = lambda index: True
        q._drain_l2_only_pending_frees()
        q._l2_release_uncommitted.assert_called_once_with(dr)
        self.assertEqual(q.l2_only_pending_frees, [])

    def test_full_swa_mapping_is_installed_before_hidden_injection(self):
        q = DecodeL2OnlyTransferMixin()
        row = torch.zeros((2, 64), dtype=torch.int64)
        stage = L2OnlyStage(
            torch.arange(32),
            24,
            16,
            40,
            32,
            torch.arange(80, 96),
            device_indices=torch.arange(100, 132),
        )
        req = NS(rid="r", kv=NS(req_pool_idx=1))
        allocator = NS(
            clear_full_to_swa_mapping=MagicMock(), set_full_to_swa_mapping=MagicMock()
        )
        q.tree_cache = NS(
            req_to_token_pool=NS(req_to_token=row), token_to_kv_pool_allocator=allocator
        )
        dr = NS(l2_only_stage=stage, req=req, prefix_match=None)
        q._l2_publish_mapping(dr)
        self.assertTrue(stage.mapped)
        self.assertEqual(row[1, 16:40].tolist(), list(range(100, 124)))
        args = allocator.set_full_to_swa_mapping.call_args.args
        self.assertEqual(args[0].tolist(), list(range(116, 124)))
        self.assertEqual(args[1].tolist(), list(range(80, 88)))
        q._l2_publish_mapping(dr)
        allocator.set_full_to_swa_mapping.assert_called_once()


class RestoreHarness(DecodeL2OnlyTransferMixin, DecodeHiCacheTransferMixin):
    pass


class DonatedSWACleanupTests(unittest.TestCase):
    def test_long_prefix_supplies_one_index_per_page_and_cleans_once(self):
        from sglang.srt.mem_cache.common import _release_donated_swa_slots

        donated = 1046784
        row = torch.arange(donated + 512, dtype=torch.int64).unsqueeze(0)
        allocator = NS(page_size=256, free_swa=MagicMock())
        tree = NS(
            token_to_kv_pool_allocator=allocator, req_to_token_pool=NS(req_to_token=row)
        )
        req = NS(dsv4_donated_swa_len=donated, kv=NS(holds_kv=True, req_pool_idx=0))
        _release_donated_swa_slots(req, tree)
        actual = allocator.free_swa.call_args.args[0]
        self.assertEqual(actual.numel(), donated // 256)
        self.assertTrue(torch.equal(actual, row[0, :donated:256]))
        self.assertEqual(req.dsv4_donated_swa_len, 0)
        _release_donated_swa_slots(req, tree)
        allocator.free_swa.assert_called_once()

    def test_page_representatives_release_sparse_peers_and_preserve_live_tail(self):
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.common import _release_donated_swa_slots

        allocator = object.__new__(SWATokenToKVPoolAllocator)
        allocator.page_size = 4
        allocator._swa_req_ring = False
        allocator.free_group = None
        allocator.swa_attn_allocator = NS(
            debug_mode=False, free=MagicMock(), available_size=lambda: 0, size=32
        )
        allocator.full_to_swa_index_mapping = torch.zeros(32, dtype=torch.int64)
        allocator.full_to_swa_index_mapping[12:16] = torch.arange(8, 12)
        allocator.full_to_swa_index_mapping[20:24] = torch.arange(16, 20)
        # Physical full pages may be reordered; the second donated page is
        # already tombstoned and the third page remains live/request-owned.
        row = torch.tensor([[12, 13, 14, 15, 4, 5, 6, 7, 20, 21, 22, 23]])
        tree = NS(
            token_to_kv_pool_allocator=allocator, req_to_token_pool=NS(req_to_token=row)
        )
        req = NS(dsv4_donated_swa_len=8, kv=NS(holds_kv=True, req_pool_idx=0))
        _release_donated_swa_slots(req, tree)
        self.assertEqual(
            allocator.swa_attn_allocator.free.call_args.args[0].tolist(),
            list(range(8, 12)),
        )
        self.assertEqual(allocator.full_to_swa_index_mapping[12:16].tolist(), [0] * 4)
        self.assertEqual(
            allocator.full_to_swa_index_mapping[20:24].tolist(), list(range(16, 20))
        )

    def test_page_size_one_preserves_all_indices(self):
        from sglang.srt.mem_cache.common import _release_donated_swa_slots

        allocator = NS(page_size=1, free_swa=MagicMock())
        row = torch.tensor([[7, 2, 9, 11]])
        tree = NS(
            token_to_kv_pool_allocator=allocator, req_to_token_pool=NS(req_to_token=row)
        )
        req = NS(dsv4_donated_swa_len=3, kv=NS(holds_kv=True, req_pool_idx=0))
        _release_donated_swa_slots(req, tree)
        self.assertEqual(allocator.free_swa.call_args.args[0].tolist(), [7, 2, 9])


class RestoreTests(unittest.TestCase):
    def test_prompt_donation_never_includes_live_swa_pages(self):
        from array import array

        from sglang.srt.managers.scheduler_components.batch_result_processor import (
            SchedulerBatchResultProcessor,
        )

        kv = NS(
            cache_protected_len=1536,
            get_evicted_seqlen=lambda ct: 1536,
            set_evicted_seqlen=MagicMock(),
        )
        req = NS(
            dsv4_decode_radix_cache_prompt_once=True,
            dsv4_decode_radix_cache_prompt_len=1925,
            dsv4_decode_radix_cache_prompt_limit=1536,
            extend_end=1925,
            prefix_len=1925,
            extra_key=None,
            get_fill_ids=lambda: array("i", range(1925)),
            kv=kv,
        )
        tree = NS(page_size=256, is_eagle=False, checkpoint=MagicMock())
        processor = NS(tree_cache=tree, model_config=NS(sliding_window_size=0))
        SchedulerBatchResultProcessor._maybe_insert_dsv4_decode_radix_prompt(
            processor, req
        )
        tree.checkpoint.assert_called_once_with(req, up_to=1536)
        self.assertEqual(req.dsv4_donated_swa_len, 1536)
        self.assertEqual(req.prefix_len, 1925)
        self.assertFalse(req.allow_radix_cache_insert_once)

    def test_l2_prefix_and_received_tail_join_only_after_dma_completion(self):
        q = RestoreHarness()
        q._l2_only = True
        q.l2_only_pending_frees = []
        q._l2_reduce = lambda values: values
        q.scheduler = NS(running_batch=NS(reqs=[]))
        row = torch.zeros((2, 64), dtype=torch.int64)
        row[1, :16] = torch.arange(10, 26)

        def write(indices, values):
            row[indices] = values

        full = NS(available_size=lambda: 128, free=MagicMock())
        allocator = NS(
            full_attn_allocator=full,
            clear_full_to_swa_mapping=MagicMock(),
            set_full_to_swa_mapping=MagicMock(),
        )
        host = NS(free=MagicMock())
        cc = NS(load_queue=[])

        def load(host_indices, **kwargs):
            cc.load_queue.append(object())
            return torch.arange(100, 116)

        cc.load = load
        q.tree_cache = NS(
            cache_controller=cc,
            page_size=16,
            token_to_kv_pool_allocator=allocator,
            full_evictable_size=lambda: 0,
            evict_for_alloc=MagicMock(),
            sidecar_pool_specs=[],
            has_free_load_back_slot=lambda: True,
            is_load_back_event_done=lambda index: False,
            ready_to_load_host_cache=lambda: 1,
            init_load_back=lambda params: (16, 99),
            path_device_indices=lambda node: torch.arange(10, 42),
            lock=lambda node: NS(node=node),
            unlock=MagicMock(),
            req_to_token_pool=NS(req_to_token=row, write=write),
            host_pool_group=NS(get_pool=lambda name: host),
        )
        req = NS(
            rid="r",
            kv=NS(req_pool_idx=1),
            origin_input_ids=list(range(48)),
            last_node=1,
            prefix_len=16,
            lock=NS(node=1),
        )
        stage = L2OnlyStage(torch.arange(16), 16, 32, 48, 32, torch.arange(80, 96))
        pm = DecodePrefixMatch(torch.arange(10, 26), 16, 0, 1)
        dr = NS(
            req=req,
            prefix_match=pm,
            l2_only_stage=stage,
            kv_receiver=NS(poll=lambda: KVPoll.Success),
            hicache_restore_status=HiCacheRestoreResult.PENDING,
            hicache_restore_lock=None,
            hicache_load_consumer_index=-1,
            hicache_restored_kv_indices=None,
        )
        rematch = NS(best_match_node=99, host_hit_length=16, device_prefix_len=16)
        with patch(
            "sglang.srt.disaggregation.decode_hicache_mixin.match_kv_cache",
            return_value=rematch,
        ):
            q._process_hicache_local_restores([dr])
        self.assertTrue(stage.queued)
        self.assertFalse(stage.mapped)
        self.assertEqual(torch.count_nonzero(row[1, 16:]).item(), 0)
        q._process_hicache_local_restores([dr])
        self.assertFalse(stage.mapped)
        q.tree_cache.is_load_back_event_done = lambda index: True
        q._process_hicache_local_restores([dr])
        self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.READY)
        self.assertEqual(row[1, 16:32].tolist(), list(range(26, 42)))
        self.assertEqual(row[1, 32:48].tolist(), list(range(100, 116)))
        q._commit_hicache_local_restore_to_req(dr)
        self.assertEqual(req.prefix_len, 32)
        self.assertEqual(req.lock.node, 99)
        self.assertTrue(stage.committed)
        host.free.assert_called_once()
        full.free.assert_not_called()


if __name__ == "__main__":
    unittest.main()
