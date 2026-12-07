"""CPU coverage of the V4.1 FULL KV host fallback."""

import struct
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest
from sglang.srt.disaggregation.decode_host_fallback import (
    DecodeHostKVStage,
    v41_host_wire_buffers,
)
from sglang.srt.disaggregation.mooncake.conn import (
    KVArgsRegisterInfo,
    MooncakeKVReceiver,
    TransferInfo,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestDecodeHostFallback(unittest.TestCase):
    @patch("sglang.srt.disaggregation.decode._is_fake_transfer", return_value=False)
    def test_stage_requires_full_gpu_shortage_and_host_credit(self, _):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.host_fallback_pool = Mock()
        queue.host_fallback_pool.available_size.return_value = 8
        queue._pre_alloc_fill_len = Mock(return_value=7)
        queue._host_fallback_full_allocator = Mock()
        full_available = queue._host_fallback_full_allocator.return_value.available_size
        receiver = SimpleNamespace(supports_host_destination=True)
        entry = DecodeRequest(req=Mock(), kv_receiver=receiver)

        full_available.return_value = 8
        self.assertFalse(queue._can_stage_full_kv(entry, 7, 8))
        full_available.return_value = 4
        self.assertTrue(queue._can_stage_full_kv(entry, 7, 8))
        receiver.supports_host_destination = False
        self.assertFalse(queue._can_stage_full_kv(entry, 7, 8))
        receiver.supports_host_destination = True
        self.assertFalse(queue._can_stage_full_kv(entry, 7, 12))
        self.assertFalse(queue._can_stage_full_kv(entry, 6, 8))

    def test_restore_waits_for_capacity_and_copy_completion(self):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.scheduler = SimpleNamespace(running_batch=SimpleNamespace(reqs=[]))
        queue.host_fallback_pool = Mock()
        queue.req_to_token_pool = Mock()
        queue.token_to_kv_pool_allocator = Mock()
        queue._allocatable_token_budgets = Mock(return_value=4)
        queue._required_admission_tokens = Mock(return_value=8)
        queue._host_fallback_full_allocator = Mock()
        queue.tree_cache = Mock(sidecar_pool_specs=[])
        full = list(range(20, 28))
        queue._host_fallback_full_allocator.return_value.alloc.return_value = full
        host = list(range(8))
        swa = list(range(12, 16))
        stage = DecodeHostKVStage(host, 7, swa, 4)
        entry = DecodeRequest(
            req=SimpleNamespace(kv=SimpleNamespace(req_pool_idx=2, kv_allocated_len=0)),
            kv_receiver=Mock(),
            host_kv_stage=stage,
        )

        self.assertFalse(queue.restore_host_fallback(entry))
        self.assertFalse(entry.has_device_kv)
        queue._host_fallback_full_allocator.assert_not_called()

        queue._allocatable_token_budgets.return_value = 8
        controller = queue.tree_cache.cache_controller
        controller._move_op_indices.return_value = (host, full, [])
        event = controller.l2_transfer_engine.submit_host_to_device.return_value.finish_event
        event.query.side_effect = [False, True]
        self.assertFalse(queue.restore_host_fallback(entry))
        self.assertTrue(entry.has_device_kv)
        queue.host_fallback_pool.free.assert_not_called()
        queue.req_to_token_pool.write.assert_called_once_with(
            (2, slice(0, 7)), full[:7]
        )
        queue.token_to_kv_pool_allocator.set_full_to_swa_mapping.assert_called_once_with(
            full[4:7], swa[:3]
        )

        self.assertTrue(queue.restore_host_fallback(entry))
        self.assertIsNone(entry.host_kv_stage)
        queue._host_fallback_full_allocator.return_value.alloc.assert_called_once_with(
            8
        )
        queue.host_fallback_pool.free.assert_called_once_with(host)

    def test_host_mirrors_follow_wire_order_and_page_stride(self):
        def mirror(device_ptr, host_ptr, stride):
            host = MagicMock(nbytes=4 * stride)
            host[0].nbytes = stride
            host.is_contiguous.return_value = True
            host.data_ptr.return_value = host_ptr
            return SimpleNamespace(
                device_buffers=[Mock(data_ptr=Mock(return_value=device_ptr))],
                data_refs=[host],
                item_bytes=stride,
                layout="layer_first",
                pin_memory=True,
            )

        pools = {
            PoolName.KV: mirror(11, 101, 8),
            PoolName.DEEPSEEK_V4_C2_INDEXER: mirror(22, 102, 16),
        }
        cache = SimpleNamespace(
            host_pool_group=SimpleNamespace(get_pool=pools.__getitem__),
            sidecar_pool_specs=[
                SimpleNamespace(
                    pool_name=PoolName.DEEPSEEK_V4_C2_INDEXER,
                    indices_from_pool=PoolName.KV,
                )
            ],
        )
        self.assertEqual(
            v41_host_wire_buffers(cache, [22, 11], [16, 8]),
            ([102, 101], [64, 32]),
        )
        with self.assertRaises(ValueError):
            v41_host_wire_buffers(cache, [22, 11], [8, 8])


class TestMooncakeHostDestination(unittest.TestCase):
    def test_per_request_flag_and_legacy_default(self):
        msg = [
            b"1",
            b"decode",
            b"9000",
            b"session",
            np.array([17], dtype=np.int32).tobytes(),
            b"2",
            b"",
            b"1",
            b"0",
            b"",
            b"",
        ]
        self.assertFalse(TransferInfo.from_zmq(msg).host_destination)
        transfer = TransferInfo.from_zmq(msg + [b"host"])
        self.assertTrue(transfer.host_destination)
        self.assertEqual(transfer.dst_kv_indices.tolist(), [17])

    def test_host_registration_keeps_gpu_addresses(self):
        msg = [b"None", b"decode", b"9000", b"session", struct.pack("Q", 100)]
        msg += [b"", b"", b"0", b"1", b"16"] + [b""] * 13
        self.assertEqual(KVArgsRegisterInfo.from_zmq(msg).dst_host_kv_ptrs, [])
        reg = KVArgsRegisterInfo.from_zmq(msg + [struct.pack("Q", 200)])
        self.assertEqual(reg.dst_kv_ptrs, [100])
        self.assertEqual(reg.dst_host_kv_ptrs, [200])

    def test_host_destination_requires_all_peer_capabilities(self):
        receiver = MooncakeKVReceiver.__new__(MooncakeKVReceiver)
        receiver.kv_mgr = SimpleNamespace(
            kv_args=SimpleNamespace(host_kv_data_ptrs=[200])
        )
        receiver.bootstrap_infos = [{"supports_full_kv_host_receive": True}, {}]
        self.assertFalse(receiver.supports_host_destination)
        receiver.bootstrap_infos[1]["supports_full_kv_host_receive"] = True
        self.assertTrue(receiver.supports_host_destination)
