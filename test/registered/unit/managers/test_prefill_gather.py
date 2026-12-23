"""SGLANG_PREFILL_GATHER_MS: prompts sent a few milliseconds apart are taken in by one poll."""

import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import zmq

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components import request_receiver as rr
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestPrefillGather(unittest.TestCase):
    def _pull(self, gather_ms, delays, chunk=4096):
        """Requests of 100 tokens sent after each delay (s); how many the first poll returns."""
        ctx = zmq.Context()
        recv, send = ctx.socket(zmq.PULL), ctx.socket(zmq.PUSH)
        port = recv.bind_to_random_port("tcp://127.0.0.1")
        send.connect(f"tcp://127.0.0.1:{port}")
        receiver = SimpleNamespace(
            recv_from_tokenizer=recv, rust_server_mode=False, recv_limit_reached=lambda n: False
        )
        receiver._gather_more = lambda reqs: rr.SchedulerRequestReceiver._gather_more(receiver, reqs)
        parallel = SimpleNamespace(pp_rank=0, attn_tp_rank=0, attn_cp_rank=0)

        def sender():
            for d in delays:
                time.sleep(d)
                send.send(b"x")

        thread = threading.Thread(target=sender)
        with (
            patch.object(rr, "get_parallel", lambda: parallel),
            patch.object(rr, "get_schedule", lambda: SimpleNamespace(chunked_prefill_size=chunk)),
            patch.object(rr, "sock_recv", lambda s, flag: s.recv(flag)),
            patch.object(rr, "tokenized_requests", lambda r: (r,)),
            patch.object(rr, "num_input_tokens", lambda r: 100),
            envs.SGLANG_PREFILL_GATHER_MS.override(gather_ms),
        ):
            thread.start()
            recv.poll(5000)
            got = len(rr.SchedulerRequestReceiver._pull_raw_reqs(receiver))
        thread.join()
        ctx.destroy(linger=0)
        return got

    def test_off_takes_only_what_is_there(self):
        self.assertEqual(self._pull(0, [0, 0.2]), 1)

    def test_gathers_until_quiet(self):
        self.assertEqual(self._pull(200, [0, 0.02, 0.02]), 3)
        self.assertEqual(self._pull(50, [0, 0.5]), 1)

    def test_a_full_chunk_does_not_wait(self):
        self.assertEqual(self._pull(200, [0, 0.05], chunk=100), 1)


if __name__ == "__main__":
    unittest.main()
