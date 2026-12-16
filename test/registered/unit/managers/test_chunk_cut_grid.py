"""Page-aligned prompt cuts (QSA) and the runtime prefill-schedule knobs. CPU only."""

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
    UpdateRejected,
)
from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def floor(trunc_len, remaining, grid):
    adder = SimpleNamespace(
        chunk_cut_grid=grid, mamba_chunk_grid=1, strict_chunk_grid=False
    )
    return PrefillAdder.floor_chunked_tokens(adder, trunc_len, remaining)


class TestChunkCutGrid(unittest.TestCase):
    def test_cut_lands_on_grid(self):
        self.assertEqual(floor(1023, 5000, 64), 960)
        self.assertEqual(floor(1024, 5000, 64), 1024)

    def test_prompt_end_is_not_floored(self):
        self.assertEqual(floor(1023, 1000, 64), 1023)
        self.assertEqual(floor(1000, 1000, 64), 1000)

    def test_cut_below_one_page_waits(self):
        self.assertEqual(floor(63, 5000, 64), 0)

    def test_grid_one_changes_nothing(self):
        self.assertEqual(floor(1023, 5000, 1), 1023)


class TestScheduleKnobs(unittest.TestCase):
    def controller(self, mixed=True):
        self.scheduler = SimpleNamespace(
            page_size=64,
            chunked_prefill_size=2048,
            is_mixed_chunk=mixed,
            prefill_decode_interval=0,
        )
        return SchedulerInternalStateController(self.scheduler, False)

    def set(self, controller, key, value):
        handler = controller._update_handlers()[key]
        handler.validate(key, value)
        return handler.apply(key, value)

    def test_apply(self):
        c = self.controller()
        self.assertEqual(
            self.set(c, "chunked_prefill_size", 1024), {"chunked_prefill_size": 1024}
        )
        self.assertEqual(self.scheduler.chunked_prefill_size, 1024)
        self.set(c, "chunked_prefill_size", 2048)  # back up to the launch value
        self.assertEqual(self.scheduler.chunked_prefill_size, 2048)
        self.set(c, "enable_mixed_chunk", 0)
        self.assertIs(self.scheduler.is_mixed_chunk, False)
        self.set(c, "enable_mixed_chunk", 1)
        self.assertIs(self.scheduler.is_mixed_chunk, True)
        self.set(c, "prefill_decode_interval", 8)
        self.assertEqual(self.scheduler.prefill_decode_interval, 8)

    def test_reject(self):
        c = self.controller()
        for key, value in (
            ("chunked_prefill_size", 4096),
            ("chunked_prefill_size", 1000),
            ("chunked_prefill_size", 0),
            ("enable_mixed_chunk", 2),
            ("prefill_decode_interval", -1),
        ):
            with self.assertRaises(UpdateRejected, msg=f"{key}={value}"):
                self.set(c, key, value)
        with self.assertRaises(UpdateRejected):
            self.set(self.controller(mixed=False), "enable_mixed_chunk", 1)


if __name__ == "__main__":
    unittest.main()
