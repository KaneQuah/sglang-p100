"""What the joined hyper-connection step (pascal/hc_step.py) hands from one module to the next."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.environ import envs
from sglang.srt.pascal import hc_step
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROWS = 3


class FakeKernel:
    """Writes ones where the kernel would write its results."""

    def __init__(self):
        self.calls = []

    def state(self):
        return 8

    def ones(self):
        return 6

    def dense(self, y, res, inj, *rest):
        self.calls.append((y, res, inj))
        new_res, mixed = rest[6], rest[7]
        new_res.fill_(1)
        mixed.fill_(1)


class TestHcStep(CustomTestCase):
    def setUp(self):
        self.kernel = FakeKernel()
        card = SimpleNamespace(multi_processor_count=56)
        for p in (
            patch.object(hc_step, "_module", return_value=self.kernel),
            patch.object(hc_step, "_combine", None),
            patch.object(hc_step, "_products", None),
            patch.dict(hc_step._STATE, clear=True),
            patch.object(torch.cuda, "get_device_properties", return_value=card),
            patch.object(
                hc_step,
                "hc_combine_inj",
                lambda y, res, inj, hc: torch.full_like(res, 7),
            ),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.y = torch.zeros(ROWS, 2048, dtype=torch.float16)
        self.res = torch.zeros(ROWS, 8192, dtype=torch.float16)
        self.inj = torch.zeros(ROWS, 4)
        self.proj = SimpleNamespace(_pascal_q8r_seg=(torch.zeros(128, 2176), 128))

    def mix(self, x, *linears):
        return hc_step.mix(x, (None,) * 5, 1e-6, hc_step.Consumer(linears=linears))[0]

    def test_the_next_mix_takes_the_combine_along(self):
        x = hc_step.defer_combine(self.y, self.res, self.inj)
        hc_step.flush(before=x)
        self.mix(x)
        y, res, inj = self.kernel.calls[0]
        self.assertTrue(y is self.y and res is self.res and inj is self.inj)
        self.assertTrue(bool((x == 1).all()))
        self.mix(x)  # nothing is owed any more
        self.assertIs(self.kernel.calls[1][1], x)

    def test_a_mix_of_something_else_runs_the_combine_first(self):
        x = hc_step.defer_combine(self.y, self.res, self.inj)
        hc_step.flush(before=x[:])  # another tensor object, e.g. a view
        self.assertTrue(bool((x == 7).all()))
        self.assertIsNone(hc_step._combine)

    def test_rows_and_switch(self):
        self.assertTrue(hc_step.takes(self.res, 4, 2048))
        self.assertFalse(hc_step.takes(torch.cat([self.res] * 2), 4, 2048))
        self.assertFalse(hc_step.takes(self.res, 2, 4096))
        with envs.SGLANG_PASCAL_HC_STEP_ROWS.override(0):
            self.assertIsNone(hc_step.defer_combine(self.y, self.res, self.inj))

    def test_products_go_to_their_reader_once(self):
        other = SimpleNamespace(_pascal_q8r_seg=(torch.zeros(128, 2176), 128))
        mixed = self.mix(self.res, self.proj)
        self.assertIsNone(hc_step.take_products(mixed, (other,)))
        self.assertIsNone(hc_step.take_products(mixed.clone(), (self.proj,)))
        (out,) = hc_step.take_products(mixed.view(-1, 2048), (self.proj,))
        self.assertEqual(out.shape, (ROWS, 128))
        self.assertIsNone(hc_step.take_products(mixed, (self.proj,)))

    def test_products_of_an_older_mix_are_dropped(self):
        old = self.mix(self.res, self.proj)
        self.mix(self.res)
        self.assertIsNone(hc_step.take_products(old, (self.proj,)))


if __name__ == "__main__":
    unittest.main()
