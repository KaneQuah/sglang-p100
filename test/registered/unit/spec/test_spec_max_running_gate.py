"""SGLANG_SPEC_MAX_RUNNING: draft only while the decode batch is small.

The gate is a two-slot adaptive spec config (steps N for 1..T requests, steps 0
above T). These tests cover the config, the per-batch routing (including the
CUDA-graph padding), that the EMA never moves a gate slot, the controller's
state switching and graph pruning, and the server-args resolution.
"""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.arg_groups.overrides import (
    max_speculative_num_draft_tokens,
    resolution_result,
)
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.environ import envs
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.adaptive_runtime_state import (
    AdaptiveController,
    SpecRuntimeState,
)
from sglang.srt.speculative.adaptive_spec_params import (
    AdaptiveSpeculativeParams,
    gate_config,
    resolve_candidate_steps_from_config,
    write_gate_config,
)
from sglang.srt.speculative.lookup_drafter import LookupDrafter, LookupPolicy
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _state(steps: int) -> SpecRuntimeState:
    return SpecRuntimeState(
        speculative_num_steps=steps,
        speculative_num_draft_tokens=steps + 1,
        draft_attn_backend=None,
        cuda_graph_runner=None,
        target_attn_backend=None,
        target_graph_runner=None,
        draft_extend_attn_backend=None,
        cuda_graph_runner_for_draft_extend=None,
    )


class _FakeWorker:
    def __init__(self, initial_steps: int):
        self.speculative_num_steps = initial_steps
        self.build_calls = []
        self.applied = []

    def build_adaptive_runtime_state(
        self, speculative_num_steps, speculative_num_draft_tokens, cuda_graph_bs=None
    ):
        self.build_calls.append(
            (speculative_num_steps, speculative_num_draft_tokens, cuda_graph_bs)
        )
        return _state(speculative_num_steps)

    def apply_runtime_state(self, state):
        if state.speculative_num_steps != self.speculative_num_steps:
            self.applied.append(state.speculative_num_steps)
        self.speculative_num_steps = state.speculative_num_steps


class TestGateConfig(CustomTestCase):
    def test_two_fixed_slots(self):
        self.assertEqual(
            gate_config(4, 1),
            {"1": {"candidate_steps": [1]}, "5": {"candidate_steps": [0]}},
        )

    def test_rejects_bad_values(self):
        with self.assertRaises(ValueError):
            gate_config(0, 1)
        with self.assertRaises(ValueError):
            gate_config(4, 0)

    def test_written_file_round_trips(self):
        path = write_gate_config(4, 1)
        with open(path) as f:
            self.assertEqual(json.load(f), gate_config(4, 1))
        self.assertEqual(resolve_candidate_steps_from_config(path), [0, 1])
        self.assertEqual(
            resolve_candidate_steps_from_config(write_gate_config(2, 3)), [0, 3]
        )
        # Rewriting the same gate is idempotent (same path, same content).
        self.assertEqual(write_gate_config(4, 1), path)


class TestGateRouting(CustomTestCase):
    def _params(self, threshold, steps=1, graph_bs=None):
        p = AdaptiveSpeculativeParams(
            initial_steps=steps, cfg_path=write_gate_config(threshold, steps)
        )
        p.set_cuda_graph_bs(graph_bs)
        return p

    def test_threshold_without_graphs(self):
        p = self._params(4)
        self.assertEqual(
            [p.get_steps_for_batch(bs) for bs in range(1, 11)],
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
        )

    def test_threshold_with_dense_graphs(self):
        # The fork's MTP server (--max-running-requests 8) captures bs 1..8.
        p = self._params(4, graph_bs=list(range(1, 9)))
        self.assertEqual(
            [p.get_steps_for_batch(bs) for bs in range(1, 9)],
            [1, 1, 1, 1, 0, 0, 0, 0],
        )

    def test_padding_moves_the_switch_down(self):
        # bs 5 pads to the bs-8 graph, which is above 5: no drafts from bs 5,
        # i.e. the switch sits above the largest captured size <= threshold (4).
        p = self._params(5, graph_bs=[1, 2, 4, 8, 12, 16])
        self.assertEqual(
            [p.get_steps_for_batch(bs) for bs in range(1, 9)],
            [1, 1, 1, 1, 0, 0, 0, 0],
        )

    def test_threshold_above_graphs_always_drafts(self):
        p = self._params(16, graph_bs=list(range(1, 9)))
        self.assertEqual({p.get_steps_for_batch(bs) for bs in range(1, 9)}, {1})

    def test_multi_step_draft(self):
        p = self._params(2, steps=3)
        self.assertEqual([p.get_steps_for_batch(bs) for bs in (1, 2, 3)], [3, 3, 0])

    def test_ema_never_moves_a_gate_slot(self):
        p = self._params(4)
        for _ in range(200):
            # Reject everything at small batches, accept everything at large:
            # the opposite of what the gate decides. Neither slot may move.
            self.assertIsNone(p.on_verify_complete([0, 0], batch_size=2))
            self.assertIsNone(p.on_verify_complete([1] * 8, batch_size=8))
        self.assertEqual(p.get_steps_for_batch(2), 1)
        self.assertEqual(p.get_steps_for_batch(8), 0)


class TestGateController(CustomTestCase):
    def _controller(self, threshold, graph_bs):
        worker = _FakeWorker(initial_steps=1)
        ctl = AdaptiveController(
            worker,
            AdaptiveSpeculativeParams(1, cfg_path=write_gate_config(threshold, 1)),
        )
        # The worker registers its startup (steps=1) state, as EAGLEWorkerV2 does.
        ctl.register(_state(1))
        ctl.init_states(cuda_graph_bs=graph_bs)
        return worker, ctl

    def test_only_the_plain_state_is_built_with_pruned_graphs(self):
        worker, _ = self._controller(4, list(range(1, 9)))
        # steps=0 graphs only for the batch sizes that route to steps=0.
        self.assertEqual(worker.build_calls, [(0, 1, [5, 6, 7, 8])])
        self.assertEqual(worker.speculative_num_steps, 1)

    def test_no_plain_graphs_when_threshold_covers_all(self):
        worker, _ = self._controller(8, list(range(1, 9)))
        # Empty list: the worker disables capture for that state (never used).
        self.assertEqual(worker.build_calls, [(0, 1, [])])

    def test_switches_follow_batch_size(self):
        worker, ctl = self._controller(4, list(range(1, 9)))
        trace = [1, 2, 4, 5, 8, 8, 3, 1, 6, 4]
        seen = []
        for bs in trace:
            ctl.activate_step_by_batch(bs)
            seen.append(worker.speculative_num_steps)
            # verify feedback never changes the gate's decision
            ctl.on_verify_complete([0] * bs, batch_size=bs)
            self.assertEqual(worker.speculative_num_steps, seen[-1])
        self.assertEqual(seen, [1, 1, 1, 0, 0, 0, 1, 1, 0, 1])
        # A swap only when the decision changes.
        self.assertEqual(worker.applied, [0, 1, 0, 1])


def _lookup_width(width):
    return mock.patch.dict(os.environ, {"SGLANG_SPEC_LOOKUP_WIDTH": str(width)})


class TestGateWithLookup(CustomTestCase):
    def _controller(self, threshold, graph_bs=tuple(range(1, 9))):
        with _lookup_width(8):
            worker = _FakeWorker(initial_steps=7)
            ctl = AdaptiveController(worker, LookupPolicy(threshold))
        ctl.register(_state(7))
        ctl.init_states(cuda_graph_bs=list(graph_bs))
        return worker, ctl

    def test_gate_off_is_unchanged(self):
        worker, ctl = self._controller(0)
        bs = list(range(1, 9))
        self.assertEqual(worker.build_calls, [(1, 2, bs), (3, 4, bs)])
        self.assertFalse(any(ctl.params.gated(b) for b in range(1, 20)))

    def test_states_and_graph_sizes(self):
        worker, ctl = self._controller(4)
        self.assertEqual(
            worker.build_calls,
            [(0, 1, [5, 6, 7, 8]), (1, 2, [1, 2, 3, 4]), (3, 4, [1, 2, 3, 4])],
        )
        self.assertEqual([ctl.params.get_steps_for_batch(b) for b in (4, 5)], [1, 0])

    def test_same_threshold_as_the_gate_without_lookup(self):
        for graphs in ([1, 2, 4, 8, 12, 16], list(range(1, 9)), None):
            for t in (1, 4, 5, 16):
                lookup = LookupPolicy(t)
                plain = AdaptiveSpeculativeParams(1, cfg_path=write_gate_config(t, 1))
                lookup.set_cuda_graph_bs(graphs)
                plain.set_cuda_graph_bs(graphs)
                for b in range(1, 21):
                    self.assertEqual(
                        lookup.gated(b), plain.get_steps_for_batch(b) == 0, (graphs, t, b)
                    )

    def test_crossing_keeps_the_matches(self):
        with _lookup_width(8):
            d = LookupDrafter(4, 64, 8, "cpu")
            batch = SimpleNamespace(reqs=[SimpleNamespace(rid="a")])
            d.match = {"a": 12}
            self.assertEqual(d.choose(batch), 8)
            self.assertEqual(d.choose(batch, gated=True), 1)
            self.assertEqual(d.choose(batch), 8)
            self.assertEqual(d.count, {1: 1, 2: 0, 4: 0, 8: 2})


class TestGateServerArgs(CustomTestCase):
    def _args(self, **kw):
        args = ServerArgs(model_path="dummy")
        args.speculative_algorithm = "EAGLE"
        for k, v in kw.items():
            setattr(args, k, v)
        args.device = "cuda"
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["LlamaForCausalLM"],
                get_text_config=lambda: SimpleNamespace(),
            )
        )
        return args

    def test_env_turns_adaptive_on(self):
        args = self._args(
            speculative_num_steps=1,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=2,
        )
        with envs.SGLANG_SPEC_MAX_RUNNING.override(4):
            handle_speculative_decoding(args)
        self.assertTrue(resolution_result(args, "speculative_adaptive"))
        self.assertEqual(resolution_result(args, "speculative_num_steps"), 1)
        self.assertEqual(resolution_result(args, "speculative_num_draft_tokens"), 2)
        self.assertEqual(max_speculative_num_draft_tokens(args), 2)
        path = resolution_result(args, "speculative_adaptive_config")
        with open(path) as f:
            self.assertEqual(json.load(f), gate_config(4, 1))

    def test_env_with_two_draft_steps_sizes_buffers_for_three_tokens(self):
        args = self._args(
            speculative_num_steps=2,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=3,
        )
        with envs.SGLANG_SPEC_MAX_RUNNING.override(6):
            handle_speculative_decoding(args)
        self.assertEqual(resolution_result(args, "speculative_num_steps"), 2)
        self.assertEqual(max_speculative_num_draft_tokens(args), 3)

    def test_explicit_config_wins_over_env(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"1": {"candidate_steps": [1, 3]}}, f)
            f.flush()
            args = self._args(
                speculative_num_steps=1,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=2,
                speculative_adaptive=True,
                speculative_adaptive_config=f.name,
            )
            with envs.SGLANG_SPEC_MAX_RUNNING.override(4):
                handle_speculative_decoding(args)
            self.assertEqual(
                resolution_result(args, "speculative_adaptive_config"), f.name
            )
            self.assertEqual(max_speculative_num_draft_tokens(args), 4)

    def test_lookup_drafting_applies_the_gate_itself(self):
        args = self._args(
            speculative_num_steps=7,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=8,
        )
        with envs.SGLANG_SPEC_MAX_RUNNING.override(4), _lookup_width(8):
            handle_speculative_decoding(args)
        # LookupPolicy gates; adaptive speculation would be refused next to it
        self.assertFalse(resolution_result(args, "speculative_adaptive"))
        self.assertEqual(resolution_result(args, "speculative_num_steps"), 7)

    def test_env_off_leaves_adaptive_off(self):
        args = self._args(
            speculative_num_steps=1,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=2,
        )
        with envs.SGLANG_SPEC_MAX_RUNNING.override(0):
            handle_speculative_decoding(args)
        self.assertFalse(resolution_result(args, "speculative_adaptive"))

    def test_env_with_unsupported_topk_falls_back_to_static(self):
        args = self._args(
            speculative_num_steps=1,
            speculative_eagle_topk=4,
            speculative_num_draft_tokens=4,
            page_size=1,
        )
        with envs.SGLANG_SPEC_MAX_RUNNING.override(4):
            handle_speculative_decoding(args)
        self.assertFalse(resolution_result(args, "speculative_adaptive"))

    def test_env_ignored_without_speculation(self):
        args = ServerArgs(model_path="dummy")
        with envs.SGLANG_SPEC_MAX_RUNNING.override(4):
            handle_speculative_decoding(args)
        self.assertFalse(resolution_result(args, "speculative_adaptive"))


if __name__ == "__main__":
    unittest.main()
