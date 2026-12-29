"""Two cards that run out of memory at once must not wait for each other for ever.

The real `run_layers` and `HostExchange` run for two ranks, one thread each, on CPU tensors. The
streams of the exchange are threads that run their queue in order, so its ring and counters behave as
on the cards. A short card is one where every torch call first waits until all work queued on it is
done, as torch's allocator does before it gives cached memory back.
"""

import contextlib
import ctypes
import mmap
import queue
import threading
import types
import unittest
from unittest import mock

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.environ import envs
from sglang.srt.pascal import host_exchange, prefill_overlap
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

ROWS, HIDDEN, STREAMS = 3072, 2048, 4
STUCK_S = 5.0


class _Stuck(Exception):
    pass


def _wait(event: threading.Event, stop: threading.Event):
    if not event.wait(STUCK_S) or stop.is_set():
        stop.set()  # let the queues run out
        raise _Stuck


class _Stream:
    def __init__(self, stop: threading.Event):
        self.cuda_stream = self
        self._stop, self._jobs = stop, queue.SimpleQueue()
        self.in_use = []  # tensors whose memory queued copies still read or write
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while (job := self._jobs.get()) is not None:
            job()

    def put(self, job):
        self._jobs.put(job)

    def record_event(self) -> threading.Event:
        done = threading.Event()
        self.put(done.set)
        return done

    def synchronize(self):
        _wait(self.record_event(), self._stop)

    def wait_stream(self, other):
        pass  # the main stream's work is done when its call returns

    def wait_value(self, address, value):
        word = ctypes.c_uint32.from_address(address)
        while word.value < value and not self._stop.wait(1e-4):
            pass


class _MainStream:
    in_use = mock.Mock()

    def __init__(self, stop: threading.Event):
        self._stop = stop

    def wait_event(self, event: threading.Event):
        _wait(event, self._stop)

    def wait_stream(self, other):
        pass


class _Driver:
    def cuStreamWaitValue32_v2(self, stream, address, value, flags):
        stream.put(lambda: stream.wait_value(address, value))
        return 0

    def cuStreamWriteValue32_v2(self, stream, address, value, flags):
        word = ctypes.c_uint32.from_address(address)
        stream.put(lambda: setattr(word, "value", value))
        return 0

    def cuMemcpyDtoHAsync_v2(self, target, source, size, stream):
        stream.put(lambda: ctypes.memmove(target, source, size))
        return 0

    cuMemcpyHtoDAsync_v2 = cuMemcpyDtoHAsync_v2


class _ShortOfMemory(TorchDispatchMode):
    def __init__(self, streams):
        super().__init__()
        self._streams = streams

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if not func.is_view:
            for stream in self._streams:
                stream.synchronize()
        return func(*args, **(kwargs or {}))


def _small(x: torch.Tensor) -> torch.Tensor:
    return x.remainder(61)  # whole numbers fp16 holds exactly


class _Connection:
    def mix(self, streams):
        parts = streams.view(-1, STREAMS, HIDDEN)
        return _small(parts[:, 0] + 2 * parts[:, 1] + 3 * parts[:, 3]), streams

    def combine(self, output, streams):
        return _small(streams + output.repeat(1, STREAMS))


def _attention(x, share):
    return _small(x + share * x.flip(0))


class _Model:
    """Three layers; a rank's share of a block's output differs from the peer's."""

    def __init__(self, shares):
        def attention(*, hidden_states, positions, forward_batch):
            return sum(_attention(hidden_states, s) for s in shares)

        def experts(x, forward_batch, defer_finalize):
            return sum(_small(x * s) for s in shares)

        self.start_layer, self.end_layer = 0, 3
        self.layers = [
            types.SimpleNamespace(
                ple=mock.Mock() if i == 1 else None,
                add_ple=lambda x, **_: _small(x + x.flip(0)),
                is_linear_attention=False,
                attn_hyper_connection=_Connection(),
                mlp_hyper_connection=_Connection(),
                self_attention=attention,
                mlp=experts,
                _widen_streams=lambda x: x.repeat(1, STREAMS),
            )
            for i in range(3)
        ]


def _on_one_card(x: torch.Tensor) -> torch.Tensor:
    model, connection = _Model((1, 2)), _Connection()
    streams = x.repeat(1, STREAMS)
    for layer in model.layers:
        if layer.ple is not None:
            streams = layer.add_ple(streams)
        mixed, residual = connection.mix(streams)
        output = layer.self_attention(hidden_states=mixed, positions=None, forward_batch=None)
        streams = connection.combine(output, residual)
        mixed, residual = connection.mix(streams)
        streams = connection.combine(layer.mlp(mixed, None, False), residual)
    return streams


def _run_layers(x: torch.Tensor, rank: int) -> torch.Tensor:
    return prefill_overlap.run_layers(
        model=_Model((rank + 1,)),
        hidden_states=x,
        positions=None,
        forward_batch=None,
        ple_batch=None,
    )


def _on_two_cards(x: torch.Tensor, *, short: tuple[bool, bool], work=_run_layers) -> list:
    """What each rank's `work` returns or raises."""
    blocks = host_exchange._COUNTERS + host_exchange._BLOCKS * host_exchange._BLOCK_BYTES
    shared, stop, here = mmap.mmap(-1, 2 * blocks), threading.Event(), threading.local()
    group = lambda rank: types.SimpleNamespace(rank_in_group=rank)
    main_stream = _MainStream(stop)

    def stream(device=None):
        here.streams.append(s := _Stream(stop))
        return s

    def rank_main(rank):
        here.rank, here.streams = rank, []
        try:
            here.exchange = host_exchange.HostExchange(
                group=None, rank=rank, device=torch.device("cpu")
            )
            with _ShortOfMemory(here.streams) if short[rank] else contextlib.nullcontext():
                results[rank] = work(x, rank)
        except BaseException as e:
            results[rank] = e
        finally:
            for s in here.streams:
                s.put(None)

    results = [None, None]
    host_ar = host_exchange.pascal_host_ar
    register = types.SimpleNamespace(register=lambda address, nbytes: address)
    with (
        mock.patch.object(host_ar, "_map_shared", lambda **_: shared),
        mock.patch.object(host_ar, "_module", lambda: register),
        mock.patch.object(host_exchange, "_cuda", _Driver),
        mock.patch.object(prefill_overlap, "get_host_exchange", lambda _: here.exchange),
        mock.patch.object(host_exchange, "get_host_exchange", lambda _: here.exchange),
        mock.patch.object(
            prefill_overlap,
            "get_parallel",
            lambda: types.SimpleNamespace(tp_group=group(here.rank)),
        ),
        mock.patch.object(torch.cuda, "Stream", stream),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False),
        mock.patch.object(torch.cuda, "device", lambda _: contextlib.nullcontext()),
        mock.patch.object(torch.cuda, "stream", lambda _: contextlib.nullcontext()),
        mock.patch.object(torch.cuda, "current_stream", lambda: main_stream),
        mock.patch.object(torch.Tensor, "record_stream", lambda self, s: s.in_use.append(self)),
    ):
        ranks = [threading.Thread(target=rank_main, args=(r,), daemon=True) for r in (0, 1)]
        [t.start() for t in ranks]
        [t.join(12 * STUCK_S) for t in ranks]
        stop.set()
    return results


class TestPrefillOverlapExchange(CustomTestCase):
    def test_short_cards_finish_with_the_right_values(self):
        x = torch.randint(0, 61, (ROWS, HIDDEN)).to(torch.float16)
        expected = _on_one_card(x)
        for short in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(short=short):
                for result in _on_two_cards(x, short=short):
                    self.assertIsInstance(result, torch.Tensor, repr(result))
                    self.assertTrue(torch.equal(result, expected))

    def test_sums_over_the_cards(self):
        x = torch.randint(0, 61, (ROWS, HIDDEN)).to(torch.float16)

        def work(x, rank):
            group, outputs = types.SimpleNamespace(world_size=2), []
            for step in range(4):  # more than the ring holds
                own = _small(x + step) * (rank + 1)
                outputs.append(host_exchange.sum_over_cards(own, group))
            return outputs

        with envs.SGLANG_PASCAL_PREFILL_OVERLAP.override(True):
            for short in ((False, False), (True, True)):
                with self.subTest(short=short):
                    for result in _on_two_cards(x, short=short, work=work):
                        self.assertIsInstance(result, list, repr(result))
                        for step, output in enumerate(result):
                            self.assertTrue(torch.equal(output, 3 * _small(x + step)))


if __name__ == "__main__":
    unittest.main()
