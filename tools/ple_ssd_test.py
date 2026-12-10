"""PLE n-gram table on SSD: SsdRowGather vs direct indexing, eager and in a captured CUDA graph,
on the real BF16 table (memory-mapped). Also times a cold and a warm decode-sized gather."""
import sys
import time

import numpy as np
import torch
from gguf import GGUFReader

from sglang.srt.pascal.ple_ssd import SsdRowGather

path = sys.argv[1]
t = GGUFReader(path).tensors[0]
data = t.data  # memmap
tab = torch.from_numpy(np.asarray(data).view(np.uint8).reshape(data.shape[0], -1))
rows = tab.shape[0]
start, end = rows // 2, rows  # rank 1's shard
shard = tab[start:end]
dev = torch.device("cuda:0")
g = SsdRowGather(shard, start, dev)
worst = 0
for n in (16, 128, 4096, 65536):
    ids = torch.randint(0, rows, (n,), device=dev)
    out, loc = g(ids)
    torch.cuda.synchronize()
    ref = torch.zeros((n, tab.shape[1]), dtype=torch.uint8)
    ic = ids.cpu()
    m = ic >= start
    ref[m] = tab[ic[m]]
    bad = (out.cpu() != ref).any(dim=1).sum().item()
    worst = max(worst, bad)
    print(f"eager n={n}: mismatched rows {bad}, local ids ok {bool((loc.cpu() == torch.arange(n)).all())}")
# graph capture: ids buffer updated between replays
n = 256
ids = torch.randint(0, rows, (n,), device=dev)
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    g(ids)
torch.cuda.current_stream().wait_stream(s)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    gout, _ = g(ids)
for rep in range(3):
    ids.copy_(torch.randint(0, rows, (n,), device=dev))
    graph.replay()
    torch.cuda.synchronize()
    ic = ids.cpu(); m = ic >= start
    ref = torch.zeros((n, tab.shape[1]), dtype=torch.uint8); ref[m] = tab[ic[m]]
    bad = (gout.cpu() != ref).any(dim=1).sum().item()
    worst = max(worst, bad)
    print(f"graph replay {rep}: mismatched rows {bad}")
# timing: decode-sized gathers (8 streams x 2 tokens x 16 heads = 256 rows)
for label in ("cold-ish", "warm"):
    ids = torch.randint(0, rows, (256,), device=dev) if label == "cold-ish" else ids
    torch.cuda.synchronize(); a = time.perf_counter()
    for _ in range(20):
        if label == "cold-ish":
            ids = torch.randint(0, rows, (256,), device=dev)
        g(ids)
    torch.cuda.synchronize()
    print(f"{label} 256-row gather: {(time.perf_counter() - a) / 20 * 1e3:.2f} ms")
print("OK" if worst == 0 else "BAD")
