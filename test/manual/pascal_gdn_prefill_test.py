"""Pascal GDN prompt kernels vs fp64, and their time. Needs the GPU."""
import importlib.util, pathlib, time, torch
sp = importlib.util.spec_from_file_location("step", pathlib.Path(__file__).with_name("pascal_gdn_step_test.py"))
R = importlib.util.module_from_spec(sp); sp.loader.exec_module(R)
from sglang.srt.pascal.gdn_step import gdn_prefill  # noqa: E402

R.H, R.HV = 16, 32
R.QKV = 2 * 16 * 128 + 32 * 128
dev = "cuda"


def kw(d, x, conv, ssm, cu, slots, **k):
    return gdn_prefill(x, d["ba"], conv, d["convw16"].float(), d["A_log"], d["dt_bias"], ssm, cu, slots,
                       d["normw"].float(), H=16, HV=32, eps=R.EPS, scale=R.SCALE, **k)


i32 = lambda *v: torch.tensor(v, dtype=torch.int32, device=dev)  # noqa: E731
for dtype in (torch.float32, torch.float16):
    d = R.make(1, 137)
    ref, st, win = R.ref64(d, 1, 137)
    s = int(d["slots"][0])
    conv, ssm = d["conv"].clone(), d["ssm"].clone()
    out = kw(d, d["qkvz"].to(dtype), conv, ssm, i32(0, 137), d["slots"], snap=i32(128), snap_slot=i32(0))
    rel = lambda a, b: float((a.double() - b).norm() / b.norm())  # noqa: E731
    print(dtype, "out", rel(out, ref), "state", rel(ssm[s], st[0, -1]), "snap", rel(ssm[0], st[0, 127]),
          "conv", rel(conv[s], win[0, -1]))
    others = [i for i in range(12) if i not in (0, s)]
    assert torch.equal(ssm[others], d["ssm"][others])
    # three prompts of 1, 100 and 36 tokens in one batch = each alone
    slots, cu = i32(3, 4, 5), [0, 1, 101, 137]
    c1, s1 = d["conv"].clone(), d["ssm"].clone()
    o1 = kw(d, d["qkvz"].to(dtype), c1, s1, i32(*cu), slots)
    c2, s2 = d["conv"].clone(), d["ssm"].clone()
    ba, o2 = d["ba"], []
    for n in range(3):
        a, b = cu[n], cu[n + 1]
        o2.append(kw({**d, "ba": ba[a:b]}, d["qkvz"][a:b].to(dtype), c2, s2, i32(0, b - a), slots[n:n + 1]))
    assert torch.equal(o1, torch.cat(o2)) and torch.equal(c1, c2) and torch.equal(s1, s2)
d = R.make(1, 1024)
x = d["qkvz"].float()
d["A_log"] -= 6
for _ in range(3):
    kw(d, x, d["conv"], d["ssm"], i32(0, 1024), d["slots"])
torch.cuda.synchronize(); t = time.time()
for _ in range(50):
    kw(d, x, d["conv"], d["ssm"], i32(0, 1024), d["slots"])
torch.cuda.synchronize(); print("1024 tokens: %.2f ms" % ((time.time() - t) * 20))
from torch.profiler import profile, ProfilerActivity  # noqa: E402
with profile(activities=[ProfilerActivity.CUDA]) as p:
    kw(d, x, d["conv"], d["ssm"], i32(0, 1024), d["slots"]); torch.cuda.synchronize()
for e in sorted(p.events(), key=lambda e: e.time_range.start):
    print("%8.0f us %s" % (e.device_time, e.name[:70]))
print("gdn prompt ok")
