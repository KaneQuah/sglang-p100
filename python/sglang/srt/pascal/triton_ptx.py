"""Make Triton's PTX assemble for Pascal (sm_60/sm_61).

Triton 3.x still lowers to sm_60, but a few PTX features it emits by default
need sm_70 and make ptxas abort:

* cache-eviction hints on ld/st (``.L1::evict_last`` ...), emitted for every
  ``eviction_policy=`` argument; on Pascal they are dropped (they are hints).
* memory-ordering qualifiers on atomics (``atom.global.gpu.acq_rel.add``; every
  ``tl.atomic_*`` defaults to ``acq_rel``) and ``ld.acquire`` / ``st.release`` /
  ``fence.*``. sm_60 has scoped atomics but no ``.sem``; we lower them to the
  relaxed instruction bracketed by ``membar`` at the same scope, which is the
  pre-Volta way to get acquire/release ordering.

fp16/bf16 atomics (``atom.add.noftz.f16``) have no sm_60 instruction; those are
left alone so ptxas fails loudly instead of computing something else.

The rewrite is installed through ``triton.knobs.runtime.add_stages_inspection_hook``,
whose key is folded into Triton's cache key, so cubins built with and without
the rewrite never collide.
"""

from __future__ import annotations

import re

_REWRITE_VERSION = "sglang-pascal-ptx-1"

_EVICT_RE = re.compile(
    r"\.L1::(?:evict_last|evict_first|evict_normal|evict_unchanged|no_allocate)"
    r"|\.L2::(?:evict_last|evict_first|evict_normal|64B|128B|256B)"
)
_SEM_RE = re.compile(r"\.(acq_rel|acquire|release|relaxed)\b")
_SCOPE_RE = re.compile(r"\.(cta|gpu|sys)\b")
_LEAD_RE = re.compile(r"^(\s*)(@!?%\w+\s+)?")
_FENCE_RE = re.compile(r"^(\s*)fence\.(?:acq_rel|sc)\.(cta|gpu|sys)\s*;")

_MEMBAR = {"cta": "membar.cta;", "gpu": "membar.gl;", "sys": "membar.sys;"}


def _rewrite_line(line: str) -> list[str]:
    if ".L2::cache_hint" in line:
        # The cache_hint form carries an extra policy operand; Triton does not
        # emit it for sm_60 today. Fail loudly rather than guess the operand.
        raise RuntimeError(f"sglang-pascal: unsupported PTX for sm_60: {line.strip()}")

    line = _EVICT_RE.sub("", line)

    m = _FENCE_RE.match(line)
    if m:
        return [m.group(1) + _MEMBAR[m.group(2)]]

    body = _LEAD_RE.sub("", line, count=1)
    op = body.split(None, 1)[0] if body.strip() else ""
    if not (op.startswith(("atom.", "red.", "ld.", "st."))):
        return [line]
    sem = _SEM_RE.search(op)
    if not sem:
        return [line]

    sem = sem.group(1)
    scope_m = _SCOPE_RE.search(op)
    scope = scope_m.group(1) if scope_m else "gpu"
    indent = _LEAD_RE.match(line).group(1)
    new_op = _SEM_RE.sub("", op, count=1)
    if op.startswith(("ld.", "st.")):
        # ld.acquire.gpu.global.b32 -> ld.volatile.global.b32 (+ membar)
        new_op = _SCOPE_RE.sub("", new_op, count=1)
        if ".volatile" not in new_op:
            new_op = new_op.replace(".", ".volatile.", 1)
    out = []
    if sem in ("acq_rel", "release"):
        out.append(indent + _MEMBAR[scope])
    out.append(line.replace(op, new_op, 1))
    if sem in ("acq_rel", "acquire"):
        out.append(indent + _MEMBAR[scope])
    return out


def rewrite_ptx(ptx: str) -> str:
    """Return ``ptx`` with sm_70-only constructs lowered to sm_60 equivalents."""
    out: list[str] = []
    for line in ptx.splitlines():
        out.extend(_rewrite_line(line))
    return "\n".join(out) + ("\n" if ptx.endswith("\n") else "")


def _make_hook(previous):
    def hook(*args):
        if not args:
            key, digest = previous() if previous is not None else ("", "")
            return key + _REWRITE_VERSION, digest + _REWRITE_VERSION
        if previous is not None:
            previous(*args)
        _backend, stages, _options, _language, capability = args
        if capability >= 70 or "ptx" not in stages:
            return
        make_ptx = stages["ptx"]

        def ptx_stage(src, metadata):
            return rewrite_ptx(make_ptx(src, metadata))

        stages["ptx"] = ptx_stage

    hook._sglang_pascal = True
    return hook


def install() -> None:
    """Chain the PTX rewrite into Triton's stage hook (idempotent)."""
    from triton import knobs

    current = knobs.runtime.add_stages_inspection_hook
    if getattr(current, "_sglang_pascal", False):
        return
    knobs.runtime.add_stages_inspection_hook = _make_hook(current)
