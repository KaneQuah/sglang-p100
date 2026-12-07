"""``sgl_kernel`` stand-in for Pascal GPUs.

The real ``sgl_kernel`` wheel is AOT-compiled for sm_75+ (most sources use
cp.async / mma / cutlass), so on Pascal :func:`install_alias` maps the import
name ``sgl_kernel`` (and ``sgl_kernel.*``) to this package.

Names fall in three groups:

* implemented here (Triton or torch), see ``_ops``;
* ``PLACEHOLDERS``: imported at module scope by engine files on the dense
  serving path but only *called* on paths Pascal does not take (FP8, MLA,
  NVFP4 ...). They import fine and raise :class:`PascalUnsupported` if called;
* anything else raises ``AttributeError`` -> ``ImportError``, so upstream's
  ``try: from sgl_kernel import X / except ImportError`` fallbacks keep working.

``SGLANG_PASCAL_SHIM_DISCOVER=1`` turns every unknown name into a logged
placeholder; use it to list what a code path imports.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import logging
import os
import sys
import types

logger = logging.getLogger(__name__)

__version__ = "0.0.0+pascal"


class PascalUnsupported(NotImplementedError):
    pass


class _Unavailable:
    __slots__ = ("_name",)

    def __init__(self, name: str):
        self._name = name

    def __call__(self, *args, **kwargs):
        raise PascalUnsupported(
            f"sgl_kernel.{self._name} has no Pascal (sm_60) implementation; "
            "this code path is not supported by the SGLang Pascal port"
        )

    def __repr__(self):
        return f"<sgl_kernel.{self._name}: unavailable on Pascal>"


from sglang.srt.pascal.sgl_kernel_shim._ops import *  # noqa: E402,F401,F403
from sglang.srt.pascal.sgl_kernel_shim._ops import __all__ as _IMPLEMENTED  # noqa: E402
from sglang.srt.pascal.sgl_kernel_shim._placeholders import (  # noqa: E402
    PLACEHOLDER_MODULES,
    PLACEHOLDERS,
)

_DISCOVER = os.environ.get("SGLANG_PASCAL_SHIM_DISCOVER", "0") == "1"
_discovered: set[str] = set()


def __getattr__(name: str):
    if name.startswith("__"):
        raise AttributeError(name)
    if name in PLACEHOLDERS:
        return _Unavailable(name)
    if _DISCOVER:
        if name not in _discovered:
            _discovered.add(name)
            print(f"[sgl_kernel shim] DISCOVER {__name__}.{name}", file=sys.stderr)
        return _Unavailable(name)
    raise AttributeError(f"sgl_kernel.{name} is not provided by the Pascal shim")


# ---------------------------------------------------------------- aliasing

_SHIM = __name__


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, real: str):
        self.real = real

    def create_module(self, spec):
        return importlib.import_module(self.real)

    def exec_module(self, module):
        pass


class _DynamicLoader(importlib.abc.Loader):
    """Synthesises ``sgl_kernel.<sub>`` whose names resolve like the top level."""

    def create_module(self, spec):
        mod = types.ModuleType(spec.name)
        mod.__path__ = []
        prefix = spec.name[len("sgl_kernel.") :]

        def _getattr(name):
            if name.startswith("__"):
                raise AttributeError(name)
            qual = f"{prefix}.{name}"
            if qual in PLACEHOLDERS:
                return _Unavailable(qual)
            if _DISCOVER:
                if qual not in _discovered:
                    _discovered.add(qual)
                    print(f"[sgl_kernel shim] DISCOVER {spec.name}.{name}", file=sys.stderr)
                return _Unavailable(qual)
            raise AttributeError(f"sgl_kernel.{qual} is not provided by the Pascal shim")

        mod.__getattr__ = _getattr
        return mod

    def exec_module(self, module):
        pass


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "sgl_kernel" and not fullname.startswith("sgl_kernel."):
            return None
        real = _SHIM + fullname[len("sgl_kernel") :]
        try:
            real_spec = importlib.util.find_spec(real)
        except ModuleNotFoundError:
            real_spec = None
        if real_spec is None:
            sub = fullname[len("sgl_kernel.") :]
            if sub in PLACEHOLDER_MODULES or _DISCOVER:
                if _DISCOVER:
                    print(f"[sgl_kernel shim] DISCOVER module {fullname}", file=sys.stderr)
                return importlib.machinery.ModuleSpec(
                    fullname, _DynamicLoader(), is_package=True
                )
            return None
        return importlib.machinery.ModuleSpec(
            fullname,
            _AliasLoader(real),
            is_package=real_spec.submodule_search_locations is not None,
        )


def install_alias() -> None:
    if any(isinstance(f, _AliasFinder) for f in sys.meta_path):
        return
    for mod in [m for m in sys.modules if m == "sgl_kernel" or m.startswith("sgl_kernel.")]:
        del sys.modules[mod]
    sys.meta_path.insert(0, _AliasFinder())
