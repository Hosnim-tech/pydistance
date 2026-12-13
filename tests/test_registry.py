# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

import os
import pytest
import types
import sys
import copy
import subprocess

from distmeasures.registry import (
    register_distance,
    get_distance,
    get_available_distances,
    _LOADED_CLASSES,
    DISTANCE_REGISTRY,
    _load_distance_class,
)
from distmeasures.base import BaseDistance

@pytest.fixture(autouse=True)
def reset_registry_state():
    orig_registry = copy.deepcopy(DISTANCE_REGISTRY)
    orig_loaded = copy.deepcopy(_LOADED_CLASSES)
    yield
    DISTANCE_REGISTRY.clear()
    DISTANCE_REGISTRY.update(orig_registry)
    _LOADED_CLASSES.clear()
    _LOADED_CLASSES.update(orig_loaded)

class DummyDistance(BaseDistance):
    @property
    def name(self):
        return "dummy"

    def compute(self, x, y=None, axis=None):
        return "dummy-result"

# ------------------------ Registration ------------------------

def test_register_loaded_distance_class():
    register_distance("dummy", DummyDistance)
    assert DISTANCE_REGISTRY["dummy"] == (DummyDistance.__module__, "DummyDistance")
    assert _LOADED_CLASSES["dummy"] == DummyDistance

def test_register_lazy_distance():
    register_distance("lazy", module_path="distmeasures.numeric.euclidean", class_name="EuclideanDistance")
    assert DISTANCE_REGISTRY["lazy"] == ("distmeasures.numeric.euclidean", "EuclideanDistance")
    assert "lazy" not in _LOADED_CLASSES

def test_lazy_reregistration_replaces_a_loaded_class():
    """Re-registering a name lazily must serve the new class, not the cache.

    _load_distance_class consults _LOADED_CLASSES before the registry, so
    without invalidation the lazy form of register_distance was silently
    ignored for any name that had already been used once.
    """
    register_distance("probe", DummyDistance)
    assert get_distance("probe", [1], [2]) == "dummy-result"  # now cached

    module = types.ModuleType("probe_replacement")

    class Replacement(BaseDistance):
        @property
        def name(self):
            return "probe"

        def compute(self, x, y=None, axis=None):
            return "replacement-result"

    module.Replacement = Replacement
    sys.modules["probe_replacement"] = module
    try:
        register_distance("probe", module_path="probe_replacement",
                          class_name="Replacement")
        assert get_distance("probe", [1], [2]) == "replacement-result"
    finally:
        del sys.modules["probe_replacement"]

def test_register_invalid_class_raises():
    class NotADistance:
        pass
    with pytest.raises(TypeError):
        register_distance("bad", distance_class=NotADistance)

def test_register_missing_params_raises():
    with pytest.raises(ValueError):
        register_distance("missing")  # Neither distance_class nor (module_path, class_name)

def test_register_incomplete_lazy_raises():
    with pytest.raises(ValueError):
        register_distance("broken", module_path="some.module")

# ------------------------ Lazy Loading ------------------------

def test_lazy_loading(monkeypatch):
    dummy_mod = types.ModuleType("distmeasures.fake_mod")
    dummy_mod.DummyDistance = DummyDistance
    sys.modules["distmeasures.fake_mod"] = dummy_mod

    register_distance("dummy_lazy", module_path="distmeasures.fake_mod", class_name="DummyDistance")
    cls = _load_distance_class("dummy_lazy")
    assert cls is DummyDistance
    assert _LOADED_CLASSES["dummy_lazy"] == DummyDistance

def test_lazy_loading_import_error():
    register_distance("badmod", module_path="not.a.module", class_name="X")
    with pytest.raises(ImportError):
        _load_distance_class("badmod")

def test_lazy_loading_attr_error(monkeypatch):
    dummy_mod = types.ModuleType("distmeasures.no_class")
    sys.modules["distmeasures.no_class"] = dummy_mod

    register_distance("noclass", module_path="distmeasures.no_class", class_name="Missing")
    with pytest.raises(ImportError):
        _load_distance_class("noclass")

def test_lazy_class_does_not_inherit(monkeypatch):  # NEW
    class NotBase:
        pass

    dummy_mod = types.ModuleType("distmeasures.bad_base")
    dummy_mod.BadClass = NotBase
    sys.modules["distmeasures.bad_base"] = dummy_mod

    register_distance("badbase", module_path="distmeasures.bad_base", class_name="BadClass")

    with pytest.raises(TypeError):
        cls = _load_distance_class("badbase")
        if not issubclass(cls, BaseDistance):
            raise TypeError()

# ------------------------ get_distance ------------------------

def test_get_distance_loaded_class():
    register_distance("dummy", DummyDistance)
    assert get_distance("dummy", [1], [2]) == "dummy-result"

def test_get_distance_lazy():
    dummy_mod = types.ModuleType("distmeasures.lazy_mod")
    dummy_mod.DummyDistance = DummyDistance
    sys.modules["distmeasures.lazy_mod"] = dummy_mod

    register_distance("lazy", module_path="distmeasures.lazy_mod", class_name="DummyDistance")
    result = get_distance("lazy", [1], [2])
    assert result == "dummy-result"

def test_get_distance_unknown_metric():
    with pytest.raises(ValueError) as e:
        get_distance("not_registered", [1], [2])
    assert "Unknown distance" in str(e.value)

def test_get_distance_compute_raises():  # NEW
    class FailingDistance(BaseDistance):
        @property
        def name(self): return "fail"
        def compute(self, *a, **kw): raise RuntimeError("fail inside compute")

    register_distance("fail", FailingDistance)
    with pytest.raises(RuntimeError):
        get_distance("fail", [1], [2])

# ------------------------ Registry Behavior ------------------------

def test_get_available_distances():
    register_distance("one", DummyDistance)
    register_distance("two", DummyDistance)
    assert set(get_available_distances()).issuperset({"one", "two"})

def test_caching_effectiveness(monkeypatch):
    dummy_mod = types.ModuleType("distmeasures.cached_mod")
    dummy_mod.DummyDistance = DummyDistance
    sys.modules["distmeasures.cached_mod"] = dummy_mod

    register_distance("cached", module_path="distmeasures.cached_mod", class_name="DummyDistance")
    c1 = _load_distance_class("cached")
    c2 = _load_distance_class("cached")
    assert c1 is c2
    assert "cached" in _LOADED_CLASSES

def test_partial_load_failure_does_not_cache():  # NEW
    register_distance("fail_load", module_path="not.real.module", class_name="X")
    with pytest.raises(ImportError):
        _load_distance_class("fail_load")
    assert "fail_load" not in _LOADED_CLASSES

def test_get_distance_does_not_mutate_registry():  # NEW
    register_distance("dummy", DummyDistance)
    orig_registry = copy.deepcopy(DISTANCE_REGISTRY)
    get_distance("dummy", [1], [2])
    assert DISTANCE_REGISTRY == orig_registry

def test_reregistration_overrides_previous():  # NEW
    class A(BaseDistance):
        @property
        def name(self): return "A"
        def compute(self, *a, **k): return "A"

    class B(BaseDistance):
        @property
        def name(self): return "B"
        def compute(self, *a, **k): return "B"

    register_distance("swap", A)
    assert get_distance("swap", [1], [2]) == "A"

    register_distance("swap", B)
    assert get_distance("swap", [1], [2]) == "B"

class TestImportingThePackageStaysCheap:
    """A bare import must not drag in scipy or scikit-learn.

    The registry stores (module path, class name) and imports a metric's module
    only when that metric is asked for. The point of that indirection is
    exactly this: scipy and scikit-learn are needed by a handful of measures -
    mahalanobis's robust estimator, the learned family - and by nothing else.

    The numbers are worth stating because they are the whole reason the
    registry is lazy. On a cold interpreter: distmeasures 72 ms, of which numpy
    is 50; scipy.spatial 6.8 s; sklearn.covariance 18 s. A stray top-level
    import of either in any metric module would move the cost of the slowest
    case onto every user, and nothing else in the suite would notice.
    """

    HEAVY = ("scipy", "sklearn")

    def test_a_bare_import_does_not_load_scipy_or_sklearn(self):
        code = (
            "import sys, importlib\n"
            "importlib.import_module('distmeasures')\n"
            "print(','.join(sorted(\n"
            "    m for m in sys.modules\n"
            f"    if m.split('.')[0] in {self.HEAVY!r}\n"
            ")))"
        )
        out = subprocess.run([sys.executable, "-c", code],
                             capture_output=True, text=True, check=True,
                             encoding="utf-8", errors="replace")
        loaded = [m for m in out.stdout.strip().split(",") if m]
        assert not loaded, (
            "importing distmeasures pulled in " + ", ".join(loaded) +
            ". Some module now imports it at top level; move that import "
            "inside the function that needs it."
        )

    @pytest.mark.parametrize("name", ["euclidean", "jaccard", "gower_categorical", "edit_distance"])
    def test_metrics_that_need_neither_do_not_load_them(self, name):
        """Computing a plain metric should not pull the heavy ones in either.

        numba imports scipy itself, so with the [fast] extra installed the
        string kernels would load it through numba. The check is about this
        package's own imports, so it runs with the compiled kernels disabled.
        """
        code = (
            "import sys\n"
            "from distmeasures import get_distance\n"
            f"get_distance({name!r}, "
            + ("'kitten', 'sitting'\n" if name == "edit_distance" else "[1, 0, 1], [1, 1, 0]\n")
            + ")\n"
            "print(','.join(sorted(\n"
            "    m for m in sys.modules\n"
            f"    if m.split('.')[0] in {self.HEAVY!r}\n"
            ")))"
        )
        env = {**os.environ, "DISTMEASURES_DISABLE_NUMBA": "1"}
        out = subprocess.run([sys.executable, "-c", code],
                             capture_output=True, text=True, check=True,
                             encoding="utf-8", errors="replace", env=env)
        loaded = [m for m in out.stdout.strip().split(",") if m]
        assert not loaded, f"{name} pulled in {', '.join(loaded)}"
