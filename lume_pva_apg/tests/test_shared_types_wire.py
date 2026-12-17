"""Over-the-wire tests for variables that share one type.

Every variable of one structure is served with the same p4p Type (see
:mod:`lume_pva_apg.variables`). What a client is given must not show it: each
channel reports its own value, limits, unit, description, digits and choices,
and a write to one channel leaves the other channels of its type alone.

One server is started for the module. It serves three channels of every scalar
kind -- two inputs that differ in everything a variable can differ in, and an
output that follows the first input -- and an array of every element type as a
waveform and as an image. Everything is read through real clients, pyepics for
Channel Access and p4p for PVAccess, so the expected values below are what a
client saw before types were shared.
"""

from __future__ import annotations

import multiprocessing
import os
import queue
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from multiprocessing.synchronize import Event as mpEvent
from typing import Any

import numpy as np
import pytest

from lume_pva_apg.tests._requires import skip_if_absent
from lume_pva_apg.tests._spawn import wait_until_ready

# Keep all EPICS traffic on the loopback interface. Must be set before p4p,
# pyepics, or the pcaspy server (created in Runner.__init__) initialise.
os.environ.setdefault("EPICS_CA_ADDR_LIST", "127.0.0.1")
os.environ.setdefault("EPICS_CA_AUTO_ADDR_LIST", "NO")
os.environ.setdefault("EPICS_PVA_ADDR_LIST", "127.0.0.1")
os.environ.setdefault("EPICS_PVA_AUTO_ADDR_LIST", "NO")

# Both transports serve here and the CA client is pyepics, so this module needs
# the whole dev set. Guarded so an install missing one of them skips this file
# rather than failing collection, which would take the whole suite with it.
try:
    import epics
    from lume.model import LUMEModel
    from lume.variables import (
        BoolVariable,
        EnumVariable,
        IntVariable,
        NDVariable,
        ScalarVariable,
        StrVariable,
        Variable,
    )
    from p4p import Type
    from p4p.client.thread import Context
    from p4p.nt import NTEnum, NTNDArray, NTScalar

    from lume_pva_apg.runner import Runner
except ImportError as exc:
    skip_if_absent(exc)

# Generous upper bound for any single operation to complete.
OP_TIMEOUT = 10.0

PREFIX = "SHAREDTYPE:"

_MP = multiprocessing.get_context("spawn")

# ---------------------------------------------------------------------------
# The served scalars
# ---------------------------------------------------------------------------
#
# Per kind: the two inputs "a" and "b", the output "out" that follows "a", the
# value a test writes to "a", and what each transport calls the kind. "digits"
# is a float with a configured precision, which has a structure of its own.

SCALARS: dict[str, dict[str, Any]] = {
    "float": {
        "a": {"default": 1.5, "range": (-10.0, 10.0), "unit": "mm"},
        "b": {"default": 42.5, "range": (0.0, 100.0), "unit": "A"},
        "out": {"range": (-20.0, 20.0), "unit": "um"},
        "written": -3.25,
        "ca_type": "double",
    },
    "digits": {
        "a": {"default": 0.125, "range": (-1.0, 1.0), "unit": "V", "precision": 3},
        "b": {"default": 7.5, "range": (0.0, 50.0), "unit": "T", "precision": 1},
        "out": {"range": (-2.0, 2.0), "unit": "kV", "precision": 5},
        "written": 0.5,
        "ca_type": "double",
    },
    "int": {
        "a": {"default": 3, "range": (0, 7), "unit": "counts"},
        "b": {"default": -5, "range": (-100, 100), "unit": "steps"},
        "out": {"range": (0, 70), "unit": "turns"},
        "written": 6,
        "ca_type": "long",
    },
    "bool": {
        "a": {"default": False},
        "b": {"default": True},
        "out": {},
        "written": True,
        "ca_type": "double",
    },
    "str": {
        "a": {"default": "hello"},
        "b": {"default": "world"},
        "out": {},
        "written": "written",
        "ca_type": "char",
    },
    "enum": {
        "a": {"default": "ON", "options": ["OFF", "ON", "STANDBY"]},
        "b": {"default": "CLOSED", "options": ["OPEN", "CLOSED"]},
        "out": {"options": ["OFF", "ON", "STANDBY"]},
        "written": "STANDBY",
        "ca_type": "enum",
    },
}
ROLES = ("a", "b", "out")


def _name(kind: str, role: str) -> str:
    return f"{kind}_{role}"


def _description(kind: str, role: str) -> str:
    return f"the {role} channel of kind {kind}"


def _scalar_variable(kind: str, role: str) -> Variable:
    spec = SCALARS[kind][role]
    name = _name(kind, role)
    read_only = role == "out"
    default = spec.get("default", SCALARS[kind]["a"]["default"])
    if kind in ("float", "digits"):
        return ScalarVariable(
            name=name,
            default_value=default,
            value_range=spec["range"],
            unit=spec["unit"],
            read_only=read_only,
        )
    if kind == "int":
        return IntVariable(
            name=name,
            default_value=default,
            value_range=spec["range"],
            unit=spec["unit"],
            read_only=read_only,
        )
    if kind == "bool":
        return BoolVariable(name=name, default_value=default, read_only=read_only)
    if kind == "str":
        return StrVariable(name=name, default_value=default, read_only=read_only)
    return EnumVariable(
        name=name, options=list(spec["options"]), default_value=default, read_only=read_only
    )


# ---------------------------------------------------------------------------
# The served arrays
# ---------------------------------------------------------------------------

# Element type -> the native type its Channel Access channel reports.
ARRAY_CA_TYPES = {
    "float64": "double",
    "float32": "double",
    "int8": "char",
    "uint8": "char",
    "int16": "short",
    "uint16": "long",
    "int32": "long",
    "uint32": "double",
    "int64": "long",
    "uint64": "long",
    "bool": "long",
}
# No two axes share a length, so a transposed array cannot pass for the original.
FORMS = {"line": (4,), "img": (2, 3)}
# Arrays of strings are served on PVAccess only.
STRING_ARRAYS = {
    "line_str": np.array(["a", "bc", "def"], dtype=np.dtypes.StringDType()),
    "img_str": np.array([["a", "bc"], ["def", "ghij"]], dtype=np.dtypes.StringDType()),
}


def _array(dtype: str, form: str) -> np.ndarray:
    """An array of `dtype` in the shape of `form`, different for each of the two."""
    shape = FORMS[form]
    size = int(np.prod(shape))
    dt = np.dtype(dtype)
    if dt.kind == "b":
        flat = [True, False, True, True, False, False][:size]
    elif dt.kind == "f":
        flat = [1.5, -2.25, 3.0, 0.5, 1e-3, -1e3][:size]
    elif dt.kind == "i":
        flat = [-3, -2, -1, 1, 2, 3][:size]
    else:
        flat = [1, 2, 3, 4, 5, 6][:size]
    return (np.array(flat, dtype=dt) * (1 if form == "img" else 2)).astype(dt).reshape(shape)


def _array_values() -> dict[str, np.ndarray]:
    values = {f"{form}_{dtype}": _array(dtype, form) for form in FORMS for dtype in ARRAY_CA_TYPES}
    values.update(STRING_ARRAYS)
    return values


class SharedTypeModel(LUMEModel):
    """Three channels of every scalar kind and a read-only array of every element type."""

    def __init__(self, started: mpEvent) -> None:
        self._vars: dict[str, Variable] = {
            _name(kind, role): _scalar_variable(kind, role) for kind in SCALARS for role in ROLES
        }
        self._state: dict[str, Any] = {name: var.default_value for name, var in self._vars.items()}
        for name, value in _array_values().items():
            self._vars[name] = NDVariable(
                name=name,
                shape=value.shape,
                dtype=value.dtype,
                default_value=value,
                read_only=True,
            )
            self._state[name] = value
        self._started = started

    @property
    def supported_variables(self) -> dict[str, Variable]:
        return self._vars

    def _get(self, names: list[str]) -> dict[str, Any]:
        return {name: self._state[name] for name in names}

    def _set(self, values: dict[str, Any]) -> None:
        self._state.update(values)
        for kind in SCALARS:
            self._state[_name(kind, "out")] = self._state[_name(kind, "a")]
        self._started.set()

    def reset(self) -> None:
        pass


def _serve(started: mpEvent, ready: mpEvent) -> None:
    """Child-process entry point: serve SharedTypeModel under PREFIX.

    Must be importable at module top level so the ``spawn`` start method can
    locate it. Blocks forever once ready; the parent terminates the process.
    """
    model = SharedTypeModel(started)
    config = Runner.generate_config(model, prefix=PREFIX)
    config["update_rate"] = 0.0
    for kind, spec in SCALARS.items():
        for role in ROLES:
            entry = config["variables"][_name(kind, role)]
            entry["description"] = _description(kind, role)
            if "precision" in spec[role]:
                entry["precision"] = spec[role]["precision"]

    runner = Runner(model=model, config=config)
    threading.Thread(target=runner._run, daemon=True).start()

    # Runner.__init__ enqueues an empty update; wait for that cycle to land so
    # the parent never races the server's first publish.
    if not started.wait(timeout=OP_TIMEOUT):
        raise RuntimeError("startup cycle never ran in child")
    ready.set()
    threading.Event().wait()


@pytest.fixture(scope="module")
def server() -> Generator[None, None, None]:
    started = _MP.Event()
    ready = _MP.Event()
    proc = _MP.Process(target=_serve, args=(started, ready), daemon=True)
    proc.start()
    try:
        wait_until_ready(proc, ready)
        yield
    finally:
        proc.terminate()
        proc.join(timeout=OP_TIMEOUT)


@pytest.fixture(scope="module")
def pva(server: None) -> Generator[Context, None, None]:
    """A PVAccess client that returns each structure as it arrived."""
    with Context("pva", nt=False) as ctx:
        yield ctx


@pytest.fixture(scope="module")
def pva_nt(server: None) -> Generator[Context, None, None]:
    """A PVAccess client that unwraps normative types, as most clients do."""
    with Context("pva") as ctx:
        yield ctx


# ---------------------------------------------------------------------------
# client helpers
# ---------------------------------------------------------------------------


def _ca_channel(name: str) -> Any:
    pv = epics.get_pv(f"{PREFIX}{name}", form="ctrl", timeout=OP_TIMEOUT)
    assert pv.wait_for_connection(timeout=OP_TIMEOUT), f"{name} never connected"
    return pv


def _ca_read(name: str, **kwargs: Any) -> Any:
    """Read the channel from the server, never from the client's monitor cache."""
    value = _ca_channel(name).get(use_monitor=False, timeout=OP_TIMEOUT, **kwargs)
    assert value is not None, f"{name} did not respond"
    return value


def _ca_scalar(kind: str, role: str) -> Any:
    """The value of a scalar channel as a CA client states it for its kind."""
    name = _name(kind, role)
    if kind in ("str", "enum"):
        return _ca_read(name, as_string=True)
    return _ca_read(name)


def _ca_value_of(kind: str, value: Any) -> Any:
    """What `_ca_scalar` returns for a channel of `kind` that holds `value`."""
    return float(value) if kind == "bool" else value


def _pva_scalar(kind: str, raw: Any) -> Any:
    """The value a PVAccess structure of `kind` holds, as the model states it."""
    if kind == "enum":
        return list(raw["value.choices"])[raw["value.index"]]
    return raw["value"]


def _expected_type(kind: str, role: str = "a") -> Type:
    """The type a channel of `kind` was served with before types were shared."""
    if kind in ("float", "digits"):
        return NTScalar.buildType("d", control=True, display=True, form=kind == "digits")
    if kind == "int":
        return NTScalar.buildType("i", control=True, display=True)
    if kind == "bool":
        return NTScalar.buildType("?", display=True)
    if kind == "str":
        return NTScalar.buildType("s", display=True)
    return NTEnum.buildType(display=True)


@contextmanager
def _ca_monitor(name: str) -> Generator[queue.Queue, None, None]:
    """Every update a subscription of our own receives, torn down deterministically."""
    updates: queue.Queue = queue.Queue()
    pv = epics.PV(
        f"{PREFIX}{name}",
        auto_monitor=True,
        callback=lambda value=None, char_value=None, **_: updates.put((value, char_value)),
    )
    try:
        assert pv.wait_for_connection(timeout=OP_TIMEOUT), f"{name} never connected"
        yield updates
    finally:
        pv.clear_auto_monitor()
        pv.disconnect()


@contextmanager
def _pva_monitor(ctx: Context, name: str) -> Generator[queue.Queue, None, None]:
    updates: queue.Queue = queue.Queue()
    subscription = ctx.monitor(f"{PREFIX}{name}", updates.put)
    try:
        yield updates
    finally:
        subscription.close()


def _ca_update_is(kind: str, value: Any) -> Callable[[Any], bool]:
    """Whether a `_ca_monitor` update of a channel of `kind` carries `value`."""
    if kind == "str":
        return lambda update: update[1] == value
    if kind == "enum":
        # A subscription delivers the index; the strings come with a read.
        index = SCALARS[kind]["a"]["options"].index(value)
        return lambda update: update[0] == index
    return lambda update: update[0] == _ca_value_of(kind, value)


def _await(updates: queue.Queue, accept: Callable[[Any], bool], what: str) -> Any:
    """The first queued update `accept` takes; fails when none arrives in time."""
    seen = []
    try:
        while True:
            update = updates.get(timeout=OP_TIMEOUT)
            if isinstance(update, Exception):
                raise update
            if accept(update):
                return update
            seen.append(update)
    except queue.Empty:
        raise AssertionError(f"no update for {what}; saw {seen!r}") from None


# ---------------------------------------------------------------------------
# read: every channel reports its own value and metadata
# ---------------------------------------------------------------------------

_CHANNELS = [(kind, role) for kind in SCALARS for role in ROLES]
_CHANNEL_IDS = [_name(kind, role) for kind, role in _CHANNELS]


@pytest.mark.parametrize("kind", list(SCALARS))
def test_pva_serves_the_type_of_the_kind(pva: Context, kind: str) -> None:
    """Fields, type codes and id of the served structure are those of the
    type that was built for each channel alone."""
    expected = _expected_type(kind)

    for role in ROLES:
        raw = pva.get(f"{PREFIX}{_name(kind, role)}", timeout=OP_TIMEOUT)

        assert raw.getID() == expected.getID()
        assert raw.type().aspy() == expected.aspy()


@pytest.mark.parametrize(("kind", "role"), _CHANNELS, ids=_CHANNEL_IDS)
def test_pva_channel_reports_its_own_value_and_metadata(pva: Context, kind: str, role: str) -> None:
    spec = SCALARS[kind][role]
    default = spec.get("default", SCALARS[kind]["a"]["default"])

    raw = pva.get(f"{PREFIX}{_name(kind, role)}", timeout=OP_TIMEOUT)

    if role != "a":
        # "a" is written by the tests below, and "out" follows it only after a pass.
        assert _pva_scalar(kind, raw) == default
        assert type(raw["value"]) is type(default) or kind == "enum"
    assert raw["display.description"] == _description(kind, role)
    assert raw["display.units"] == spec.get("unit", "")
    if "range" in spec:
        low, high = spec["range"]
        assert (raw["display.limitLow"], raw["display.limitHigh"]) == (low, high)
        assert (raw["control.limitLow"], raw["control.limitHigh"]) == (low, high)
    if "precision" in spec:
        assert raw["display.precision"] == spec["precision"]
    if kind == "enum":
        assert list(raw["value.choices"]) == spec["options"]


@pytest.mark.parametrize(("kind", "role"), _CHANNELS, ids=_CHANNEL_IDS)
def test_ca_channel_reports_its_own_value_and_metadata(server: None, kind: str, role: str) -> None:
    spec = SCALARS[kind][role]
    default = spec.get("default", SCALARS[kind]["a"]["default"])
    pv = _ca_channel(_name(kind, role))

    value = _ca_scalar(kind, role)
    ctrl = pv.get_ctrlvars(timeout=OP_TIMEOUT)

    assert pv.type == f"ctrl_{SCALARS[kind]['ca_type']}"
    if role != "a":
        assert value == _ca_value_of(kind, default)
    if kind in ("float", "digits", "int"):
        low, high = spec["range"]
        assert ctrl["units"] == spec["unit"]
        assert (ctrl["lower_disp_limit"], ctrl["upper_disp_limit"]) == (low, high)
    if kind in ("float", "digits"):
        assert ctrl["precision"] == spec.get("precision", 0)
    if kind == "enum":
        assert list(ctrl["enum_strs"]) == spec["options"]


# ---------------------------------------------------------------------------
# write: a put reaches its channel and the output, and no other channel
# ---------------------------------------------------------------------------


def _restore(pva: Context, kind: str) -> None:
    default = SCALARS[kind]["a"]["default"]
    _pva_put(pva, kind, default)
    assert _pva_scalar(kind, pva.get(f"{PREFIX}{_name(kind, 'a')}", timeout=OP_TIMEOUT)) == default


def _pva_put(pva: Context, kind: str, value: Any) -> None:
    if kind == "enum":
        value = {"value.index": SCALARS[kind]["a"]["options"].index(value)}
    pva.put(f"{PREFIX}{_name(kind, 'a')}", value, timeout=OP_TIMEOUT, wait=True)


def _ca_put(kind: str, value: Any) -> None:
    rc = _ca_channel(_name(kind, "a")).put(value, wait=True, timeout=OP_TIMEOUT)
    assert rc == 1, f"put on {kind}_a did not complete (rc={rc})"


def _assert_written(pva: Context, kind: str, written: Any) -> None:
    """Both transports hold `written` on the input and its output, and the
    second input of the same type still holds its own value and metadata."""
    untouched = SCALARS[kind]["b"]
    for role, expected in (("a", written), ("out", written), ("b", untouched["default"])):
        raw = pva.get(f"{PREFIX}{_name(kind, role)}", timeout=OP_TIMEOUT)
        assert _pva_scalar(kind, raw) == expected, f"{kind}_{role} on PVA"
        assert _ca_scalar(kind, role) == _ca_value_of(kind, expected), f"{kind}_{role} on CA"
        assert raw["display.description"] == _description(kind, role)
        assert raw["display.units"] == SCALARS[kind][role].get("unit", "")
        if kind == "enum":
            assert list(raw["value.choices"]) == SCALARS[kind][role]["options"]


@pytest.mark.parametrize("kind", list(SCALARS))
def test_pva_put_reaches_the_channel_and_no_other(pva: Context, kind: str) -> None:
    """A PVAccess put is seen by a monitor of the input and of the output that
    follows it, on both transports."""
    written = SCALARS[kind]["written"]
    try:
        with (
            _pva_monitor(pva, _name(kind, "a")) as pva_in,
            _pva_monitor(pva, _name(kind, "out")) as pva_out,
            _ca_monitor(_name(kind, "out")) as ca_out,
        ):
            _pva_put(pva, kind, written)

            for updates in (pva_in, pva_out):
                update = _await(
                    updates, lambda raw: _pva_scalar(kind, raw) == written, f"PVA {kind}"
                )
                assert update.getID() == _expected_type(kind).getID()
            _await(ca_out, _ca_update_is(kind, written), f"CA {kind}_out")

        _assert_written(pva, kind, written)
    finally:
        _restore(pva, kind)


# A bool is served on Channel Access as a double, and the model refuses the
# float a put on it delivers, so a bool has no Channel Access write to follow.
@pytest.mark.parametrize("kind", [kind for kind in SCALARS if kind != "bool"])
def test_ca_put_reaches_the_channel_and_no_other(pva: Context, kind: str) -> None:
    """A Channel Access put is seen by a monitor of the input and of the output
    that follows it, on both transports."""
    written = SCALARS[kind]["written"]
    try:
        with (
            _ca_monitor(_name(kind, "a")) as ca_in,
            _ca_monitor(_name(kind, "out")) as ca_out,
            _pva_monitor(pva, _name(kind, "out")) as pva_out,
        ):
            _ca_put(kind, written)

            for updates in (ca_in, ca_out):
                _await(updates, _ca_update_is(kind, written), f"CA {kind}")
            _await(pva_out, lambda raw: _pva_scalar(kind, raw) == written, f"PVA {kind}_out")

        _assert_written(pva, kind, written)
    finally:
        _restore(pva, kind)


# ---------------------------------------------------------------------------
# arrays: one type for every element type and shape
# ---------------------------------------------------------------------------

_ARRAYS = [(dtype, form) for dtype in ARRAY_CA_TYPES for form in FORMS]
_ARRAY_IDS = [f"{form}_{dtype}" for dtype, form in _ARRAYS]


@pytest.mark.parametrize(("dtype", "form"), _ARRAYS, ids=_ARRAY_IDS)
def test_pva_array_keeps_its_element_type_shape_and_values(
    pva: Context, pva_nt: Context, dtype: str, form: str
) -> None:
    expected = _array(dtype, form)
    name = f"{PREFIX}{form}_{dtype}"

    raw = pva.get(name, timeout=OP_TIMEOUT)
    unwrapped = pva_nt.get(name, timeout=OP_TIMEOUT)

    assert raw.getID() == NTNDArray.buildType().getID()
    assert raw.type().aspy() == NTNDArray.buildType().aspy()
    assert raw["value"].dtype == expected.dtype
    np.testing.assert_array_equal(raw["value"], expected.reshape(-1))
    assert [d["size"] for d in raw["dimension"]] == list(reversed(expected.shape))
    assert unwrapped.shape == expected.shape
    assert unwrapped.dtype == expected.dtype
    np.testing.assert_array_equal(np.asarray(unwrapped), expected)


@pytest.mark.parametrize("name", list(STRING_ARRAYS))
def test_pva_string_array_keeps_its_shape_and_values(pva: Context, name: str) -> None:
    expected = STRING_ARRAYS[name]

    raw = pva.get(f"{PREFIX}{name}", timeout=OP_TIMEOUT)

    assert "stringValue" in dict(raw.type().aspy("value")[2])
    assert list(raw["value"]) == list(expected.reshape(-1))
    assert [d["size"] for d in raw["dimension"]] == list(reversed(expected.shape))


@pytest.mark.parametrize(("dtype", "form"), _ARRAYS, ids=_ARRAY_IDS)
def test_ca_array_keeps_its_native_type_and_values(server: None, dtype: str, form: str) -> None:
    expected = _array(dtype, form)
    pv = _ca_channel(f"{form}_{dtype}")

    got = np.asarray(_ca_read(f"{form}_{dtype}", as_numpy=True))
    if dtype == "int8":
        # A Channel Access char is unsigned; a signed byte travels as its bits.
        got = got.astype(np.uint8).view(np.int8)

    assert pv.type == f"ctrl_{ARRAY_CA_TYPES[dtype]}"
    assert pv.count == expected.size
    np.testing.assert_array_equal(got, expected.reshape(-1))


@pytest.mark.parametrize("form", list(FORMS))
def test_array_monitors_deliver_each_array_unchanged(pva: Context, form: str) -> None:
    """A subscriber of two arrays that share the array type receives each
    one's own elements, when it subscribes and when a pass posts them again."""
    arrays = {dtype: _array(dtype, form) for dtype in ("uint16", "float64")}

    def assert_is(dtype: str, raw: Any) -> None:
        assert raw["value"].dtype == arrays[dtype].dtype
        np.testing.assert_array_equal(raw["value"], arrays[dtype].reshape(-1))
        assert [d["size"] for d in raw["dimension"]] == list(reversed(arrays[dtype].shape))

    with (
        _pva_monitor(pva, f"{form}_uint16") as pva_first,
        _pva_monitor(pva, f"{form}_float64") as pva_second,
        _ca_monitor(f"{form}_uint16") as ca_first,
        _ca_monitor(f"{form}_float64") as ca_second,
    ):
        # Each subscription opens with the value the channel holds.
        assert_is("uint16", pva_first.get(timeout=OP_TIMEOUT))
        assert_is("float64", pva_second.get(timeout=OP_TIMEOUT))
        for dtype, updates in (("uint16", ca_first), ("float64", ca_second)):
            value, _ = updates.get(timeout=OP_TIMEOUT)
            np.testing.assert_array_equal(np.asarray(value), arrays[dtype].reshape(-1))

        # A write to the reset PV runs a pass, which posts every array again.
        # Channel Access raises no event for a value posted unchanged, so only
        # the PVAccess subscriptions see the pass.
        _ca_channel("RESET").put(1, wait=True, timeout=OP_TIMEOUT)

        assert_is("uint16", pva_first.get(timeout=OP_TIMEOUT))
        assert_is("float64", pva_second.get(timeout=OP_TIMEOUT))
