"""Over-the-wire tests for array variables: element type on Channel Access,
shape on PVAccess.

A handler test can only say what the handler asks the transports for. What a
client is actually given -- the native type a Channel Access channel reports,
the shape a PVAccess client rebuilds from ``dimension`` -- is decided by the
transport libraries on both ends, so it is asserted here through real clients:
pyepics for Channel Access and p4p for PVAccess.

One server is started for the module. It serves a read-only array per element
type, as an image and as a waveform of one axis, each holding the extremes of
its type, so a value that was narrowed, wrapped or saturated on the way cannot
equal the one the model holds. A further image is large enough that the server
cannot send it in one frame.
"""

from __future__ import annotations

import multiprocessing
import os
import threading
from collections.abc import Generator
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
# Room for the large frame below, on the server and on the client.
os.environ.setdefault("EPICS_CA_MAX_ARRAY_BYTES", "1000000")

# Both transports serve here and the CA client is pyepics, so this module needs
# the whole dev set. Guarded so an install missing one of them skips this file
# rather than failing collection, which would take the whole suite with it.
try:
    import epics
    from lume.model import LUMEModel
    from lume.variables import NDVariable
    from p4p.client.thread import Context

    from lume_pva_apg.runner import Runner
except ImportError as exc:
    skip_if_absent(exc)

# Generous upper bound for any single operation to complete.
OP_TIMEOUT = 10.0

PREFIX = "ARRAYWIRE:"

# No two axes share a length, so a transposed array cannot pass for the original.
IMAGE_SHAPE = (2, 3)
SHAPES = {"1d": (5,), "2d": IMAGE_SHAPE, "3d": (2, 3, 4)}
# The two forms every element type is served in: an image and a waveform.
FORMS = {"img": IMAGE_SHAPE, "line": (6,)}
# A 16-bit frame of 120 kB, 240 kB as the DBR_LONG it is served as.
FRAME_SHAPE = (200, 300)

# Element type -> the native type its Channel Access channel must report.
CA_TYPES = {
    "uint8": "char",
    "int8": "char",
    "int16": "short",
    # Channel Access has no unsigned 16-bit type; an IOC presents such a field
    # as a long, which holds every value.
    "uint16": "long",
    "int32": "long",
    # A long cannot hold an unsigned 32-bit value above 2**31 - 1; an IOC
    # presents such a field as a double, which can.
    "uint32": "double",
    # The server offers no single-precision type.
    "float32": "double",
    "float64": "double",
}

_MP = multiprocessing.get_context("spawn")


def _image(dtype: str, shape: tuple[int, ...] = IMAGE_SHAPE) -> np.ndarray:
    """A six-element array of `dtype` and `shape` holding the extremes of the type."""
    dt = np.dtype(dtype)
    if dt.kind == "f":
        return np.array([1.5, -2.25, 3.0, 0.0, 1e-3, -1e3], dtype=dt).reshape(shape)
    info = np.iinfo(dt)
    flat = [info.min, 1, 2, 3, info.max // 2 + 1, info.max]
    return np.array(flat, dtype=dt).reshape(shape)


def _frame() -> np.ndarray:
    """A FRAME_SHAPE uint16 image running through the whole range of the type."""
    size = int(np.prod(FRAME_SHAPE))
    return (np.arange(size, dtype=np.uint32) * 7 % 65536).astype(np.uint16).reshape(FRAME_SHAPE)


def _ramp(shape: tuple[int, ...]) -> np.ndarray:
    return np.arange(int(np.prod(shape)), dtype=np.uint16).reshape(shape)


def _values() -> dict[str, np.ndarray]:
    values = {
        f"{form}_{dtype}": _image(dtype, shape)
        for form, shape in FORMS.items()
        for dtype in CA_TYPES
    }
    values["frame"] = _frame()
    values.update({f"ramp_{key}": _ramp(shape) for key, shape in SHAPES.items()})
    return values


class ArrayModel(LUMEModel):
    """Read-only arrays, one per element type and one per number of axes."""

    def __init__(self, started: mpEvent) -> None:
        self._state = _values()
        self._vars = {
            name: NDVariable(
                name=name,
                shape=value.shape,
                dtype=value.dtype,
                default_value=value,
                read_only=True,
            )
            for name, value in self._state.items()
        }
        self._started = started

    @property
    def supported_variables(self) -> dict[str, NDVariable]:
        return self._vars

    def _get(self, names: list[str]) -> dict[str, Any]:
        return {name: self._state[name] for name in names}

    def _set(self, values: dict[str, Any]) -> None:
        self._state.update(values)
        self._started.set()

    def reset(self) -> None:
        pass


def _serve(started: mpEvent, ready: mpEvent) -> None:
    """Child-process entry point: serve ArrayModel under PREFIX.

    Must be importable at module top level so the ``spawn`` start method can
    locate it. Blocks forever once ready; the parent terminates the process.
    """
    model = ArrayModel(started)
    config = Runner.generate_config(model, prefix=PREFIX)
    config["update_rate"] = 0.0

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
    with Context("pva") as ctx:
        yield ctx


def _ca_channel(name: str) -> Any:
    pv = epics.get_pv(f"{PREFIX}{name}", timeout=OP_TIMEOUT)
    assert pv.wait_for_connection(timeout=OP_TIMEOUT), f"{name} never connected"
    return pv


def _ca_read(name: str) -> np.ndarray:
    """Read the channel in its native type, from the server and not a monitor cache."""
    value = _ca_channel(name).get(use_monitor=False, as_numpy=True, timeout=OP_TIMEOUT)
    assert value is not None, f"{name} did not respond"
    return np.asarray(value)


@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize(("dtype", "ca_type"), CA_TYPES.items(), ids=list(CA_TYPES))
def test_ca_native_type_follows_dtype(server: None, dtype: str, ca_type: str, form: str) -> None:
    """The channel's native type is the one of the array's element type."""
    pv = _ca_channel(f"{form}_{dtype}")

    assert pv.type == f"time_{ca_type}"
    assert pv.count == 6


@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("dtype", list(CA_TYPES))
def test_ca_native_read_loses_no_value(server: None, dtype: str, form: str) -> None:
    """A read in the channel's native type returns every element unchanged.

    The comparison is by value, across the whole range of the type. The one
    exception is a signed byte: Channel Access's char is unsigned, so it
    travels as its bit pattern and is compared after the cast back.
    """
    expected = _image(dtype, FORMS[form])

    got = _ca_read(f"{form}_{dtype}")
    if dtype == "int8":
        got = got.astype(np.uint8).view(np.int8)

    assert got.shape == (expected.size,)
    np.testing.assert_array_equal(got, expected.flatten())


def test_ca_read_of_a_large_frame_loses_no_value(server: None) -> None:
    """A frame of many elements arrives whole, in C order, as DBR_LONG."""
    expected = _frame()
    pv = _ca_channel("frame")

    got = _ca_read("frame")

    assert pv.type == "time_long"
    assert pv.count == expected.size
    assert got.shape == (expected.size,)
    np.testing.assert_array_equal(got, expected.flatten())


def test_ca_monitor_update_delivers_the_array_unchanged(server: None) -> None:
    """A value posted to a subscribed client is the one a read returns.

    The server builds the update of a post on another path than the answer to
    a read, so a read alone does not cover it. A write to the reset PV runs a
    pass, which posts every array again.
    """
    expected = _image("uint16")
    received: list[np.ndarray] = []
    arrived = threading.Event()

    def on_value(value: Any = None, **_: Any) -> None:
        received.append(np.asarray(value))
        arrived.set()

    # The cached channel holds a subscription of its own; the callback is
    # added to it and removed again, so no second PV shares the channel.
    pv = _ca_channel("img_uint16")
    assert pv.auto_monitor
    index = pv.add_callback(on_value)
    try:
        _ca_channel("RESET").put(1, wait=True, timeout=OP_TIMEOUT)

        assert arrived.wait(timeout=OP_TIMEOUT), "the pass posted no update"
        assert pv.type == "time_long"
        for value in received:
            np.testing.assert_array_equal(value, expected.flatten())
    finally:
        pv.remove_callback(index)


@pytest.mark.parametrize("key", list(SHAPES))
def test_pva_client_rebuilds_the_numpy_shape(pva: Context, key: str) -> None:
    """A standard NTNDArray client returns the array in the shape the model holds."""
    expected = _ramp(SHAPES[key])

    got = pva.get(f"{PREFIX}ramp_{key}", timeout=OP_TIMEOUT)

    assert got.shape == expected.shape
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(np.asarray(got), expected)
    # dimension[0] is the fastest-varying axis: the last one of a numpy array.
    assert [d["size"] for d in got.raw["dimension"]] == list(reversed(expected.shape))


@pytest.mark.parametrize("dtype", list(CA_TYPES))
def test_pva_image_keeps_shape_and_element_type(pva: Context, dtype: str) -> None:
    expected = _image(dtype)

    got = pva.get(f"{PREFIX}img_{dtype}", timeout=OP_TIMEOUT)

    assert got.shape == expected.shape
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(np.asarray(got), expected)


def test_pva_read_of_a_large_frame_loses_no_value(pva: Context) -> None:
    expected = _frame()

    got = pva.get(f"{PREFIX}frame", timeout=OP_TIMEOUT)

    assert got.shape == expected.shape
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(np.asarray(got), expected)
