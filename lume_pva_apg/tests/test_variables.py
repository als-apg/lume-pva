"""Tests for the variable handlers in lume_pva_apg.variables.

These tests exercise the public handler interface (create_type, pack_value,
unpack_value, default_value, value_to_native, native_to_value, is_supported,
ca_pvspec) against in-memory p4p Value objects. No servers are started and no
network or disk I/O is performed.

The Torch* variable types live behind the 'torch' extra, and the cases for them
are collected only when it is installed. Everything else here covers the
variable types the core carries, so it runs on any install with the 'pva'
extra.
"""

from __future__ import annotations

import sys
import tracemalloc
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from lume.variables import (
    BoolVariable,
    EnumVariable,
    IntVariable,
    NDVariable,
    ScalarVariable,
    StrVariable,
    Variable,
)

from lume_pva_apg.tests._requires import optional_module, skip_if_absent

# The value layer is expressed in p4p types, so it needs the 'pva' extra even
# where nothing is served. Guarded so a core-only install skips this file rather
# than failing collection, which would take the whole suite with it.
try:
    from p4p import Type, Value
    from p4p.nt import NTEnum, NTNDArray, NTScalar

    from lume_pva_apg.epics import epicsAlarmSeverity, epicsAlarmStatus
    from lume_pva_apg.variables import (
        EnumVariableHandler,
        NDVariableHandler,
        ScalarVariableHandler,
        SimpleScalarHandler,
        VariableHandler,
        find_variable_handler,
    )
except ImportError as exc:
    skip_if_absent(exc)

torch = optional_module("torch", "torch")
TORCH_INSTALLED = torch is not None and optional_module("lume_torch", "torch") is not None

if TORCH_INSTALLED:
    from lume_torch.variables import TorchNDVariable, TorchScalarVariable

    from lume_pva_apg.variables import TorchScalarVariableHandler


def _torch_cases(build: Callable[[], list]) -> list:
    """The parametrisation cases that need the torch extra, or none without it.

    Takes a callable rather than a list because a parametrisation evaluates its
    cases at collection: a list built eagerly from ``torch`` objects would raise
    while the module is being imported, which is the collection failure the
    guard above exists to avoid.
    """
    return build() if TORCH_INSTALLED else []


class DerivedScalarVariable(ScalarVariable):
    pass


class DerivedBoolVariable(BoolVariable):
    pass


@pytest.mark.parametrize(
    ("variable", "value", "expected", "expected_type"),
    [
        pytest.param(ScalarVariable(name="x"), 3.5, 3.5, float, id="float"),
        pytest.param(IntVariable(name="i"), 4, 4, int, id="int"),
        pytest.param(IntVariable(name="i"), 3.9, 3, int, id="int-truncates-float"),
        pytest.param(ScalarVariable(name="x"), -123.25, -123.25, float, id="negative"),
        pytest.param(ScalarVariable(name="x"), 1e308, 1e308, float, id="very-large"),
        pytest.param(StrVariable(name="s"), "hello", "hello", str, id="string"),
        pytest.param(StrVariable(name="s"), "", "", str, id="empty-string"),
        pytest.param(BoolVariable(name="b"), True, True, bool, id="bool-true"),
        pytest.param(BoolVariable(name="b"), False, False, bool, id="bool-false"),
        pytest.param(
            EnumVariable(name="e", options=["x", "y", "z"]),
            "x",
            "x",
            str,
            id="enum_name",
        ),
        pytest.param(
            EnumVariable(name="e", options=["x", "y", "z"]),
            2,
            "z",
            str,
            id="enum_index",
        ),
        *_torch_cases(
            lambda: [
                pytest.param(
                    TorchScalarVariable(name="x"),
                    torch.tensor(2.5),
                    2.5,
                    float,
                    id="torch_to_float",
                ),
            ]
        ),
    ],
)
def test_value_pack_unpack_roundtrip(
    variable: Variable,
    value: Any,
    expected: Any,
    expected_type: type,
) -> None:
    handler = find_variable_handler(type(variable))
    assert isinstance(handler, VariableHandler)
    type_ = handler.create_type(variable)

    unpacked = handler.unpack_value(variable, handler.pack_value(variable, type_, value))

    assert unpacked == expected
    assert isinstance(unpacked, expected_type)


@pytest.mark.parametrize(
    ("variable", "value", "expected"),
    [
        (
            NDVariable(name="arr", shape=(2, 3), dtype=np.float64),
            np.zeros((2, 3), dtype=np.float64),
            np.zeros((2, 3), dtype=np.float64),
        ),
        # TODO: make type-conversion behavior consistent, scalar handlers coerce but
        # array handlers do not
        # (NDVariable(name="arr", shape=(2, 3), dtype=np.float64),
        #  np.array(((2.45, 3.2),(1.0, 0.0)), dtype=np.float64),
        #  np.array(((2, 3),(1, 0)), dtype=np.int64),),
    ],
)
def test_numpy_array_roundtrip(
    variable: NDVariable,
    value: np.ndarray,
    expected: np.ndarray,
) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None
    type_ = handler.create_type(variable)

    unpacked = handler.unpack_value(variable, handler.pack_value(variable, type_, value))

    assert unpacked.shape == expected.shape
    assert unpacked.shape == expected.shape
    assert unpacked.dtype is expected.dtype
    np.testing.assert_allclose(unpacked, expected)


@pytest.mark.parametrize(
    ("variable", "value", "expected"),
    _torch_cases(
        lambda: [
            (
                TorchNDVariable(name="tarr", shape=(2, 3), dtype=torch.float32),
                torch.ones(2, 3, dtype=torch.float32),
                torch.ones(2, 3, dtype=torch.float32),
            ),
            (
                TorchNDVariable(name="tarr", shape=(2, 2, 3), dtype=torch.float32),
                torch.arange(0, 1.2, 0.1, dtype=torch.float32).reshape(2, 2, 3),
                torch.arange(0, 1.2, 0.1, dtype=torch.float32).reshape(2, 2, 3),
            ),
        ]
    ),
)
def test_torch_array_roundtrip(
    variable: NDVariable,
    value: torch.Tensor,
    expected: torch.Tensor,
) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None
    type_ = handler.create_type(variable)

    unpacked = handler.unpack_value(variable, handler.pack_value(variable, type_, value))

    assert unpacked.shape == variable.shape
    assert unpacked.shape == expected.shape
    assert unpacked.dtype is expected.dtype
    torch.testing.assert_close(unpacked, expected)


@pytest.mark.parametrize(
    "variable",
    [
        pytest.param(ScalarVariable(name="x"), id="scalar"),
        pytest.param(IntVariable(name="i"), id="int"),
        pytest.param(BoolVariable(name="b"), id="bool"),
        pytest.param(StrVariable(name="s"), id="str"),
        pytest.param(NDVariable(name="nd", shape=(2, 2), dtype=np.int16), id="nd"),
        pytest.param(EnumVariable(name="enum", options=["A", "B", "C"]), id="enum"),
        *_torch_cases(lambda: [pytest.param(TorchScalarVariable(name="ts"), id="torchscalar")]),
    ],
)
def test_valid_p4p_type(variable: Variable) -> None:
    handler = find_variable_handler(type(variable))
    assert isinstance(handler.create_type(variable), Type)


@pytest.mark.parametrize(
    ("variable", "code"),
    [
        pytest.param(IntVariable(name="i"), "i", id="int"),
        pytest.param(ScalarVariable(name="x"), "d", id="float"),
    ],
)
def test_scalar_type_wire_code(variable: Variable, code: str) -> None:
    """An int variable is served as an int32 NTScalar, not as a double.

    IntVariable subclasses ScalarVariable, so a handler that tests for the base
    class first serves every integer variable as a double.
    """
    handler = find_variable_handler(type(variable))
    assert handler is not None
    type_ = handler.create_type(variable)

    assert type_["value"] == code
    assert type_.aspy() == NTScalar.buildType(code, control=True, display=True).aspy()
    assert "display" in type_.keys()
    assert "control" in type_.keys()


def test_int_variable_pack_unpack_keeps_int() -> None:
    variable = IntVariable(name="i", value_range=(-3, 9), unit="counts")
    handler = find_variable_handler(type(variable))
    assert handler is not None
    type_ = handler.create_type(variable)

    packed = handler.pack_value(variable, type_, 7)

    assert packed["value"] == 7
    assert isinstance(packed["value"], int)
    assert packed.display.limitLow == -3
    assert packed.display.limitHigh == 9
    assert packed.control.limitLow == -3
    assert packed.control.limitHigh == 9
    assert packed.display.units == "counts"
    assert packed.alarm.severity == int(epicsAlarmSeverity.NO_ALARM)

    unpacked = handler.unpack_value(variable, packed)

    assert unpacked == 7
    assert type(unpacked) is int
    variable.validate_value(unpacked)


def test_int_variable_unpacks_client_put() -> None:
    """A value a PVA client writes to an int PV unpacks to an accepted int."""
    variable = IntVariable(name="i", value_range=(-4, 4))
    handler = find_variable_handler(type(variable))
    assert handler is not None
    put = Value(handler.create_type(variable), {"value": -2})

    unpacked = handler.unpack_value(variable, put)

    assert unpacked == -2
    assert type(unpacked) is int
    variable.validate_value(unpacked)


# timestamp?  display/controls metadata mismatched?
# Enum variable metadata unset? (display)
@pytest.mark.parametrize(
    ("variable", "value", "ctrl_dict", "disp_dict", "alarm_dict"),
    [
        (
            ScalarVariable(name="x", value_range=(0.0, 10.0), unit="mm", default_value=5.0),
            3.5,
            {"limitLow": 0.0, "limitHigh": 10.0, "minStep": 0.0},
            {
                "limitLow": 0.0,
                "limitHigh": 10.0,
                "description": "",
                "format": "",
                "units": "mm",
            },
            {"severity": 0, "status": 0, "message": ""},
        ),
        # (
        #     EnumVariableHandler(),
        #     EnumVariable(name="enum", options=["A", "B", "C"]),
        #     "A",
        #     {'limitLow': 0.0, 'limitHigh': 10.0, 'minStep': 0.0},
        #     {'limitLow': 0.0, 'limitHigh': 0.0, 'description': '', 'format': '', 'units': 'mm'},
        #     {'severity': 0, 'status': 0, 'message': ''}
        # ),
    ],
)
def test_control_limits_and_units_metadata(
    variable, value, ctrl_dict, disp_dict, alarm_dict
) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None
    type_ = handler.create_type(variable)

    packed = handler.pack_value(variable, type_, value)

    assert packed.display.todict() == disp_dict
    assert packed.control.todict() == ctrl_dict
    assert packed.alarm.todict() == alarm_dict


@pytest.mark.parametrize(
    (
        "variable",
        "value",
        "size",
    ),
    [
        (NDVariable(name="n", shape=(5,)), np.zeros((5,)), [5]),
        (NDVariable(name="n", shape=(2, 3)), np.zeros((2, 3)), [3, 2]),
        (NDVariable(name="n", shape=(2, 3, 4)), np.zeros((2, 3, 4)), [4, 3, 2]),
        *_torch_cases(
            lambda: [
                (TorchNDVariable(name="n", shape=(2, 3)), torch.zeros((2, 3)), [3, 2]),
                (
                    TorchNDVariable(name="n", shape=(2,)),
                    torch.zeros((2,)),
                    [
                        2,
                    ],
                ),
            ]
        ),
    ],
)
def test_dimension_size_metadata(variable, value, size):
    """``dimension[0]`` is the fastest-varying axis, as NTNDArray specifies.

    The value array is the C-order flattening of the numpy array, whose last
    axis varies fastest, so the dimensions are the shape in reverse: a
    (rows, cols) image is published as [cols, rows], width first.
    """
    handler = find_variable_handler(type(variable))
    assert handler is not None
    type_ = handler.create_type(variable)
    packed = handler.pack_value(variable, type_, value)

    assert [d["size"] for d in packed["dimension"]] == size
    assert [d["fullSize"] for d in packed["dimension"]] == size
    assert packed["compressedSize"] == value.nbytes
    assert packed["uncompressedSize"] == value.nbytes


@pytest.mark.parametrize("dtype", [np.float64, np.uint8, np.uint16, np.int32], ids=str)
@pytest.mark.parametrize("shape", [(5,), (2, 3), (2, 3, 4)], ids=str)
def test_packed_array_is_unwrapped_by_the_standard_client_in_numpy_shape(
    shape: tuple[int, ...], dtype: type[np.generic]
) -> None:
    """What the handler packs, p4p's own NTNDArray unwrap restores unchanged.

    p4p reads ``dimension`` as the NTNDArray specification writes it, fastest
    axis first, so it is the reference for what a standard client sees. No
    axis here has the length of another, so a transposed result cannot pass
    for the original. The handler's own unpack must stay the inverse of its
    pack as well.
    """
    variable = NDVariable(name="arr", shape=shape, dtype=np.dtype(dtype))
    value = np.arange(int(np.prod(shape)), dtype=dtype).reshape(shape)
    handler = find_variable_handler(NDVariable)
    assert handler is not None

    packed = handler.pack_value(variable, handler.create_type(variable), value)

    unwrapped = NTNDArray.unwrap(packed)
    assert unwrapped.shape == shape
    assert unwrapped.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(np.asarray(unwrapped), value)

    unpacked = handler.unpack_value(variable, packed)
    assert unpacked.shape == shape
    np.testing.assert_array_equal(unpacked, value)


@pytest.mark.parametrize("shape", [(5,), (2, 3), (2, 4, 3)], ids=str)
def test_packed_array_matches_the_standard_wrap(shape: tuple[int, ...]) -> None:
    """The handler's value and dimensions are those p4p's own wrap produces."""
    variable = NDVariable(name="arr", shape=shape, dtype=np.dtype(np.int16))
    value = np.arange(int(np.prod(shape)), dtype=np.int16).reshape(shape)
    handler = find_variable_handler(NDVariable)
    assert handler is not None

    packed = handler.pack_value(variable, handler.create_type(variable), value)
    reference = NTNDArray().wrap(value)

    np.testing.assert_array_equal(packed["value"], reference["value"])
    assert [d["size"] for d in packed["dimension"]] == [d["size"] for d in reference["dimension"]]


@pytest.mark.parametrize(
    (
        "variable",
        "expected_value",
    ),
    [
        (ScalarVariable(name="scalar", default_value=5.0), 5.0),
        (StrVariable(name="str", default_value="hi"), "hi"),
        (IntVariable(name="str", default_value=1), 1),
        (BoolVariable(name="bool", default_value=True), True),
        (EnumVariable(name="enum", options=["A", "B", "C"], default_value="B"), "B"),
        (EnumVariable(name="enum", options=["A", "B", "C"]), "A"),
        # (NDVariable(name="nd", shape=(2, 3), dtype=np.int64), np.array(((1,2,3), (4,5,6))) ),
        *_torch_cases(
            lambda: [
                (TorchScalarVariable(name="torchscalar", default_value=1.0), 1.0),
                (TorchScalarVariable(name="torchscalar"), 0),
            ]
        ),
    ],
)
def test_default_value_passthrough(
    variable: Variable,
    expected_value: Any,
) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None

    type_ = handler.create_type(variable)
    packed = handler.pack_value(variable, type_, None)

    # Assert
    assert handler.unpack_value(variable, packed) == expected_value


@pytest.mark.parametrize(
    (
        "variable",
        "expected_value",
    ),
    [
        (
            NDVariable(
                name="nd",
                shape=(2, 3),
                dtype=np.int64,
                default_value=np.array(((1, 2, 3), (4, 5, 6))),
            ),
            np.array(((1, 2, 3), (4, 5, 6))),
        ),
        (
            NDVariable(name="nd", shape=(4, 5), dtype=np.int64),
            np.zeros((4, 5)),
        ),  # zero filled with no default
        # string arrays fail to roundtrip
        # (NDVariable(name="nd", shape=(2,), dtype=np.dtypes.StringDType(),),
        #  np.array(["", ""], dtype=np.dtypes.StringDType())),
        *_torch_cases(
            lambda: [
                (
                    TorchNDVariable(
                        name="ndtorch",
                        shape=(2, 3),
                        dtype=torch.int64,
                        default_value=torch.tensor(np.array(((1, 2, 3), (4, 5, 6)))),
                    ),
                    torch.tensor(np.array(((1, 2, 3), (4, 5, 6)))),
                ),
                (
                    TorchNDVariable(
                        name="ndtorch",
                        shape=(5, 5),
                        dtype=torch.int64,
                    ),
                    torch.zeros(5, 5),
                ),
            ]
        ),
    ],
)
def test_default_array_value_passthrough(
    variable: Variable,
    expected_value: Any,
) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None

    type_ = handler.create_type(variable)
    packed = handler.pack_value(variable, type_, None)

    bool_mask = handler.unpack_value(variable, packed) == expected_value
    assert bool_mask.all()


@pytest.mark.parametrize(
    ("variable", "expected_default"),
    [
        pytest.param(ScalarVariable(name="scalar", default_value=5.0), 5.0, id="scalar"),
        pytest.param(IntVariable(name="int", default_value=2), 2, id="int"),
        pytest.param(BoolVariable(name="bool", default_value=True), True, id="bool"),
        pytest.param(StrVariable(name="str", default_value="hi"), "hi", id="str"),
        pytest.param(
            EnumVariable(name="enum", options=["A", "B", "C"], default_value="B"),
            "B",
            id="enum",
        ),
        *_torch_cases(
            lambda: [
                pytest.param(
                    TorchScalarVariable(name="torchscalar", default_value=1.0),
                    1.0,
                    id="torchscalar",
                ),
            ]
        ),
    ],
)
def test_default_value_method_scalar_like(
    variable: Variable,
    expected_default: Any,
) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None

    assert handler.default_value(variable) == expected_default


@pytest.mark.parametrize(
    ("variable", "expected_default"),
    [
        pytest.param(
            NDVariable(
                name="nd",
                shape=(2, 3),
                dtype=np.int64,
                default_value=np.array(((1, 2, 3), (4, 5, 6))),
            ),
            np.array(((1, 2, 3), (4, 5, 6))),
            id="nd",
        ),
        *_torch_cases(
            lambda: [
                pytest.param(
                    TorchNDVariable(
                        name="ndtorch",
                        shape=(2, 3),
                        dtype=torch.int64,
                        default_value=torch.tensor(np.array(((1, 2, 3), (4, 5, 6)))),
                    ),
                    torch.tensor(np.array(((1, 2, 3), (4, 5, 6)))),
                    id="torchnd",
                ),
            ]
        ),
    ],
)
def test_default_value_method_array_like(
    variable: Variable,
    expected_default: Any,
) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None

    actual = handler.default_value(variable)
    bool_mask = actual == expected_default
    assert bool_mask.all()


@pytest.mark.parametrize(
    "variable",
    [
        pytest.param(ScalarVariable(name="scalar", default_value=5.0), id="scalar"),
        pytest.param(IntVariable(name="int", default_value=2), id="int"),
        pytest.param(BoolVariable(name="bool", default_value=True), id="bool"),
        pytest.param(StrVariable(name="str", default_value="hi"), id="str"),
        pytest.param(
            EnumVariable(name="enum", options=["A", "B", "C"], default_value="B"),
            id="enum",
        ),
        pytest.param(
            NDVariable(
                name="nd",
                shape=(2, 3),
                dtype=np.int64,
                default_value=np.array(((1, 2, 3), (4, 5, 6))),
            ),
            id="nd",
        ),
        *_torch_cases(
            lambda: [
                pytest.param(
                    TorchScalarVariable(name="torchscalar", default_value=1.0),
                    id="torchscalar",
                ),
                pytest.param(
                    TorchNDVariable(
                        name="ndtorch",
                        shape=(2, 3),
                        dtype=torch.int64,
                        default_value=torch.tensor(np.array(((1, 2, 3), (4, 5, 6)))),
                    ),
                    id="torchnd",
                ),
            ]
        ),
    ],
)
def test_pack_value_none_matches_default_value(variable: Variable) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None

    type_ = handler.create_type(variable)
    packed = handler.pack_value(variable, type_, None)
    unpacked = handler.unpack_value(variable, packed)
    expected = handler.default_value(variable)

    if isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(unpacked, expected)
    elif TORCH_INSTALLED and isinstance(expected, torch.Tensor):
        torch.testing.assert_close(unpacked, expected)
    else:
        assert unpacked == expected


@pytest.mark.parametrize(
    ("variable"),
    [
        pytest.param(
            ScalarVariable(name="x", value_range=(0.0, 10.0), default_value=5.0),
            id="scalarvar",
        ),
        *_torch_cases(
            lambda: [
                pytest.param(
                    TorchScalarVariable(name="x", value_range=(0.0, 10.0), default_value=5.0),
                    id="torchscalarvar",
                ),
            ]
        ),
    ],
)
@pytest.mark.parametrize(
    ("value", "expected_severity", "expected_status"),
    [
        pytest.param(
            3.5,
            epicsAlarmSeverity.NO_ALARM,
            epicsAlarmStatus.NO_STATUS,
            id="within_range",
        ),
        pytest.param(
            0.0,
            epicsAlarmSeverity.NO_ALARM,
            epicsAlarmStatus.NO_STATUS,
            id="at_lower_boundary",
        ),
        pytest.param(
            10.0,
            epicsAlarmSeverity.NO_ALARM,
            epicsAlarmStatus.NO_STATUS,
            id="at_upper_boundary",
        ),
        pytest.param(
            -1.0,
            epicsAlarmSeverity.MAJOR_ALARM,
            epicsAlarmStatus.DRIVER_STATUS,
            id="below_range",
        ),
        pytest.param(
            11.0,
            epicsAlarmSeverity.MAJOR_ALARM,
            epicsAlarmStatus.DRIVER_STATUS,
            id="above_range",
        ),
    ],
)
def test_alarm_metadata_from_value_range(
    variable: ScalarVariable | TorchScalarVariable,
    value: float,
    expected_severity: epicsAlarmSeverity,
    expected_status: epicsAlarmStatus,
) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None
    type_ = handler.create_type(variable)

    packed = handler.pack_value(variable, type_, value)

    assert packed["alarm"]["severity"] == int(expected_severity)
    assert packed["alarm"]["status"] == int(expected_status)


@pytest.mark.parametrize(
    ("variable", "value", "expected_val", "expected_type"),
    [
        (ScalarVariable(name="s"), np.float64(2.5), 2.5, float),
        (IntVariable(name="i"), 2.5, 2, int),
    ],
)
def test_value_to_native(
    variable: Variable,
    value: Any,
    expected_val: Any,
    expected_type: Any,
) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None
    native = handler.value_to_native(variable, value)

    assert native == expected_val
    assert isinstance(native, expected_type)


@pytest.mark.parametrize(
    ("variable", "value", "expected_exception"),
    [
        pytest.param(
            ScalarVariable(name="x"),
            "not-a-number",
            TypeError,
            id="non_numeric_value",
        ),
        pytest.param(
            ScalarVariable(
                name="strict",
                value_range=(0.0, 10.0),
                default_validation_config="error",
            ),
            50.0,
            ValueError,
            id="out_of_range",
        ),
        pytest.param(
            BoolVariable(name="b"),
            "not-a-bool",
            TypeError,
            id="non_bool_value",
        ),
        pytest.param(
            StrVariable(name="s"),
            123,
            TypeError,
            id="non_str_value",
        ),
        pytest.param(
            EnumVariable(name="x", options=["A", "B", "C"]),
            "not-an-option",
            ValueError,
            id="invalid_option",
        ),
        pytest.param(
            NDVariable(name="arr", shape=(2, 3)),
            np.zeros((3, 3), dtype=np.float64),
            ValueError,
            id="wrong_arr_shape",
        ),
        pytest.param(
            NDVariable(name="arr", shape=(2, 3)),
            np.zeros((2, 3), dtype=np.int32),
            ValueError,
            id="wrong_dtype",
        ),
        pytest.param(
            NDVariable(name="arr", shape=(2, 3)),
            [[1, 2, 3], [4, 5, 6]],
            TypeError,
            id="not_array",
        ),
        *_torch_cases(
            lambda: [
                pytest.param(
                    TorchScalarVariable(name="x"),
                    "not-a-torch-number",
                    TypeError,
                    id="non_torch_numeric_value",
                ),
            ]
        ),
    ],
)
def test_raise_packing_invalid_value(
    variable: Variable,
    value: Any,
    expected_exception: type[Exception],
) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None
    type_ = handler.create_type(variable)

    with pytest.raises(expected_exception):
        handler.pack_value(variable, type_, value)


@pytest.mark.parametrize(
    ("variable", "expected_spec"),
    [
        pytest.param(
            StrVariable(name="s"),
            {"type": "char", "count": 1024},
            id="string_waveform",
        ),
        pytest.param(BoolVariable(name="b"), {}, id="bool_no_extras"),
        pytest.param(
            ScalarVariable(name="x"),
            {
                "unit": None,
                "type": "float",
                "lolim": 0,
                "hilim": 0,
            },
            id="scalar_no_extras",
        ),
        # A range and a unit that are neither absent nor symmetric, so a spec
        # that dropped them, zeroed them, or swapped the two limits differs
        # from a spec that carried them through.
        pytest.param(
            ScalarVariable(name="x", value_range=(-2.5, 7.5), unit="mm"),
            {
                "unit": "mm",
                "type": "float",
                "lolim": -2.5,
                "hilim": 7.5,
            },
            id="scalar_with_range_and_unit",
        ),
        pytest.param(
            IntVariable(name="i", value_range=(-3, 9), unit="counts"),
            {
                "unit": "counts",
                "type": "int",
                "lolim": -3,
                "hilim": 9,
            },
            id="int_with_range_and_unit",
        ),
        pytest.param(
            NDVariable(name="x", shape=(2, 3)),
            {"count": 6, "type": "float"},
            id="nd_no_extras",
        ),
        pytest.param(
            EnumVariable(name="e", options=["A", "B"]),
            {
                "type": "enum",
                "enums": ["A", "B"],
            },
            id="enum_mbbi",
        ),
        *_torch_cases(
            lambda: [
                pytest.param(TorchScalarVariable(name="x"), {}, id="tscalar_no_extras"),
                pytest.param(
                    TorchNDVariable(name="x", shape=(2, 3)),
                    {"count": 6, "type": "float"},
                    id="tnd",
                ),
            ]
        ),
    ],
)
def test_ca_pvspec(
    variable: Variable,
    expected_spec: dict[str, Any],
) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None

    spec = handler.ca_pvspec(variable)
    # An array's spec also carries its initial value, an array itself, which
    # test_nd_ca_pvspec_initial_value_is_a_typed_buffer_of_zeros covers.
    spec.pop("value", None)

    assert spec == expected_spec


@pytest.mark.parametrize(
    "variable",
    [
        pytest.param(ScalarVariable(name="x", value_range=(-2.5, 7.5)), id="scalar"),
        pytest.param(IntVariable(name="i", value_range=(-3, 9)), id="int"),
    ],
)
def test_ca_pvspec_publishes_no_alarm_thresholds(variable: Variable) -> None:
    """A range is a display limit on CA and nothing else.

    pcaspy evaluates a numeric alarm only where a lolo/hihi pair is present and
    lolo < hihi, and it compares them inclusively, so a threshold taken from the
    variable's own range alarms on a value driven to either end of its legal
    span. Omitting the keys is what disables the check -- a pair of zeros is
    still a defined threshold -- so the assertion is on their absence, not on
    their value.
    """
    handler = find_variable_handler(type(variable))
    assert handler is not None

    spec = handler.ca_pvspec(variable)

    assert {"lolo", "hihi", "low", "high"}.isdisjoint(spec)
    assert (spec["lolim"], spec["hilim"]) == variable.value_range


@pytest.mark.parametrize(
    ("dtype", "ca_type"),
    [
        # pcaspy's names: char is DBR_CHAR, short DBR_SHORT, int DBR_LONG and
        # float DBR_DOUBLE.
        (np.uint8, "char"),
        (np.int8, "char"),
        (np.int16, "short"),
        # Channel Access has no unsigned 16-bit type. An unsigned 16-bit field
        # of an IOC record is presented as DBR_LONG, which holds every value.
        (np.uint16, "int"),
        (np.int32, "int"),
        # Likewise an unsigned 32-bit field is presented as DBR_DOUBLE: a
        # DBR_LONG cannot hold a value above 2**31 - 1.
        (np.uint32, "float"),
        # The server offers no single-precision type; a double holds every
        # float32 exactly.
        (np.float32, "float"),
        (np.float64, "float"),
    ],
    ids=str,
)
def test_nd_ca_pvspec_type_follows_dtype(dtype: type[np.generic], ca_type: str) -> None:
    variable = NDVariable(name="arr", shape=(2, 3), dtype=np.dtype(dtype))
    handler = find_variable_handler(NDVariable)
    assert handler is not None

    spec = handler.ca_pvspec(variable)

    assert (spec["count"], spec["type"]) == (6, ca_type)


# Element type -> the numpy type its array is handed to the CA server in. The
# server takes the wire type from the array it is given, not from the PV's
# declared type, so this is the table of `ca_pvspec` restated in numpy types:
# char, short, int (DBR_LONG) and float (DBR_DOUBLE).
_CA_NATIVE_DTYPES = [
    (np.uint8, np.uint8),
    (np.int8, np.uint8),
    (np.int16, np.int16),
    (np.uint16, np.int32),
    (np.int32, np.int32),
    (np.uint32, np.float64),
    (np.float32, np.float64),
    (np.float64, np.float64),
    # Not in the table: served as DBR_LONG, as they always were.
    (np.bool, np.int32),
    (np.int64, np.int32),
    (np.uint64, np.int32),
]

_ND_SHAPES = [(6,), (2, 3), (1, 2, 3)]


def _extremes(dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
    """An array of `shape` holding the extremes of `dtype` that a CA type can carry."""
    if dtype.kind == "f":
        flat = [1.5, -2.25, 3.0, 0.0, 1e-3, -1e3]
    elif dtype.kind == "b":
        flat = [True, False, True, True, False, False]
    else:
        info = np.iinfo(dtype)
        # A 64-bit integer is served as a 32-bit one, so only that range is held.
        low, high = max(info.min, -(2**31)), min(info.max, 2**31 - 1)
        flat = [low, 1, 2, 3, high // 2 + 1, high]
    return np.array(flat, dtype=dtype).reshape(shape)


@pytest.mark.parametrize("shape", _ND_SHAPES, ids=str)
@pytest.mark.parametrize(
    ("dtype", "native_dtype"),
    _CA_NATIVE_DTYPES,
    ids=[np.dtype(d).name for d, _ in _CA_NATIVE_DTYPES],
)
def test_nd_value_to_native_is_a_flat_array_of_the_ca_type(
    dtype: type[np.generic], native_dtype: type[np.generic], shape: tuple[int, ...]
) -> None:
    """The CA server is handed one typed buffer, never a Python object per element.

    A list of Python numbers costs an object per element, some 36 bytes for
    each 16-bit pixel of an image, and the server keeps the list it is given.
    """
    variable = NDVariable(name="arr", shape=shape, dtype=np.dtype(dtype))
    handler = find_variable_handler(NDVariable)
    assert handler is not None
    value = _extremes(np.dtype(dtype), shape)

    native = handler.value_to_native(variable, value)

    assert isinstance(native, np.ndarray)
    assert native.dtype == np.dtype(native_dtype)
    assert native.shape == (value.size,)
    assert native.flags.c_contiguous


@pytest.mark.parametrize("shape", _ND_SHAPES, ids=str)
@pytest.mark.parametrize(
    ("dtype", "native_dtype"),
    _CA_NATIVE_DTYPES,
    ids=[np.dtype(d).name for d, _ in _CA_NATIVE_DTYPES],
)
def test_nd_value_to_native_keeps_every_value(
    dtype: type[np.generic], native_dtype: type[np.generic], shape: tuple[int, ...]
) -> None:
    """Every element survives, across the range of its type, in C order.

    The one exception is a signed byte: DBR_CHAR is an unsigned byte on the
    wire, so it travels as its bit pattern, which a client casts back to int8
    without loss.
    """
    variable = NDVariable(name="arr", shape=shape, dtype=np.dtype(dtype))
    handler = find_variable_handler(NDVariable)
    assert handler is not None
    value = _extremes(np.dtype(dtype), shape)

    native = handler.value_to_native(variable, value)

    if dtype is np.int8:
        assert native.tolist() == [128, 1, 2, 3, 64, 127]
        native = native.view(np.int8)
    assert native.tolist() == value.flatten().tolist()


@pytest.mark.parametrize(
    ("dtype", "native_dtype"),
    _CA_NATIVE_DTYPES,
    ids=[np.dtype(d).name for d, _ in _CA_NATIVE_DTYPES],
)
def test_nd_ca_pvspec_initial_value_is_a_typed_buffer_of_zeros(
    dtype: type[np.generic], native_dtype: type[np.generic]
) -> None:
    """The CA server builds a Python list of ``count`` zeros for an array PV
    that is given no initial value, and keeps it for the life of the PV. It is
    given the same zeros as one buffer, in the type every later value has."""
    variable = NDVariable(name="arr", shape=(2, 3), dtype=np.dtype(dtype))
    handler = find_variable_handler(NDVariable)
    assert handler is not None

    spec = handler.ca_pvspec(variable)

    assert set(spec) == {"count", "type", "value"}
    initial = spec["value"]
    assert isinstance(initial, np.ndarray)
    assert initial.dtype == np.dtype(native_dtype)
    assert initial.tolist() == [0] * 6
    assert (
        initial.dtype == handler.value_to_native(variable, _extremes(np.dtype(dtype), (2, 3))).dtype
    )


@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.int8, np.int16, np.int32, np.float64],
    ids=lambda d: np.dtype(d).name,
)
def test_nd_value_to_native_converts_nothing_when_the_type_is_the_ca_type(
    dtype: type[np.generic],
) -> None:
    """An array already in its CA type is handed over as it is, without a copy."""
    variable = NDVariable(name="arr", shape=(2, 3), dtype=np.dtype(dtype))
    handler = find_variable_handler(NDVariable)
    assert handler is not None
    value = _extremes(np.dtype(dtype), (2, 3))

    native = handler.value_to_native(variable, value)

    assert np.shares_memory(native, value)


def test_nd_value_to_native_reads_a_strided_array_in_c_order() -> None:
    """A view that is not contiguous is still handed over as one C-order buffer."""
    variable = NDVariable(name="arr", shape=(3, 2), dtype=np.dtype(np.uint16))
    handler = find_variable_handler(NDVariable)
    assert handler is not None
    value = np.arange(6, dtype=np.uint16).reshape(2, 3).T

    native = handler.value_to_native(variable, value)

    assert native.flags.c_contiguous
    assert native.tolist() == [0, 3, 1, 4, 2, 5]


def test_nd_value_to_native_does_not_change_the_value_it_is_given() -> None:
    variable = NDVariable(name="arr", shape=(2, 3), dtype=np.dtype(np.int8))
    handler = find_variable_handler(NDVariable)
    assert handler is not None
    value = _extremes(np.dtype(np.int8), (2, 3))
    before = value.copy()

    handler.value_to_native(variable, value)

    assert value.dtype == np.int8
    np.testing.assert_array_equal(value, before)


def test_nd_value_to_native_of_a_large_image_stays_within_one_buffer() -> None:
    """Converting a megapixel 16-bit image allocates its 32-bit buffer and no more.

    The image is 2 MB and its DBR_LONG buffer 4 MB. An object per element
    takes some 40 MB for the same image, so the bound separates the two by a
    wide margin without depending on the allocator.
    """
    shape = (1000, 1000)
    variable = NDVariable(name="arr", shape=shape, dtype=np.dtype(np.uint16))
    handler = find_variable_handler(NDVariable)
    assert handler is not None
    value = (np.arange(1_000_000, dtype=np.uint32) % 65536).astype(np.uint16).reshape(shape)

    tracemalloc.start()
    try:
        native = handler.value_to_native(variable, value)
        held, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert native.nbytes == 4_000_000
    assert held < 1.25 * native.nbytes
    assert peak < 1.25 * native.nbytes


def test_nd_pack_value_does_not_change_or_alias_the_value_it_is_given() -> None:
    """The packed Value holds its own data: a later change to the model's array
    does not reach a value already packed."""
    variable = NDVariable(name="arr", shape=(2, 3), dtype=np.dtype(np.uint16))
    handler = find_variable_handler(NDVariable)
    assert handler is not None
    value = np.arange(6, dtype=np.uint16).reshape(2, 3)

    packed = handler.pack_value(variable, handler.create_type(variable), value)
    value[0, 0] = 99

    assert packed["value"].tolist() == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (np.float64, True),
        (np.float32, True),
        (np.int16, True),
        (np.int32, True),
        (np.int64, True),
        (np.uint16, True),
        (np.uint32, True),
        (np.uint64, True),
        (np.str_, True),
        (np.dtypes.StringDType(), True),
        (np.complex128, False),
    ],
    ids=str,
)
def test_handler_report_dtype_support(dtype: type[np.generic], expected: bool) -> None:
    var = NDVariable(name="v", shape=(2,), dtype=np.dtype(dtype))
    handler = find_variable_handler(NDVariable)
    assert handler is not None

    assert handler.is_supported(var) is expected


@pytest.mark.parametrize(
    ("variable_type", "expected_handler_type"),
    [
        (ScalarVariable, ScalarVariableHandler),
        (IntVariable, ScalarVariableHandler),
        (NDVariable, NDVariableHandler),
        (BoolVariable, SimpleScalarHandler),
        (StrVariable, SimpleScalarHandler),
        (EnumVariable, EnumVariableHandler),
        *_torch_cases(
            lambda: [
                (TorchScalarVariable, TorchScalarVariableHandler),
                (TorchNDVariable, NDVariableHandler),
            ]
        ),
    ],
)
def test_should_return_matching_handler_for_each_variable_type(
    variable_type: type[Variable],
    expected_handler_type: type[VariableHandler],
) -> None:
    handler = find_variable_handler(variable_type)

    assert isinstance(handler, expected_handler_type)
    assert isinstance(handler, VariableHandler)


def test_should_return_none_for_unknown_type() -> None:
    assert find_variable_handler(dict) is None


@pytest.mark.parametrize(
    ("variable_type", "expected_handler_type"),
    [
        (DerivedScalarVariable, ScalarVariableHandler),
        (DerivedBoolVariable, SimpleScalarHandler),
    ],
)
def test_should_resolve_handler_for_variable_subclasses(
    variable_type: type[Variable],
    expected_handler_type: type[VariableHandler],
) -> None:
    handler = find_variable_handler(variable_type)

    assert isinstance(handler, expected_handler_type)
    assert isinstance(handler, VariableHandler)


# --- Display metadata: the 0.1.5 wire structure of str, bool and enum PVs ----


@pytest.mark.parametrize(
    ("variable", "expected"),
    [
        pytest.param(
            StrVariable(name="s"), lambda: NTScalar.buildType("s", display=True), id="str"
        ),
        pytest.param(
            BoolVariable(name="b"), lambda: NTScalar.buildType("?", display=True), id="bool"
        ),
        pytest.param(
            EnumVariable(name="e", options=["A", "B"]),
            lambda: NTEnum.buildType(display=True),
            id="enum",
        ),
    ],
)
def test_simple_and_enum_types_carry_display_block(variable: Variable, expected: Callable) -> None:
    """Str, bool and enum PVs are served with a display block, so a client can read a description."""
    handler = find_variable_handler(type(variable))
    assert handler is not None

    type_ = handler.create_type(variable)

    assert type_.aspy() == expected().aspy()
    assert "display" in type_.keys()
    assert "description" in type_["display"].keys()
    assert "units" in type_["display"].keys()


def test_simple_scalar_display_has_only_description_and_units() -> None:
    """A non-numeric NTScalar display carries description and units, and no limits or format."""
    type_ = SimpleScalarHandler().create_type(StrVariable(name="s"))

    assert sorted(type_["display"].keys()) == ["description", "units"]


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        pytest.param(ScalarVariable(name="x", unit="mm"), 1.5, id="float"),
        pytest.param(IntVariable(name="i", unit="counts"), 3, id="int"),
        pytest.param(StrVariable(name="s"), "hello", id="str"),
        pytest.param(BoolVariable(name="b"), True, id="bool"),
        pytest.param(EnumVariable(name="e", options=["A", "B"]), "B", id="enum"),
    ],
)
def test_set_display_metadata_writes_description(variable: Variable, value: Any) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None
    packed = handler.pack_value(variable, handler.create_type(variable), value)

    handler.set_display_metadata(variable, packed, description="Beam energy")

    assert packed["display"]["description"] == "Beam energy"


@pytest.mark.parametrize("description", [None, ""], ids=["none", "empty"])
@pytest.mark.parametrize(
    "variable",
    [
        pytest.param(ScalarVariable(name="x"), id="float"),
        pytest.param(StrVariable(name="s"), id="str"),
        pytest.param(EnumVariable(name="e", options=["A", "B"]), id="enum"),
    ],
)
def test_set_display_metadata_leaves_description_unset_when_absent(
    variable: Variable, description: str | None
) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None
    packed = handler.pack_value(variable, handler.create_type(variable), None)

    handler.set_display_metadata(variable, packed, description=description)

    assert packed["display"]["description"] == ""
    assert "display.description" not in packed.changedSet()


def test_set_display_metadata_defaults_to_no_description() -> None:
    variable = StrVariable(name="s")
    handler = SimpleScalarHandler()
    packed = handler.pack_value(variable, handler.create_type(variable), "a")

    handler.set_display_metadata(variable, packed)

    assert packed["display"]["description"] == ""


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        pytest.param(ScalarVariable(name="x", unit="mm"), 1.5, id="float"),
        pytest.param(IntVariable(name="i", unit="counts"), 3, id="int"),
    ],
)
def test_set_display_metadata_writes_units_when_variable_has_one(
    variable: Variable, value: Any
) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None
    type_ = handler.create_type(variable)
    fresh = Value(type_, {"value": value})

    handler.set_display_metadata(variable, fresh)

    assert fresh["display"]["units"] == variable.unit


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        pytest.param(StrVariable(name="s"), "hello", id="str"),
        pytest.param(BoolVariable(name="b"), False, id="bool"),
        pytest.param(EnumVariable(name="e", options=["A", "B"]), "A", id="enum"),
        pytest.param(ScalarVariable(name="x"), 1.0, id="float-no-unit"),
    ],
)
def test_set_display_metadata_skips_units_without_a_unit(variable: Variable, value: Any) -> None:
    """Str, bool and enum variables have no unit field; a missing or empty unit writes nothing."""
    handler = find_variable_handler(type(variable))
    assert handler is not None
    packed = handler.pack_value(variable, handler.create_type(variable), value)

    handler.set_display_metadata(variable, packed, description="d")

    assert packed["display"]["units"] == ""


def test_set_display_metadata_does_not_collide_with_scalar_set_metadata() -> None:
    """The static ScalarVariableHandler.set_metadata that the torch handler calls keeps its signature."""
    assert isinstance(ScalarVariableHandler.__dict__["set_metadata"], staticmethod)
    assert "set_display_metadata" in VariableHandler.__dict__
    assert "set_display_metadata" not in ScalarVariableHandler.__dict__


def test_nd_type_is_untouched_by_display_metadata() -> None:
    variable = NDVariable(name="nd", shape=(2, 2), dtype=np.float64)
    handler = find_variable_handler(type(variable))
    assert handler is not None

    type_ = handler.create_type(variable)
    packed = handler.pack_value(variable, type_, np.zeros((2, 2)))

    assert type_.aspy() == NTNDArray.buildType().aspy()
    assert "display" not in type_.keys()
    assert "display" not in packed.keys()


@pytest.mark.skipif(not TORCH_INSTALLED, reason="needs the torch extra")
def test_torch_scalar_type_is_untouched_by_display_metadata() -> None:
    variable = TorchScalarVariable(name="ts")
    handler = find_variable_handler(type(variable))
    assert isinstance(handler, TorchScalarVariableHandler)

    type_ = handler.create_type(variable)
    packed = handler.pack_value(variable, type_, 2.0)

    assert type_.aspy() == NTScalar.buildType("d", control=True, display=True).aspy()
    assert packed["display"]["description"] == ""


@pytest.mark.parametrize(
    "variable",
    [
        pytest.param(StrVariable(name="s"), id="str"),
        pytest.param(BoolVariable(name="b"), id="bool"),
        pytest.param(EnumVariable(name="e", options=["A", "B"]), id="enum"),
    ],
)
def test_one_argument_create_type_and_ca_pvspec_still_work(variable: Variable) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None

    assert isinstance(handler.create_type(variable), Type)
    assert isinstance(handler.ca_pvspec(variable), dict)


def test_float_with_precision_type_carries_display_precision() -> None:
    variable = ScalarVariable(name="x", unit="mm", value_range=(0.0, 10.0))
    handler = find_variable_handler(type(variable))
    assert isinstance(handler, ScalarVariableHandler)

    type_ = handler.create_type(variable, precision=3)

    assert type_.aspy() == NTScalar.buildType("d", control=True, display=True, form=True).aspy()
    display_keys = type_["display"].keys()
    assert "precision" in display_keys
    assert "form" in display_keys
    assert "format" not in display_keys


def test_float_with_precision_type_packs_and_holds_precision() -> None:
    """A form=True type still packs through the unchanged pack_value and set_metadata."""
    variable = ScalarVariable(name="x", unit="mm", value_range=(0.0, 10.0))
    handler = find_variable_handler(type(variable))
    assert handler is not None

    packed = handler.pack_value(variable, handler.create_type(variable, precision=3), 1.5)
    packed["display"]["precision"] = 3

    assert packed["value"] == 1.5
    assert packed["display"]["units"] == "mm"
    assert packed["display"]["precision"] == 3


def test_float_with_zero_precision_still_builds_form_type() -> None:
    """precision=0 is a real precision, not an absent one."""
    variable = ScalarVariable(name="x")
    handler = find_variable_handler(type(variable))
    assert handler is not None

    type_ = handler.create_type(variable, precision=0)

    assert "precision" in type_["display"].keys()
    assert handler.ca_pvspec(variable, precision=0)["prec"] == 0


def test_float_with_precision_ca_pvspec_adds_prec() -> None:
    variable = ScalarVariable(name="x", unit="mm", value_range=(0.0, 10.0))
    handler = find_variable_handler(type(variable))
    assert handler is not None

    assert handler.ca_pvspec(variable, precision=3) == {
        "unit": "mm",
        "type": "float",
        "lolim": 0.0,
        "hilim": 10.0,
        "prec": 3,
    }


@pytest.mark.parametrize(
    ("variable", "code", "type_name"),
    [
        pytest.param(
            ScalarVariable(name="x", unit="mm", value_range=(0.0, 10.0)), "d", "float", id="float"
        ),
        pytest.param(IntVariable(name="i", unit="ct", value_range=(0, 10)), "i", "int", id="int"),
    ],
)
def test_without_precision_type_and_pvspec_are_unchanged(
    variable: Variable, code: str, type_name: str
) -> None:
    """precision=None (explicit or omitted) reproduces 0.1.4's type and pvspec exactly."""
    handler = find_variable_handler(type(variable))
    assert handler is not None
    expected_type = NTScalar.buildType(code, control=True, display=True).aspy()
    expected_spec = {
        "unit": variable.unit,
        "type": type_name,
        "lolim": variable.value_range[0],
        "hilim": variable.value_range[1],
    }

    for kwargs in ({}, {"precision": None}):
        type_ = handler.create_type(variable, **kwargs)
        assert type_.aspy() == expected_type
        assert "precision" not in type_["display"].keys()
        assert "format" in type_["display"].keys()
        assert handler.ca_pvspec(variable, **kwargs) == expected_spec


def test_precision_is_keyword_only() -> None:
    variable = ScalarVariable(name="x")
    handler = find_variable_handler(type(variable))
    assert handler is not None

    with pytest.raises(TypeError):
        handler.create_type(variable, 3)  # type: ignore[misc]
    with pytest.raises(TypeError):
        handler.ca_pvspec(variable, 3)  # type: ignore[misc]


@pytest.mark.parametrize(
    "variable",
    [
        pytest.param(StrVariable(name="s"), id="str"),
        pytest.param(BoolVariable(name="b"), id="bool"),
        pytest.param(EnumVariable(name="e", options=["A", "B"]), id="enum"),
        pytest.param(NDVariable(name="nd", shape=(2,), dtype=np.float64), id="nd"),
    ],
)
def test_other_handlers_take_no_precision_keyword(variable: Variable) -> None:
    handler = find_variable_handler(type(variable))
    assert handler is not None

    with pytest.raises(TypeError):
        handler.create_type(variable, precision=3)  # type: ignore[call-arg]


@pytest.mark.skipif(not TORCH_INSTALLED, reason="needs the torch extra")
def test_torch_scalar_handler_takes_no_precision_keyword() -> None:
    variable = TorchScalarVariable(name="ts")
    handler = find_variable_handler(type(variable))
    assert isinstance(handler, TorchScalarVariableHandler)

    with pytest.raises(TypeError):
        handler.create_type(variable, precision=3)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        handler.ca_pvspec(variable, precision=3)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# One Type per structure
# ---------------------------------------------------------------------------
#
# A Type describes structure and holds no value, and building one allocates
# its description anew: about 10 kB for an NTScalar. The handlers therefore
# return one object for every variable of the same structure. What decides
# the structure is the kind of the variable and, for a float, whether a
# precision is configured; everything else a variable says is a value.


def _create_type(variable: Variable, **kwargs: Any) -> Type:
    handler = find_variable_handler(type(variable))
    assert handler is not None
    return handler.create_type(variable, **kwargs)


# Two variables of one structure that differ in everything a variable can
# differ in without changing it.
_SAME_STRUCTURE = [
    pytest.param(
        ScalarVariable(name="a", value_range=(-10.0, 10.0), unit="mm", default_value=1.5),
        {},
        ScalarVariable(name="b", unit="A", read_only=True),
        {},
        id="float",
    ),
    pytest.param(
        ScalarVariable(name="a", unit="mm"),
        {"precision": 2},
        ScalarVariable(name="b", value_range=(0.0, 1.0)),
        {"precision": 7},
        id="float-with-precision",
    ),
    pytest.param(
        IntVariable(name="a", value_range=(0, 7), unit="counts"),
        {},
        IntVariable(name="b", default_value=-5),
        {},
        id="int",
    ),
    pytest.param(
        BoolVariable(name="a", default_value=True), {}, BoolVariable(name="b"), {}, id="bool"
    ),
    pytest.param(
        StrVariable(name="a", default_value="hello"), {}, StrVariable(name="b"), {}, id="str"
    ),
    pytest.param(
        EnumVariable(name="a", options=["OFF", "ON", "STANDBY"]),
        {},
        EnumVariable(name="b", options=["OPEN", "CLOSED"]),
        {},
        id="enum-other-choices",
    ),
    pytest.param(
        NDVariable(name="a", shape=(4,), dtype=np.float64),
        {},
        NDVariable(name="b", shape=(2, 3), dtype=np.uint16),
        {},
        id="array-other-element-type-and-shape",
    ),
    pytest.param(
        NDVariable(name="a", shape=(3,), dtype=np.str_),
        {},
        NDVariable(name="b", shape=(2, 2), dtype=np.dtypes.StringDType()),
        {},
        id="string-array",
    ),
    *_torch_cases(
        lambda: [
            pytest.param(
                TorchScalarVariable(name="a", unit="mm"),
                {},
                ScalarVariable(name="b"),
                {},
                id="torch-scalar-and-float",
            ),
            pytest.param(
                TorchNDVariable(name="a", shape=(2, 2), dtype=torch.float32),
                {},
                NDVariable(name="b", shape=(5,), dtype=np.int8),
                {},
                id="torch-array-and-array",
            ),
        ]
    ),
]


@pytest.mark.parametrize(("first", "first_kwargs", "second", "second_kwargs"), _SAME_STRUCTURE)
def test_variables_of_one_structure_share_one_type(
    first: Variable, first_kwargs: dict, second: Variable, second_kwargs: dict
) -> None:
    """Limits, unit, default, choices, element type, shape and the number of
    digits are values: variables that differ only in them get the same Type."""
    assert _create_type(first, **first_kwargs) is _create_type(second, **second_kwargs)


def test_a_shared_type_does_not_depend_on_how_it_is_asked_for() -> None:
    """A default left out and the same value passed name the same structure."""
    from lume_pva_apg.variables import _array_type, _scalar_type

    assert _scalar_type("d", control=True) is _scalar_type("d", control=True, form=False)
    assert _scalar_type("s") is _scalar_type("s", control=False, form=False)
    assert _scalar_type("d", control=True) is not _scalar_type("d", control=True, form=True)
    assert _array_type() is _array_type(of_strings=False)
    assert _array_type() is not _array_type(of_strings=True)


# One variable of every structure the handlers serve, with the type the
# handler built for it before types were shared.
_STRUCTURES = {
    "float": (
        ScalarVariable(name="x"),
        {},
        lambda: NTScalar.buildType("d", control=True, display=True),
    ),
    "float-with-precision": (
        ScalarVariable(name="x"),
        {"precision": 3},
        lambda: NTScalar.buildType("d", control=True, display=True, form=True),
    ),
    "int": (
        IntVariable(name="i"),
        {},
        lambda: NTScalar.buildType("i", control=True, display=True),
    ),
    "bool": (BoolVariable(name="b"), {}, lambda: NTScalar.buildType("?", display=True)),
    "str": (StrVariable(name="s"), {}, lambda: NTScalar.buildType("s", display=True)),
    "enum": (
        EnumVariable(name="e", options=["A", "B"]),
        {},
        lambda: NTEnum.buildType(display=True),
    ),
    "array": (
        NDVariable(name="n", shape=(2, 3), dtype=np.float64),
        {},
        lambda: NTNDArray.buildType(),
    ),
    "string-array": (
        NDVariable(name="n", shape=(3,), dtype=np.str_),
        {},
        lambda: Type([("value", ("U", None, [("stringValue", "as")]))], base=NTNDArray.buildType()),
    ),
}


def test_variables_of_different_structure_do_not_share_a_type() -> None:
    """Every structure has a Type of its own, and no two describe the same fields."""
    types = {key: _create_type(var, **kwargs) for key, (var, kwargs, _) in _STRUCTURES.items()}

    keys = list(types)
    for i, one in enumerate(keys):
        for other in keys[i + 1 :]:
            assert types[one] is not types[other], f"{one} and {other} share a Type"
            assert types[one].aspy() != types[other].aspy(), f"{one} and {other} are equal"


@pytest.mark.parametrize("key", list(_STRUCTURES))
def test_a_shared_type_is_the_type_built_per_variable(key: str) -> None:
    """Sharing changes how many Types exist, not what one is: fields, type
    codes and id are those of a Type built for the variable alone."""
    variable, kwargs, build = _STRUCTURES[key]

    shared = _create_type(variable, **kwargs)
    own = build()

    assert shared.aspy() == own.aspy()
    assert shared.getID() == own.getID()


def test_values_of_a_shared_type_keep_their_own_metadata() -> None:
    """A Value has storage of its own: two variables packed with one Type each
    report their own limits and unit, and neither is written into the Type."""
    handler = ScalarVariableHandler()
    wide = ScalarVariable(name="wide", value_range=(-10.0, 10.0), unit="mm")
    narrow = ScalarVariable(name="narrow", value_range=(0.0, 1.0), unit="A")
    type_ = handler.create_type(wide)
    assert type_ is handler.create_type(narrow)
    before = type_.aspy()

    first = handler.pack_value(wide, type_, 2.5)
    second = handler.pack_value(narrow, type_, 0.5)
    second["value"] = 0.75

    assert first["value"] == 2.5
    assert (first["display.limitLow"], first["display.limitHigh"]) == (-10.0, 10.0)
    assert (first["control.limitLow"], first["control.limitHigh"]) == (-10.0, 10.0)
    assert first["display.units"] == "mm"
    assert second["value"] == 0.75
    assert (second["display.limitLow"], second["display.limitHigh"]) == (0.0, 1.0)
    assert second["display.units"] == "A"
    # A Value made from the Type afterwards starts empty, not from either.
    assert Value(type_)["display.units"] == ""
    assert type_.aspy() == before


def test_enums_of_a_shared_type_keep_their_own_choices() -> None:
    """The choices of an enum are a value, so two enums of one Type differ in them."""
    handler = EnumVariableHandler()
    state = EnumVariable(name="state", options=["OFF", "ON", "STANDBY"])
    valve = EnumVariable(name="valve", options=["OPEN", "CLOSED"])
    type_ = handler.create_type(state)
    assert type_ is handler.create_type(valve)

    first = handler.pack_value(state, type_, "STANDBY")
    second = handler.pack_value(valve, type_, "CLOSED")

    assert list(first["value.choices"]) == ["OFF", "ON", "STANDBY"]
    assert first["value.index"] == 2
    assert list(second["value.choices"]) == ["OPEN", "CLOSED"]
    assert second["value.index"] == 1
    assert list(Value(type_)["value.choices"]) == []


def test_arrays_of_a_shared_type_keep_their_own_element_type_and_shape() -> None:
    """Element type and dimensions of an array are values of the one array Type."""
    handler = NDVariableHandler()
    image = NDVariable(name="image", shape=(2, 3), dtype=np.uint16)
    line = NDVariable(name="line", shape=(4,), dtype=np.float64)
    type_ = handler.create_type(image)
    assert type_ is handler.create_type(line)

    first = handler.pack_value(image, type_, np.arange(6, dtype=np.uint16).reshape(2, 3))
    second = handler.pack_value(line, type_, np.array([1.5, -2.5, 0.0, 4.0]))

    assert first["value"].dtype == np.uint16
    assert [d["size"] for d in first["dimension"]] == [3, 2]
    assert second["value"].dtype == np.float64
    assert [d["size"] for d in second["dimension"]] == [4]
    np.testing.assert_array_equal(handler.unpack_value(image, first), np.arange(6).reshape(2, 3))
    np.testing.assert_array_equal(handler.unpack_value(line, second), [1.5, -2.5, 0.0, 4.0])


def _resident_kb() -> int:
    """Resident memory of this process, from the kernel. Linux only."""
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    raise RuntimeError("no VmRSS in /proc/self/status")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/status")
def test_the_types_of_many_variables_take_no_memory_per_variable() -> None:
    """The types of 20,000 variables are the types of a handful of structures.

    A Type is allocated outside the interpreter, so its cost shows in the
    resident memory of the process and in no Python-level count. Built per
    variable, the types below take some 180 MB; the bound allows a twentieth
    of that, which is far above what the list of references and an unrelated
    allocation can add.
    """
    variables: list[Variable] = []
    for i in range(4000):
        variables += [
            ScalarVariable(name=f"f{i}", value_range=(0.0, float(i + 1)), unit="mm"),
            IntVariable(name=f"i{i}"),
            BoolVariable(name=f"b{i}"),
            StrVariable(name=f"s{i}"),
            EnumVariable(name=f"e{i}", options=["OFF", f"ON{i}"]),
        ]
    handlers = [find_variable_handler(type(v)) for v in variables[:5]] * 4000
    # Every structure is built once before the measurement starts.
    for handler, variable in zip(handlers[:5], variables[:5], strict=True):
        handler.create_type(variable)

    before = _resident_kb()
    types = [h.create_type(v) for h, v in zip(handlers, variables, strict=True)]
    grown = _resident_kb() - before

    assert len({id(t) for t in types}) == 5
    assert grown < 9000, f"the types of {len(types)} variables took {grown} kB"
