from __future__ import annotations

import logging
import operator
from abc import ABC, abstractmethod
from functools import cache, reduce
from typing import Any, Generic, TypeVar

import numpy as np
from lume.variables import (
    BoolVariable,
    EnumVariable,
    IntVariable,
    NDVariable,
    ScalarVariable,
    StrVariable,
    Variable,
)
from numpy import ndarray

from lume_pva_apg._optional import missing_extra
from lume_pva_apg.epics import epicsAlarmSeverity, epicsAlarmStatus

# The NormativeTypes value layer is expressed in p4p types, and is used by the
# CA path as well as the PVA one, so p4p is required by both. See the extras
# note in the README.
try:
    from p4p import Type, Value
    from p4p.nt import NTEnum, NTNDArray, NTScalar
except ImportError as exc:
    raise missing_extra("p4p", "pva", exc) from exc

# torch and lume-torch are optional; the Torch* variable types are only
# supported when the 'torch' extra is installed.
try:
    import torch
    from lume_torch.variables import TorchNDVariable, TorchScalarVariable

    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TorchNDVariable = None
    TorchScalarVariable = None
    TORCH_AVAILABLE = False

logger = logging.getLogger(__name__)

# torch dtype -> NTNDArray typecode. Empty when torch is not installed; torch dtypes
# cannot be referenced in match patterns without torch present, hence the lookup table.
_TORCH_TYPECODES = (
    {}
    if not TORCH_AVAILABLE
    else {
        torch.float64: "doubleValue",
        torch.float32: "floatValue",
        torch.int8: "byteValue",
        torch.bool: "booleanValue",
        torch.int16: "shortValue",
        torch.int32: "intValue",
        torch.int64: "longValue",
        torch.uint8: "ubyteValue",
        torch.uint16: "ushortValue",
        torch.uint32: "uintValue",
        torch.uint64: "ulongValue",
    }
)

_NUMPY_TYPECODES = {
    np.dtype(np.float64): "doubleValue",
    np.dtype(np.float32): "floatValue",
    np.dtype(np.byte): "byteValue",
    np.dtype(np.bool): "booleanValue",
    np.dtype(np.int16): "shortValue",
    np.dtype(np.int32): "intValue",
    np.dtype(np.int64): "longValue",
    np.dtype(np.ubyte): "ubyteValue",
    np.dtype(np.uint16): "ushortValue",
    np.dtype(np.uint32): "uintValue",
    np.dtype(np.uint64): "ulongValue",
    np.dtype(np.str_): "stringValue",
    np.dtypes.StringDType(): "stringValue",
}

# NTNDArray typecode -> the pcaspy type an array of it is served as over
# Channel Access. pcaspy offers four numeric types: "char" (DBR_CHAR, an
# unsigned byte), "short" (DBR_SHORT), "int" (DBR_LONG) and "float"
# (DBR_DOUBLE). An element type is served as its own CA type where pcaspy has
# it, and otherwise as the narrowest one that holds every value:
#
# * Channel Access has no unsigned 16- or 32-bit type. An IOC presents a field
#   of those types as DBR_LONG and DBR_DOUBLE respectively, and so does this
#   table. DBR_SHORT would turn 32768..65535 negative, and DBR_LONG cannot hold
#   an unsigned 32-bit value above 2**31 - 1.
# * A signed byte is served as DBR_CHAR, as an IOC serves one: the bits are
#   kept, and a client reads -1 as 255 until it casts back to int8.
# * pcaspy has no single-precision type, so float32 is served as DBR_DOUBLE,
#   which holds every float32 exactly.
#
# Typecodes not listed (booleans, 64-bit integers) keep the "int" they were
# always served as.
_CA_TYPES = {
    "ubyteValue": "char",
    "byteValue": "char",
    "shortValue": "short",
    "ushortValue": "int",
    "intValue": "int",
    "uintValue": "float",
    "floatValue": "float",
    "doubleValue": "float",
}


# pcaspy type -> the numpy type an array is handed to pcaspy in. pcaspy takes
# the wire type of an array from the buffer it is given, not from the type the
# PV was declared with, so the array has to arrive in exactly the declared one:
# a uint16 buffer under an "int" PV would be served as a 16-bit integer and
# read back negative above 32767.
_CA_DTYPES = {
    "char": np.dtype(np.uint8),
    "short": np.dtype(np.int16),
    "int": np.dtype(np.int32),
    "float": np.dtype(np.float64),
}


# One Type per structure, shared by every variable that is served with it.
#
# A Type is the description of a structure: its fields, their type codes and
# its id. It holds no value. Building one allocates that description anew,
# about 10 kB for an NTScalar, so a Type per variable is most of what a served
# scalar costs, and a server of many channels pays it once per channel although
# it serves a handful of structures. The builders below are therefore cached on
# their arguments, and the arguments are everything the structure depends on:
#
# * the type code of the value field;
# * which optional blocks are present: ``display``, ``control``, and ``form``,
#   which replaces ``display.format`` by ``display.form`` and
#   ``display.precision``;
# * for an array, only whether its elements are strings. The value of an
#   NTNDArray is a union of every numeric element type, so the element type and
#   the shape of an array are values, not structure.
#
# What a variable says beyond that is a value and is written into each Value
# when it is packed: limits, unit, description, the number of digits, the
# choices of an enum, the dimensions of an array.
#
# Sharing is safe because nothing can change a Type once it is built. It
# exposes no method that modifies it, and ``Value(type_)`` does not write into
# it: the Value gets storage of its own and only refers to the description,
# which the underlying library holds as a constant behind a reference-counted
# pointer. Values of one Type, held by any number of PVs and posted from any
# thread, therefore share nothing they can write to.
#
# The cache is never emptied. It holds one entry per distinct structure, which
# the handlers below limit to a few.


@cache
def _build_scalar_type(code: str, control: bool, form: bool) -> Type:
    return NTScalar.buildType(code, control=control, display=True, form=form)


def _scalar_type(code: str, *, control: bool = False, form: bool = False) -> Type:
    """The NTScalar type with a value of ``code`` and a display block."""
    # The cache keys on how it is called, not on what the arguments come to:
    # a default left out and the same value passed are two entries. Every
    # argument is therefore passed on, in one form.
    return _build_scalar_type(code, bool(control), bool(form))


@cache
def _enum_type() -> Type:
    """The NTEnum type with a display block."""
    return NTEnum.buildType(display=True)


@cache
def _build_array_type(of_strings: bool) -> Type:
    base = NTNDArray.buildType()
    if not of_strings:
        return base
    # NTNDArray (per the NT spec) does not support string[] as a value type.
    # We deviate from the standard a bit here.
    extras = [
        ("value", ("U", None, [("stringValue", "as")])),
    ]
    return Type(extras, base=base)


def _array_type(*, of_strings: bool = False) -> Type:
    """The NTNDArray type, or its extension whose value union holds strings."""
    return _build_array_type(bool(of_strings))


VariableT = TypeVar("VariableT", bound=Variable)


class VariableHandler(ABC, Generic[VariableT]):
    """Base class for all variable type handlers"""

    def __init__(self):
        pass

    def create_type(self, variable: VariableT) -> Type:
        """
        Creates p4p Type describing the Variable

        A Type describes structure only, and the handlers of this module return
        one object for every variable of the same structure. A handler that
        builds a Type of its own should do the same: built per variable, the
        Type is most of the memory a served scalar takes.

        Parameters
        ----------
        variable : Variable
            The variable

        Returns
        -------
        Type :
            A p4p type describing the variable's value and other properties.
            Shared between variables, and never to be modified.
        """
        raise NotImplementedError()

    @abstractmethod
    def pack_value(self, variable: VariableT, type_: Type, value: Any | None) -> Value:
        """
        Generates a p4p Value type off of a Variable and its associated value

        Parameters
        ----------
        variable : Variable
            The variable. Must be a subclass of Variable
        value : Any | None
            The value. If None is specified, the default of the variable should be used instead.

        Returns
        -------
        Value :
            A fully constructed Value() type that may be posted by p4p
        """
        raise NotImplementedError()

    @abstractmethod
    def unpack_value(self, variable: VariableT, value: Value) -> Any:
        """
        Unpacks a p4p Value into the native Python type

        Parameters
        ----------
        variable : Variable
            The variable. Must be a subclass of Variable
        value : Value
            The value to unpack

        Returns
        -------
        Any :
            The unpacked value
        """
        raise NotImplementedError()

    def is_supported(self, variable: VariableT) -> bool:
        """
        Checks if a variable can be supported by the handler.
        Used to determine if the variable lives within the bounds of the handler, i.e. the variable's specific dtype being supported.

        Parameters
        ----------
        variable : Variable
            The variable. Must be a subclass of Variable

        Returns
        -------
        bool :
            True if the variable can be handled by this handler
        """
        return True

    @abstractmethod
    def default_value(
        self, variable: VariableT, flatten: bool = False, native_python: bool = False
    ) -> Any:
        """
        Fetches the default value for the Variable.
        This will always return a valid object that matches the requested dtype or underlying datatype
        of the variable.

        Parameters
        ----------
        variable : Variable
            The variable to generate a default for
        flatten : bool
            For N-dimensional types, flatten before returning
        native_python : bool
            Convert the type to a native python type (i.e. np.array -> list).
            Raises TypeError() if that is not possible.
        """
        raise NotImplementedError()

    @abstractmethod
    def value_to_native(self, variable: VariableT, value: Any) -> Any:
        """
        Performs fixups for the specified value so pcaspy can understand it. For most variable types, this function
        won't need to do anything (default impl is fine). For variable types dealing with Numpy or Tensor types, this
        function will need to convert to the appropriate native Python type.

        Parameters
        ----------
        variable : Variable
            The variable to pack for
        value : Any
            The value to pack
        """
        raise NotImplementedError()

    @abstractmethod
    def native_to_value(self, variable: VariableT, value: Any) -> Any:
        """
        Unpacks (converts) the native Python type to a type that underlying variable can understand.

        Parameters
        ----------
        variable : Variable
            The variable to pack for.
        value : Any
            The value to convert

        Returns
        -------
        Any :
            Converted value that can be accepted by `variable`
        """
        raise NotImplementedError()

    def ca_pvspec(self, variable: VariableT) -> dict:
        """
        Returns a dict of additional to be passed to pcaspy's PV database.
        Use this to set count, type, etc., if necessary.
        Default implementation returns an empty dict.

        Parameters
        ----------
        variable : Variable
            The variable to create the spec for

        Returns
        -------
        dict :
            List of args to be unpacked into PVSpec constructor
        """
        return {}

    def set_display_metadata(
        self, variable: VariableT, v: Value, *, description: str | None = None
    ) -> None:
        """
        Writes the display metadata of a packed value: the variable's unit and a description.

        Only fields with something to say are written. A variable without a ``unit``
        attribute (str, bool and enum variables have none), or with an empty one, leaves
        ``display.units`` alone, and so does a ``None`` or empty description for
        ``display.description``. The value's type must carry a display block.

        Parameters
        ----------
        variable : Variable
            The variable the value was packed for
        v : Value
            The packed value to annotate, modified in place
        description : str | None
            The description to publish, or None to leave it unset
        """
        if unit := getattr(variable, "unit", None):
            v["display"]["units"] = unit
        if description:
            v["display"]["description"] = description


class ScalarVariableHandler(VariableHandler[ScalarVariable | IntVariable]):
    """Variable handler for LUME ScalarVariable, and the TorchScalarVariable type"""

    ScalarType = int | float | np.floating | np.integer

    @staticmethod
    def set_metadata(variable: Variable, v: Value, value: Any) -> None:
        """
        Sets control, display and alarm metadata on the value
        """
        value_range = getattr(variable, "value_range", None)
        if value_range is not None:
            v["control"]["limitLow"] = value_range[0]
            v["control"]["limitHigh"] = value_range[1]
            v["display"]["limitLow"] = value_range[0]
            v["display"]["limitHigh"] = value_range[1]

        unit = getattr(variable, "unit")
        if unit is not None:
            v["display"]["units"] = unit

        # This should arguably be moved somewhere else..but since value_range is specific to
        # variable types, we pretty much have to handle it here.
        # TODO: Could detect presence of limitLow/limitHigh in common code, and set based on that
        if value_range is not None:
            if value < value_range[0]:
                v["alarm"]["severity"] = int(epicsAlarmSeverity.MAJOR_ALARM)
                v["alarm"]["status"] = int(epicsAlarmStatus.DRIVER_STATUS)
            elif value > value_range[1]:
                v["alarm"]["severity"] = int(epicsAlarmSeverity.MAJOR_ALARM)
                v["alarm"]["status"] = int(epicsAlarmStatus.DRIVER_STATUS)
            else:
                v["alarm"]["severity"] = int(epicsAlarmSeverity.NO_ALARM)
                v["alarm"]["status"] = int(epicsAlarmStatus.NO_STATUS)

    def create_type(
        self, variable: ScalarVariable | IntVariable, *, precision: int | None = None
    ) -> Type:
        """Build the NTScalar type for ``variable``.

        Parameters
        ----------
        variable : ScalarVariable | IntVariable
            The variable to build a type for.
        precision : int | None, optional
            Display precision. When given, the type is built with ``form=True``
            so its display block carries ``precision`` (and ``form``, in place of
            ``format``); the runner writes the value at pack time. ``None`` builds
            exactly the precision-less type. Validation lives in the runner.
            Only its presence decides the type; the number is a value.

        Returns
        -------
        Type
            The same object for every variable of one value type that agrees
            on whether a precision is given.
        """
        # IntVariable subclasses ScalarVariable, so it has to be tested first.
        return _scalar_type(
            "i" if isinstance(variable, IntVariable) else "d",
            control=True,
            form=precision is not None,
        )

    def pack_value(
        self,
        variable: ScalarVariable | IntVariable,
        type_: Type,
        value: ScalarType | None,
    ) -> Value:
        if value is None:  # Use default if not provided
            value = self.default_value(variable)

        # Force cast to int for int variables, otherwise we trip validation
        if isinstance(variable, IntVariable):
            value = int(value)

        variable.validate_value(value)

        v = Value(type_, {"value": value if isinstance(variable, IntVariable) else float(value)})
        self.set_metadata(variable, v, value)
        return v

    def unpack_value(self, variable: ScalarVariable | IntVariable, value: Value) -> float | int:
        if isinstance(variable, IntVariable):
            return int(value["value"])
        else:
            return float(value["value"])

    def default_value(
        self,
        variable: ScalarVariable | IntVariable,
        flatten: bool = False,
        native_python: bool = False,
    ):
        v = variable.default_value if variable.default_value is not None else 0
        if isinstance(variable, IntVariable):
            return int(v)
        else:
            return float(v)

    def value_to_native(self, variable: ScalarVariable | IntVariable, value: ScalarType) -> Any:
        if isinstance(variable, IntVariable):
            return int(value)
        else:
            return float(value)

    def native_to_value(
        self, variable: ScalarVariable | IntVariable, value: float | int
    ) -> ScalarType:
        return value

    def ca_pvspec(
        self, variable: ScalarVariable | IntVariable, *, precision: int | None = None
    ) -> dict:
        """Return the pcaspy PV spec for ``variable``.

        Parameters
        ----------
        variable : ScalarVariable | IntVariable
            The variable to describe.
        precision : int | None, optional
            When given, published as pcaspy's ``prec`` field; ``None`` leaves the
            spec without a ``prec`` key.

        Returns
        -------
        dict
        """
        value_range = getattr(variable, "value_range", (0, 0))
        value_range = (0, 0) if value_range is None else value_range
        if isinstance(variable, IntVariable):
            type_ = "int"
        else:
            type_ = "float"
        # value_range is the variable's operating range, so it is published as
        # the display limits and nothing else. pcaspy's lolo/hihi are *alarm*
        # thresholds, compared with <= and >=, so deriving them from the same
        # range puts a value driven to either end of its own legal span into
        # MAJOR alarm -- where the PVA path, which compares strictly, reports
        # NO_ALARM for that same value.
        #
        # Omitting them rather than zeroing them is what disables the check:
        # pcaspy evaluates a numeric alarm only where lolo < hihi holds, and
        # an explicit pair of zeros is still a defined threshold.
        #
        # The two transports now agree at the limit, which is the value an
        # operating range is actually driven to. They still differ strictly
        # outside it, where PVA reports MAJOR and CA reports nothing: pcaspy's
        # inclusive comparison cannot express a threshold that alarms outside
        # the range without also alarming at it.
        spec = {
            "unit": variable.unit,
            "type": type_,
            "lolim": value_range[0],
            "hilim": value_range[1],
        }
        if precision is not None:
            spec["prec"] = precision
        return spec


class NDVariableHandler(VariableHandler[NDVariable | TorchNDVariable]):
    """Variable handler for LUME NDVariable type"""

    def _typecode(self, variable: NDVariable | TorchNDVariable) -> str:
        typecode = _TORCH_TYPECODES.get(variable.dtype)
        if typecode is not None:
            return typecode

        typecode = _NUMPY_TYPECODES.get(variable.dtype)
        if typecode is not None:
            return typecode

        raise TypeError(f'{variable.name}: Unsupported type "{variable.dtype.__class__}"')

    def is_supported(self, variable: NDVariable | TorchNDVariable):
        """Checks if the variable has a supported dtype"""
        try:
            self._typecode(variable)
            return True
        except TypeError:
            return False

    def create_type(self, variable: NDVariable | TorchNDVariable) -> Type:
        # One type for every numeric array and one for every array of strings:
        # element type and shape are written into the Value, see _array_type.
        return _array_type(of_strings=variable.dtype in [np.str_, np.dtypes.StringDType()])

    def pack_value(
        self,
        variable: NDVariable | TorchNDVariable,
        type_: Type,
        value: ndarray | torch.Tensor | None,
    ) -> Value:
        if value is None:  # Use default if not provided
            value = self.default_value(variable)

        variable.validate_value(value)

        # Convert to numpy type for p4p's sake
        if TORCH_AVAILABLE and isinstance(variable, TorchNDVariable):
            value = value.numpy()

        # p4p copies the data into the Value, so a view is enough here:
        # flatten() would make a second copy of the whole array on every post.
        v = Value(
            type_,
            {"value": (self._typecode(variable), np.ascontiguousarray(value).reshape(-1))},
        )

        v["compressedSize"] = value.nbytes
        v["uncompressedSize"] = value.nbytes

        # NTNDArray lists the dimensions fastest-varying first: dimension[0]
        # is the width of an image. The value above is the C-order flattening,
        # in which the *last* numpy axis varies fastest, so the dimensions are
        # the shape in reverse. Listed in shape order, a standard client
        # rebuilds a (rows, cols) array as (cols, rows).
        v["dimension"] = [
            {
                "size": dim,
                "fullSize": dim,  # No compression
                "binning": 1,
                "reverse": False,
                "offset": 0,
            }
            for dim in reversed(variable.shape)
        ]

        return v

    def unpack_value(
        self, variable: NDVariable | TorchNDVariable, value: Value
    ) -> ndarray | torch.Tensor:
        arr = value["value"]
        if isinstance(arr, np.ndarray):
            if TORCH_AVAILABLE and isinstance(variable, TorchNDVariable):
                return torch.reshape(torch.from_numpy(arr), variable.shape)
            else:
                return arr.reshape(variable.shape)
        else:
            raise ValueError(f"Internal error: invalid value type {type(arr)}")

    def default_value(
        self,
        variable: NDVariable | TorchNDVariable,
        flatten: bool = False,
        native_python: bool = False,
    ) -> ndarray | torch.Tensor:
        value = variable.default_value
        if value is None:
            if variable.dtype in [np.str_, np.dtypes.StringDType()]:
                value = np.full(shape=(variable.shape), fill_value="", dtype=variable.dtype)
            elif TORCH_AVAILABLE and isinstance(variable, TorchNDVariable):
                value = torch.zeros(size=variable.shape, dtype=variable.dtype)
            elif isinstance(variable, NDVariable):
                value = np.zeros(shape=variable.shape, dtype=variable.dtype)
            else:
                raise TypeError()
        if flatten:
            value = value.flatten()
        if native_python:
            value = value.tolist()
        return value

    def value_to_native(
        self, variable: NDVariable | TorchNDVariable, value: ndarray | torch.Tensor
    ) -> ndarray:
        """
        Returns the array as pcaspy serves it: flattened in C order, in the
        numpy type of the PV's Channel Access type.

        The result is one typed buffer, never a list. A list costs a Python
        object per element, some 36 bytes for each 16-bit pixel of an image,
        and pcaspy keeps the value it is given until the next one arrives.

        Nothing is converted where the array is already in its CA type: the
        result is then a view of `value`, and it is a new array otherwise.
        pcaspy copies what ``setParam`` is handed, so the view does not
        outlive the call; a caller that keeps the result must not rely on it
        staying apart from the model's array.

        Parameters
        ----------
        variable : NDVariable | TorchNDVariable
            The variable the value belongs to
        value : ndarray | torch.Tensor
            The value to convert

        Returns
        -------
        ndarray :
            One-dimensional and C-contiguous, of the type `ca_pvspec` declares
        """
        typecode = self._typecode(variable)
        if typecode == "stringValue":
            raise TypeError(f"Invalid type code {variable.dtype}. Cannot support string arrays.")
        dtype = _CA_DTYPES[_CA_TYPES.get(typecode, "int")]

        if TORCH_AVAILABLE and isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        flat = np.ascontiguousarray(value).reshape(-1)

        if flat.dtype == np.int8 and dtype == np.uint8:
            # A CA char is an unsigned byte, so a signed one is handed over as
            # its bit pattern; a client casts it back to int8 without loss.
            return flat.view(np.uint8)
        return flat.astype(dtype, copy=False)

    def native_to_value(
        self, variable: NDVariable | TorchNDVariable, value: list
    ) -> ndarray | torch.Tensor:
        if TORCH_AVAILABLE and isinstance(variable, TorchNDVariable):
            return torch.Tensor(value, size=variable.shape, dtype=variable.dtype)
        elif isinstance(variable, NDVariable):
            return np.array(value, dtype=variable.dtype).reshape(variable.shape)
        else:
            raise NotImplementedError()

    def is_served_on_ca(self, variable: NDVariable | TorchNDVariable) -> bool:
        """Whether Channel Access can carry the variable: every array but one of strings."""
        return self._typecode(variable) != "stringValue"

    def ca_pvspec(self, variable: NDVariable | TorchNDVariable) -> dict:
        tc = self._typecode(variable)
        if tc in ["stringValue"]:
            raise TypeError(f"Invalid type code {variable.dtype}. Cannot support string arrays.")
        count = reduce(operator.mul, variable.shape)
        ca_type = _CA_TYPES.get(tc, "int")
        return {
            "count": count,
            "type": ca_type,
            # What the PV holds until the first value is posted. Without it
            # pcaspy builds a Python list of `count` zeros and keeps it for
            # the life of the PV, eight bytes per element whatever the element
            # type. The same zeros as one typed buffer cost no memory until
            # they are read.
            "value": np.zeros(count, dtype=_CA_DTYPES[ca_type]),
        }


if TORCH_AVAILABLE:

    class TorchScalarVariableHandler(VariableHandler[TorchScalarVariable]):
        """Handler for TorchScalarVariable. Only available when torch and lume-torch are installed."""

        TorchScalarType = torch.Tensor | float | int

        def create_type(self, variable: TorchScalarVariable) -> Type:
            return _scalar_type("d", control=True)

        def pack_value(
            self,
            variable: TorchScalarVariable,
            type_: Type,
            value: TorchScalarType | None,
        ) -> Value:
            if value is None:  # Use default if not provided
                value = self.default_value(variable)

            variable.validate_value(value)

            v = Value(type_, {"value": float(value)})
            ScalarVariableHandler.set_metadata(variable, v, float(value))
            return v

        def unpack_value(self, variable: TorchScalarVariable, value: Value) -> float:
            return float(value["value"])

        def default_value(
            self,
            variable: TorchScalarVariable,
            flatten: bool = False,
            native_python: bool = False,
        ):
            return variable.default_value if variable.default_value is not None else 0.0

        def native_to_value(self, variable: TorchScalarVariable, value: float) -> TorchScalarType:
            return value

        def value_to_native(self, variable: TorchScalarVariable, value: TorchScalarType) -> float:
            return float(value)


class SimpleScalarHandler(VariableHandler[StrVariable | BoolVariable]):
    """Handler for StrVariable, BoolVariable"""

    def create_type(self, variable: StrVariable | BoolVariable):
        return _scalar_type("s" if isinstance(variable, StrVariable) else "?")

    def pack_value(
        self,
        variable: StrVariable | BoolVariable,
        type_: Type,
        value: str | bool | None,
    ) -> Value:
        if value is None:
            value = self.default_value(variable)

        variable.validate_value(value)
        if isinstance(variable, StrVariable) and not isinstance(value, str):
            raise ValueError(f"StrVariable {variable.name} expects str, but got {type(value)}")

        if isinstance(variable, BoolVariable) and not isinstance(value, bool | int):
            raise ValueError(f"StrVariable {variable.name} expects str, but got {type(value)}")

        return Value(type_, {"value": value})

    def unpack_value(self, variable: StrVariable | BoolVariable, value: Value) -> str | bool:
        if isinstance(variable, BoolVariable):
            return bool(value["value"])
        else:
            return str(value["value"])

    def default_value(
        self,
        variable: StrVariable | BoolVariable,
        flatten: bool = False,
        native_python: bool = False,
    ) -> bool | str:
        if variable.default_value is not None:
            return variable.default_value
        elif isinstance(variable, BoolVariable):
            return False
        elif isinstance(variable, StrVariable):
            return ""
        else:
            raise TypeError("Unsupported variable type for SimpleScalarHandler")

    def value_to_native(self, variable: StrVariable | BoolVariable, value):
        return value

    def native_to_value(self, variable: StrVariable | BoolVariable, value):
        return value

    def ca_pvspec(self, variable: StrVariable | BoolVariable):
        if isinstance(variable, StrVariable):
            # Need to force record type and length for strings, otherwise default_value dictates the length.
            return {"type": "char", "count": 1024}
        else:
            return {}


class EnumVariableHandler(VariableHandler):
    """Handler for EnumVariable"""

    def create_type(self, variable: EnumVariable) -> Type:
        return _enum_type()

    def pack_value(self, variable: EnumVariable, type_: Type, value: int | str | None) -> Value:
        if value is None:
            value = self.default_value(variable)

        idx = value
        if isinstance(value, str):
            idx = variable.options.index(value)

        return Value(
            type_,
            {
                "value": {
                    "choices": variable.options,
                    "index": idx,
                }
            },
        )

    def unpack_value(self, variable: EnumVariable, value: Value) -> str:
        idx = value["value"]["index"]
        if idx > len(variable.options):
            raise IndexError("Index is out of range")
        return variable.options[idx]

    def default_value(
        self, variable: EnumVariable, flatten: bool = False, native_python: bool = False
    ) -> int:
        if variable.default_value is not None:
            return variable.default_value
        return variable.options[0]

    def value_to_native(self, variable: EnumVariable, value: str | int):
        if isinstance(value, str):
            return variable.options.index(value)
        return value

    def native_to_value(self, variable: EnumVariable, value: str | int):
        if isinstance(value, int):
            return variable.options[value]
        return value

    def ca_pvspec(self, variable: EnumVariable):
        return {
            "type": "enum",
            "enums": variable.options,
        }


def find_variable_handler(variable_type: type[Variable]) -> VariableHandler | None:
    VARIABLE_HANDLERS: dict[type[Variable], VariableHandler] = {
        ScalarVariable: ScalarVariableHandler(),
        IntVariable: ScalarVariableHandler(),
        NDVariable: NDVariableHandler(),
        BoolVariable: SimpleScalarHandler(),
        StrVariable: SimpleScalarHandler(),
        EnumVariable: EnumVariableHandler(),
    }
    if TORCH_AVAILABLE:
        VARIABLE_HANDLERS[TorchScalarVariable] = TorchScalarVariableHandler()
        VARIABLE_HANDLERS[TorchNDVariable] = NDVariableHandler()

    # Resolve using the class MRO so subclasses of supported variable types
    # automatically use their nearest matching base handler.
    for cls in variable_type.__mro__:
        handler = VARIABLE_HANDLERS.get(cls)
        if handler is not None:
            return handler

    return None
