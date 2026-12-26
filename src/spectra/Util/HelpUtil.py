# -------------------------------------------------------------------------------
# function definition to "help" a python object
# -------------------------------------------------------------------------------

import enum as _enum

import numpy as _numpy

from ..ImportAll import *

_LENGTH_BAR = 90
_LENGTH_NAME = 25
_LENGTH_TYPE = 35
_LENGTH_VLS = 15
_LENGTH_SPACE = 2
_STR_PRINT_MAX_LENGTH = 10
_VALUE_PRINT_MAX_LENGTH = 40

_SEP_LINE = "-" * _LENGTH_BAR + "\n"


def format_type_tuple_list_(vtype_name: T_STR, value: T_LIST | T_TUPLE) -> T_STR:

    if len(value) == 0:
        return f"{vtype_name} of empty"

    is_single_type = True

    type0 = type(value[0])
    for val in value[1:]:
        if not isinstance(val, type0):
            is_single_type = False
            break

    if is_single_type:
        return f"{vtype_name} of {type0.__name__}"
    else:
        return f"{vtype_name} of Any"


def format_type_dict_(vtype_name: T_STR, value: T_DICT) -> T_STR:

    if len(value) == 0:
        return f"{vtype_name} of empty"

    # Peel the first pair so the reference types are plain ``type`` (not
    # ``type | None``) for the isinstance checks below. (Previously the code
    # tried `for i, (key, val) in value.items()` which never iterated.)
    items_iter = iter(value.items())
    key0, val0 = next(items_iter)
    kt0 = type(key0)
    vt0 = type(val0)

    is_single_type = True
    for key, val in items_iter:
        if not isinstance(key, kt0):
            is_single_type = False
            break
        if not isinstance(val, vt0):
            is_single_type = False
            break

    if is_single_type:
        return f"{vtype_name}:{kt0}->{vt0}"
    else:
        return f"{vtype_name}:Any->Any"


def _prefix_(level: T_INT) -> T_STR:

    return " " * 2 * level + "|- "


def format_struct_array_(arr: T_ARRAY, level: T_INT) -> T_STR:

    prefix = _prefix_(level)
    dtype = arr.dtype
    s = ""
    if dtype.names is None:
        return s
    for field_name in dtype.names:
        s += f"{prefix + ' ' + field_name:{_LENGTH_NAME}s}{' ' * _LENGTH_SPACE}"
        s += f"{arr[field_name].dtype.name:{_LENGTH_TYPE}s}{' ' * _LENGTH_SPACE}"
        s += f"s: {arr[field_name].shape}\n"

    return s


def _format_plain_value_(value: T_ANY) -> T_STR:

    # str() of an arbitrary object may span several lines, which would break the table
    text = " ".join(str(value).split())
    if len(text) > _VALUE_PRINT_MAX_LENGTH:
        text = text[:_VALUE_PRINT_MAX_LENGTH] + "..."
    return f"v: {text}\n"


def _format_top_level_plain_(obj: T_ANY) -> T_STR:

    s = f"{_prefix_(0):{_LENGTH_NAME}s}{' ' * _LENGTH_SPACE}"
    if not isinstance(obj, _numpy.ndarray):
        return s + f"{type(obj).__name__:{_LENGTH_TYPE}s}{' ' * _LENGTH_SPACE}" + _format_plain_value_(obj)

    dtype_name = obj.dtype.name if obj.dtype.fields is None else "struct array"
    s += f"{dtype_name:{_LENGTH_TYPE}s}{' ' * _LENGTH_SPACE}"
    s += f"s: {obj.shape}\n"
    return s + format_struct_array_(obj, 1)


def _help_attribute_(obj: T_ANY, level: T_INT):  # noqa: C901

    prefix = _prefix_(level)

    s = ""
    if level == 0:
        s += _SEP_LINE
        s += f"{'name':<{_LENGTH_NAME}s}{' ' * _LENGTH_SPACE}{'type':<{_LENGTH_TYPE}s}{' ' * _LENGTH_SPACE}{'value/len/shape':{_LENGTH_VLS}s}\n"
        s += _SEP_LINE
    s += f"{' ' * (len(prefix) - 3)}{type(obj).__name__}\n"
    print(s, end="")

    # Only the top-level object can get here without attributes to expand: nested
    # ones are printed as a leaf below. ndarray is checked explicitly because its
    # subclasses do have a (useless) __dict__.
    if isinstance(obj, _numpy.ndarray) or not hasattr(obj, "__dict__"):
        print(_format_top_level_plain_(obj), end="")
        return

    attrs = vars(obj)

    for name, value in attrs.items():
        vtype = type(value)

        # ignore double under variables
        if len(name) > 2 and name[:2] == "__":
            continue

        s = f"{prefix + name:{_LENGTH_NAME}s}{' ' * _LENGTH_SPACE}"

        # if isinstance( type(value), _enum.EnumMeta ):
        if isinstance(value, _enum.IntEnum):
            s += f"{vtype.__name__:{_LENGTH_TYPE}s}{' ' * _LENGTH_SPACE}"
            s += f"v: {value.name}\n"

        elif isinstance(value, (int, float, complex, bool)):
            s += f"{vtype.__name__:{_LENGTH_TYPE}s}{' ' * _LENGTH_SPACE}"
            s += f"v: {value}\n"

        elif isinstance(value, str):
            s += f"{vtype.__name__:{_LENGTH_TYPE}s}{' ' * _LENGTH_SPACE}"
            if len(value) > _STR_PRINT_MAX_LENGTH:
                s += f"    v: {value[:_STR_PRINT_MAX_LENGTH] + '...'}\n"
            else:
                s += f"    v: {value}\n"

        elif isinstance(value, (tuple, list)):
            s += f"{format_type_tuple_list_(vtype.__name__, value):{_LENGTH_TYPE}s}{' ' * _LENGTH_SPACE}"
            s += f"l: {len(value)}\n"

        elif isinstance(value, dict):
            s += f"{format_type_dict_(vtype.__name__, value):{_LENGTH_TYPE}s}{' ' * _LENGTH_SPACE}"
            s += f"l: {len(value)}\n"

        elif isinstance(value, _numpy.ndarray):
            # normal array
            if value.dtype.fields is None:
                s += f"{'ndarray':{_LENGTH_TYPE}s}{' ' * _LENGTH_SPACE}"
                s += f"s: {value.shape}\n"
            # structured array
            else:
                s += f"{'struct array':{_LENGTH_TYPE}s}{' ' * _LENGTH_SPACE}"
                s += f"s: {value.shape}\n"
                # print arributes
                s += format_struct_array_(value, level + 1)

        # None, numpy scalar, Path, ...: without __dict__ there is nothing to recurse into
        elif not hasattr(value, "__dict__"):
            s += f"{vtype.__name__:{_LENGTH_TYPE}s}{' ' * _LENGTH_SPACE}"
            s += _format_plain_value_(value)

        # class/struct
        else:
            print(s)
            _help_attribute_(value, level + 1)
            continue

        print(s, end="")


def help_(obj: T_ANY):

    _help_attribute_(obj, 0)
