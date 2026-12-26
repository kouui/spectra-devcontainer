"""Unit tests for the ``help_`` object printer.

Values without ``__dict__`` (None, numpy scalars, Path, ...) cannot be expanded
like a struct, so they must be printed as a leaf instead of being recursed into.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from spectra.Struct.Container.SEquil import SE_Params_Container
from spectra.Util.HelpUtil import help_


def _body_(capsys, obj) -> list[str]:
    """Printed lines below the 3-line table header."""
    help_(obj)
    return capsys.readouterr().out.splitlines()[3:]


@pytest.mark.parametrize(
    ("value", "type_name", "text"),
    [
        (None, "NoneType", "None"),
        (np.int64(3), "int64", "3"),
        (np.float32(1.5), "float32", "1.5"),
        (np.bool_(True), "bool", "True"),
        (Path("a.conf"), type(Path()).__name__, "a.conf"),
        ({1}, "set", "{1}"),
    ],
)
def test_attribute_without_dict_is_one_line(capsys, value, type_name, text):
    body = _body_(capsys, SimpleNamespace(x=value, last=1))
    assert len(body) == 3
    assert body[1].split() == ["|-", "x", type_name, "v:", text]
    # the attributes after the leaf are still printed
    assert body[2].split() == ["|-", "last", "int", "v:", "1"]


def test_struct_with_none_default(capsys):
    body = _body_(capsys, SE_Params_Container())
    assert body[1].split() == ["|-", "Tr", "NoneType", "v:", "None"]
    assert body[2].split() == ["|-", "doppler_shift_continuum", "bool", "v:", "False"]


def test_long_value_is_truncated_to_one_line(capsys):
    body = _body_(capsys, SimpleNamespace(x=set(range(1000))))
    assert len(body) == 2
    assert body[1].endswith("...")
    assert len(body[1]) < 120


def test_top_level_array_shows_shape_not_content(capsys):
    body = _body_(capsys, np.zeros((200, 3)))
    assert body[0] == "ndarray"
    assert len(body) == 2
    assert body[1].split() == ["|-", "float64", "s:", "(200,", "3)"]


def test_top_level_struct_array_lists_fields(capsys):
    body = _body_(capsys, np.zeros(2, dtype=[("w0", "f8"), ("idxI", "i8")]))
    assert body[1].split() == ["|-", "struct", "array", "s:", "(2,)"]
    assert body[2].split() == ["|-", "w0", "float64", "s:", "(2,)"]
    assert body[3].split() == ["|-", "idxI", "int64", "s:", "(2,)"]


@pytest.mark.parametrize(("obj", "text"), [(None, "None"), (3, "3"), ([1, 2], "[1, 2]")])
def test_top_level_plain_value(capsys, obj, text):
    body = _body_(capsys, obj)
    assert len(body) == 2
    assert body[1].endswith(f"v: {text}")


@pytest.mark.parametrize(
    ("value", "text"), [("abc", "abc"), ("0123456789", "0123456789"), ("0123456789a", "0123456789...")]
)
def test_only_long_strings_are_truncated(capsys, value, text):
    body = _body_(capsys, SimpleNamespace(x=value))
    assert body[1].split() == ["|-", "x", "str", "v:", text]


def test_nested_struct_is_still_expanded(capsys):
    body = _body_(capsys, SimpleNamespace(inner=SimpleNamespace(a=1)))
    assert body[-1].split() == ["|-", "a", "int", "v:", "1"]
