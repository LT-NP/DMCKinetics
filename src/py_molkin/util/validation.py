from math import isfinite
from numbers import Integral, Real


def _is_integer(value):
    """Return whether ``value`` is a non-boolean integer scalar."""
    return isinstance(value, Integral) and not isinstance(value, bool)


def _is_real(value):
    """Return whether ``value`` is a non-boolean real-number scalar."""
    return isinstance(value, Real) and not isinstance(value, bool)


def _validate_bounds(
    value,
    *,
    name,
    minimum,
    maximum,
    strict_minimum,
    strict_maximum,
):
    """Validate optional lower and upper bounds for a numeric value."""
    if minimum is not None:
        below_minimum = value <= minimum if strict_minimum else value < minimum
        if below_minimum:
            operator = ">" if strict_minimum else ">="
            raise ValueError(f"{name} must be {operator} {minimum}; got {value}.")

    if maximum is not None:
        above_maximum = value >= maximum if strict_maximum else value > maximum
        if above_maximum:
            operator = "<" if strict_maximum else "<="
            raise ValueError(f"{name} must be {operator} {maximum}; got {value}.")


def _validate_integer(
    value,
    *,
    name="value",
    minimum=None,
    maximum=None,
    strict_minimum=False,
    strict_maximum=False,
):
    """Validate and return a non-boolean integer scalar.

    ``minimum`` and ``maximum`` are optional inclusive bounds. Set the
    corresponding ``strict_*`` flag to use an exclusive bound instead.
    A bound of ``None`` means that no constraint is applied on that side.
    """
    if not _is_integer(value):
        raise TypeError(f"{name} must be an integer; got {type(value).__name__}.")

    value = int(value)
    _validate_bounds(
        value,
        name=name,
        minimum=minimum,
        maximum=maximum,
        strict_minimum=strict_minimum,
        strict_maximum=strict_maximum,
    )
    return value


def _validate_real(
    value,
    *,
    name="value",
    minimum=None,
    maximum=None,
    strict_minimum=False,
    strict_maximum=False,
):
    """Validate and return a finite, non-boolean real-number scalar.

    Integers are valid real numbers and are normalized to ``float``. ``minimum``
    and ``maximum`` are optional inclusive bounds; the corresponding
    ``strict_*`` flag makes a bound exclusive. A bound of ``None`` means that
    no constraint is applied on that side.
    """
    if not _is_real(value):
        raise TypeError(f"{name} must be a real number; got {type(value).__name__}.")

    value = float(value)
    if not isfinite(value):
        raise ValueError(f"{name} must be finite; got {value}.")

    _validate_bounds(
        value,
        name=name,
        minimum=minimum,
        maximum=maximum,
        strict_minimum=strict_minimum,
        strict_maximum=strict_maximum,
    )
    return value
