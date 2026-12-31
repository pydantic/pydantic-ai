"""Zero-dependency validator for standard five-field cron expressions."""

from __future__ import annotations

from dataclasses import dataclass

MAX_CRON_CHARS = 256

_MONTH_NAMES: dict[str, int] = {
    'JAN': 1,
    'FEB': 2,
    'MAR': 3,
    'APR': 4,
    'MAY': 5,
    'JUN': 6,
    'JUL': 7,
    'AUG': 8,
    'SEP': 9,
    'OCT': 10,
    'NOV': 11,
    'DEC': 12,
}

_DOW_NAMES: dict[str, int] = {
    'SUN': 0,
    'MON': 1,
    'TUE': 2,
    'WED': 3,
    'THU': 4,
    'FRI': 5,
    'SAT': 6,
}

_MAX_DAYS_IN_MONTH: dict[int, int] = {
    1: 31,
    2: 29,
    3: 31,
    4: 30,
    5: 31,
    6: 30,
    7: 31,
    8: 31,
    9: 30,
    10: 31,
    11: 30,
    12: 31,
}


@dataclass(frozen=True)
class _FieldSpec:
    minimum: int
    maximum: int
    names: dict[str, int] | None = None
    step_maximum: int | None = None

    @property
    def effective_step_max(self) -> int:
        return self.maximum if self.step_maximum is None else self.step_maximum


_FIELDS: tuple[_FieldSpec, ...] = (
    _FieldSpec(0, 59),
    _FieldSpec(0, 23),
    _FieldSpec(1, 31),
    _FieldSpec(1, 12, _MONTH_NAMES),
    # `croniter` expands `base/step` and `*/step` on day-of-week over 0..6 (not 0..7).
    _FieldSpec(0, 7, _DOW_NAMES, step_maximum=6),
)


class CronError(ValueError):
    """Base error raised for an invalid five-field cron expression."""


class CronSyntaxError(CronError):
    """Raised when a cron expression is syntactically invalid or uses unsupported extensions."""


class CronStepError(CronSyntaxError):
    """Raised when a cron step produces fewer than two values in its field."""


class ImpossibleCronDateError(CronError):
    """Raised when a cron expression's day-of-month and month combination can never occur."""


def _parse_atom(token: str, spec: _FieldSpec) -> int:
    if not token:
        raise CronSyntaxError('Empty cron atom.')
    if token.isdigit():
        value = int(token)
    elif spec.names is not None and token.upper() in spec.names:
        value = spec.names[token.upper()]
    else:
        raise CronSyntaxError(f'Invalid cron value {token!r}.')
    if value < spec.minimum or value > spec.maximum:
        raise CronSyntaxError(f'Cron value {value} out of range {spec.minimum}..{spec.maximum}.')
    return value


def _parse_step(raw_step: str, spec: _FieldSpec) -> int:
    if not raw_step or not raw_step.isdigit():
        raise CronSyntaxError(f'Invalid cron step {raw_step!r}.')
    step = int(raw_step)
    span = spec.effective_step_max - spec.minimum + 1
    if step < 1 or step > span:
        raise CronSyntaxError(f'Cron step {step} out of range 1..{span}.')
    return step


def _parse_base(base: str, spec: _FieldSpec, *, has_step: bool) -> tuple[int, int]:
    if base == '*':
        return spec.minimum, spec.effective_step_max if has_step else spec.maximum
    if '-' in base:
        parts = base.split('-')
        if len(parts) != 2:
            raise CronSyntaxError(f'Invalid cron range {base!r}.')
        start = _parse_atom(parts[0], spec)
        end = _parse_atom(parts[1], spec)
        # Strict `start < end`: `croniter` treats equal-ended ranges like `1-1` as the entire cycle.
        if start >= end:
            raise CronSyntaxError(f'Non-ascending or degenerate cron range {base!r}.')
        return start, end
    value = _parse_atom(base, spec)
    if has_step:
        if value > spec.effective_step_max:
            raise CronSyntaxError(f'Cron step base {value} exceeds {spec.effective_step_max}.')
        return value, spec.effective_step_max
    return value, value


def _parse_item(item: str, spec: _FieldSpec) -> set[int]:
    if not item:
        raise CronSyntaxError('Empty list item in cron field.')
    parts = item.split('/')
    if len(parts) > 2:
        raise CronSyntaxError(f'Multiple steps in cron item {item!r}.')
    has_step = len(parts) == 2
    step = _parse_step(parts[1], spec) if has_step else 1
    start, end = _parse_base(parts[0], spec, has_step=has_step)
    # Require a stepped expression to yield at least two values (`croniter` wraps single-value steps like `59/5`).
    if has_step and start + step > end:
        raise CronStepError(f'Cron step {step} yields only one value in {item!r}.')
    return set(range(start, end + 1, step))


def _parse_field(raw: str, spec: _FieldSpec) -> set[int]:
    values: set[int] = set()
    for item in raw.split(','):
        values.update(_parse_item(item, spec))
    return values


def validate_cron(expression: str) -> None:
    """Validate a standard five-field cron expression.

    Accepts numbers, month/weekday names (`JAN`-`DEC`, `SUN`-`SAT`, `0`/`7` for Sunday), `*`,
    comma-separated lists, strictly ascending ranges (`start < end`), and positive steps (`/N`)
    that produce at least two values. Rejects non-standard extensions (`@daily`, `L`, `#`, `?`,
    `R`), degenerate/descending ranges, overlong or multi-line input, and impossible calendar
    dates (such as February 30 or April 31, which `croniter` also rejects even when day-of-week
    is restricted).

    Raises `CronSyntaxError` for syntax errors or `ImpossibleCronDateError` for impossible dates.
    """
    if (
        not expression
        or len(expression) > MAX_CRON_CHARS
        or not expression.isascii()
        or '\n' in expression
        or '\r' in expression
    ):
        raise CronSyntaxError(f'Invalid cron expression {expression!r}.')
    parts = expression.split()
    if len(parts) != 5:
        raise CronSyntaxError(f'Expected 5 cron fields, got {len(parts)}.')
    parsed = [_parse_field(raw, spec) for raw, spec in zip(parts, _FIELDS, strict=True)]
    dom_values, month_values = parsed[2], parsed[3]
    if not any(day <= _MAX_DAYS_IN_MONTH[month] for day in dom_values for month in month_values):
        raise ImpossibleCronDateError(f'{expression!r} matches no valid calendar date.')
