"""A tiny calculator module used as practice code for TestPilot.

It deliberately has no tests: the agent's job is to write them.
"""


def add(a: float, b: float) -> float:
    return a + b


def subtract(a: float, b: float) -> float:
    return a - b


def multiply(a: float, b: float) -> float:
    return a * b


def divide(a: float, b: float) -> float:
    """Divide a by b. Raises ZeroDivisionError when b is 0."""
    if b == 0:
        raise ZeroDivisionError("cannot divide by zero")
    return a / b


def power(base: float, exponent: int) -> float:
    """Raise base to an integer exponent (negative exponents allowed)."""
    if not isinstance(exponent, int):
        raise TypeError("exponent must be an int")
    return base ** exponent


def average(numbers: list[float]) -> float:
    """Arithmetic mean of a non-empty list."""
    if not numbers:
        raise ValueError("average() of empty list")
    return sum(numbers) / len(numbers)


def clamp(value: float, low: float, high: float) -> float:
    """Limit value to the inclusive range [low, high]."""
    if low > high:
        raise ValueError("low must be <= high")
    return max(low, min(value, high))
