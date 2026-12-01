def month_index(month: str) -> int:
    year, value = map(int, month.split("-"))
    if not 1 <= value <= 12:
        raise ValueError(f"Invalid month: {month}")
    return year * 12 + value - 1


def shift_month(month: str, offset: int) -> str:
    year, value = divmod(month_index(month) + offset, 12)
    return f"{year:04d}-{value + 1:02d}"


def month_range(start: str, end: str) -> list[str]:
    return [shift_month(start, i) for i in range(month_index(end) - month_index(start) + 1)]


def temporal_window(month: str, length: int) -> list[str]:
    if length < 1 or length % 2 == 0:
        raise ValueError("Window length must be positive and odd")
    return [shift_month(month, i) for i in range(-(length // 2), length // 2 + 1)]
