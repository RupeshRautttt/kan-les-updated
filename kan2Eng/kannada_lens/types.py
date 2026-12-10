from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TextLine:
    """One recognized passage. `text` may span several visual lines."""

    text: str
    box: tuple[int, int, int, int]
    confidence: float
    translation: str = ""
    label: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class OCRResult:
    lines: list[TextLine]
    width: int
    height: int
    engine: str
    elapsed_ms: int
