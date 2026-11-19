from dataclasses import dataclass


@dataclass(frozen=True)
class Block:
    text: str
    kind: str = "paragraph"

    @property
    def not_assessed(self) -> bool:
        return self.kind != "paragraph"


def segment(document: str) -> tuple[Block, ...]:
    return tuple(Block(line.strip()) for line in document.splitlines() if line.strip())


def normalize(text: str) -> str:
    return text
