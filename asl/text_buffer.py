"""Small text-buffer helper used by the webcam application."""


class TextBuffer:
    def __init__(self) -> None:
        self._text = ""

    @property
    def value(self) -> str:
        return self._text

    def append_letter(self, letter: str) -> None:
        if len(letter) != 1 or not letter.isalnum():
            raise ValueError("append_letter expects one alphanumeric character")
        self._text += letter.upper()

    def add_space(self) -> None:
        if self._text and not self._text.endswith(" "):
            self._text += " "

    def backspace(self) -> None:
        self._text = self._text[:-1]

    def clear(self) -> None:
        self._text = ""
