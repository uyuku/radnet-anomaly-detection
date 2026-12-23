r"""
LaTeX formulas as native Word equations (Office Math Markup).

Covers the commands used in the report: \frac, sub- and superscripts, \sum with limits, \left( \right),
\text, \mathbf, \hat, \bar, Greek letters and aligned lines. An unknown command stops the build.
"""

from __future__ import annotations

import re
from xml.sax.saxutils import escape

MATH_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"

SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "varepsilon": "ε", "epsilon": "ε", "lambda": "λ", "sigma": "σ", "mu": "μ", "tau": "τ", "pi": "π",
    "Delta": "Δ", "Omega": "Ω", "Phi": "Φ", "cdot": "·", "times": "×", "le": "≤", "ge": "≥", "in": "∈", "approx": "≈", "neq": "≠", "to": "→", "pm": "±", "|": "‖",
    "{": "{", "}": "}", ",": "\u2009", ";": "\u2005", "quad": "\u2003", "qquad": "\u2003\u2003", " ": " ", "%": "%",
}
SPACE = "\ue010"  # stands for a space inside \text while the formula is split into tokens
FUNCTIONS = {"max", "min", "ln", "exp"}
TOKEN = re.compile(r"\\[A-Za-z]+|\\.|[{}^_&]|\s+|.", re.S)


def _run(text: str, style: str = "i") -> str:
    """One math run: style i (italic), p (upright) or b (bold)."""
    return f'<m:r><m:rPr><m:sty m:val="{style}"/></m:rPr><w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr><m:t xml:space="preserve">{escape(text)}</m:t></m:r>'


class _Parser:
    def __init__(self, latex: str) -> None:
        latex = re.sub(r"\\text\{[^{}]*\}", lambda m: m.group().replace(" ", SPACE), latex)
        self.tokens = [t for t in TOKEN.findall(latex) if not t.isspace()]
        self.pos = 0

    def peek(self) -> str:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else ""

    def take(self) -> str:
        token = self.peek()
        self.pos += 1
        return token

    def raw_group(self) -> str:
        """Text of a {...} group without interpreting it."""
        if self.take() != "{":
            raise ValueError("Expected { in formula")
        out = []
        while self.peek() != "}":
            out.append(self.take())
        self.take()
        return "".join(out).replace(SPACE, " ")

    def argument(self) -> str:
        """The next group or single symbol."""
        if self.peek() == "{":
            self.take()
            out = self.sequence("}")
            self.take()
            return out
        return self.atom()

    def sequence(self, *end: str) -> str:
        out = []
        while self.peek() and self.peek() not in end:
            out.append(self.scripted(end))
        return "".join(out)

    def scripts(self) -> tuple[str, str]:
        sub = sup = ""
        while self.peek() in ("_", "^"):
            if self.take() == "_":
                sub = self.argument()
            else:
                sup = self.argument()
        return sub, sup

    def scripted(self, end: tuple[str, ...]) -> str:
        """One symbol with its sub- and superscripts. A sum takes the rest of the line as its operand."""
        if self.peek() == "\\sum":
            self.take()
            sub, sup = self.scripts()
            hide = ("" if sub else '<m:subHide m:val="1"/>') + ("" if sup else '<m:supHide m:val="1"/>')
            operand = self.sequence(*end)
            return (
                f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/>{hide}</m:naryPr>'
                f"<m:sub>{sub}</m:sub><m:sup>{sup}</m:sup><m:e>{operand}</m:e></m:nary>"
            )
        base = self.atom()
        sub, sup = self.scripts()
        if sub and sup:
            return f"<m:sSubSup><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>"
        if sub:
            return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"
        if sup:
            return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"
        return base

    def atom(self) -> str:
        token = self.take()
        if token == "{":
            self.pos -= 1
            return self.argument()
        if not token.startswith("\\"):
            return _run("\u2212" if token == "-" else token, "i" if token.isalpha() else "p")
        name = token[1:]
        if name == "frac":
            return f"<m:f><m:num>{self.argument()}</m:num><m:den>{self.argument()}</m:den></m:f>"
        if name == "left":
            begin = self.take()
            inner = self.sequence("\\right")
            self.take()
            return f'<m:d><m:dPr><m:begChr m:val="{escape(begin)}"/><m:endChr m:val="{escape(self.take())}"/></m:dPr><m:e>{inner}</m:e></m:d>'
        if name in ("hat", "bar"):
            mark = "\u0302" if name == "hat" else "\u0304"
            return f'<m:acc><m:accPr><m:chr m:val="{mark}"/></m:accPr><m:e>{self.argument()}</m:e></m:acc>'
        if name == "text":
            return _run(self.raw_group(), "p")
        if name == "mathbf":
            return _run(self.raw_group(), "b")
        if name in FUNCTIONS:
            return _run(name, "p")
        if name in SYMBOLS:
            return _run(SYMBOLS[name], "p" if not SYMBOLS[name].isalpha() or SYMBOLS[name].isupper() else "i")
        raise ValueError(f"Formula command not supported: {token}")


def equation_lines(latex: str) -> list[str]:
    """One <m:oMath> element per line of the formula."""
    body = re.sub(r"\\(begin|end)\{aligned\}", "", latex)
    lines = [line.replace("&", "") for line in re.split(r"\\\\", body)]
    return [f"<m:oMath>{_Parser(line).sequence()}</m:oMath>" for line in lines if line.strip()]
