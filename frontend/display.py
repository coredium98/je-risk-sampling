r"""One visible representation for text shown to the auditor.

Kept identical to ``jerisk.sampling.working_paper.visible_text`` (the frontend image does not
install ``jerisk``; tests/test_working_paper.py compares the two), so the HTML table and the
downloaded working paper show a value the same way. A backslash is shown as \\, newline,
carriage return and tab as \n, \r and \t, and any other control, format or line/paragraph
separator character as \u{XXXX}. HTML escaping is left to Jinja's autoescape.
"""

import unicodedata

_VISIBLE_ESCAPES = {"\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}
_HIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp"})


def visible_text(value: object) -> str:
    """``value`` as text in which every character is visible and no two values look alike."""
    out = []
    for char in str(value):
        if char in _VISIBLE_ESCAPES:
            out.append(_VISIBLE_ESCAPES[char])
        elif unicodedata.category(char) in _HIDDEN_CATEGORIES:
            out.append(f"\\u{{{ord(char):04X}}}")
        else:
            out.append(char)
    return "".join(out)
