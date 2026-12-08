"""No module may define the same top-level name twice.

7 Dec 2026: a display formatter was added to index_fno as `_num`, a name the module already
used for its NSE number parser. The later definition silently replaced the parser, the live
capture writer picked it up on a code reload, and for ~7 minutes it wrote text like "+25.9k"
into the futures logs (and the chain parser crashed, leaving a gap). Python allows the
redefinition without a word, so this test is the guard.
"""
import ast
import collections
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / "eqbtst"


@pytest.mark.parametrize("path", sorted(PKG.glob("*.py")), ids=lambda p: p.name)
def test_no_top_level_name_defined_twice(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = collections.Counter(
        n.name for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))
    dup = {k: v for k, v in names.items() if v > 1}
    assert not dup, f"{path.name} defines these more than once: {dup}"
