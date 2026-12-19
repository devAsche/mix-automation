"""Ledger discipline for v11.2: no unregistered numeric literals outside constants.py."""

from __future__ import annotations

import ast
from pathlib import Path

from mix_automation.v11_2 import constants as K

PKG = Path(__file__).resolve().parents[1] / "src" / "mix_automation" / "v11_2"
EXEMPT = {"constants.py"}


def _numeric_literals(tree: ast.AST) -> list[tuple[int, float]]:
    found: list[tuple[int, float]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            found.append((node.lineno, float(node.value)))
    return found


def test_no_unregistered_numeric_literals() -> None:
    offenders: list[str] = []
    for path in sorted(PKG.glob("*.py")):
        if path.name in EXEMPT:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for lineno, val in _numeric_literals(tree):
            if val in K.TRIVIAL_LITERALS:
                continue
            offenders.append(f"{path.name}:{lineno} literal {val!r}")
    assert not offenders, "register these in v11_2/constants.py:\n" + "\n".join(offenders)


def test_ledger_covers_every_public_constant() -> None:
    public = {n for n in dir(K) if n.isupper() and not n.startswith("_")}
    meta = {"LEDGER", "DERIVATIONS", "TRIVIAL_LITERALS"}
    missing = sorted(public - meta - set(K.LEDGER))
    assert not missing, f"constants without a ledger entry: {missing}"
    for name, entry in K.LEDGER.items():
        assert getattr(K, name) == entry.value
        assert entry.layer in ("P", "D", "A", "E")
        assert entry.rationale.strip(), name


def test_sii_importance_sums_to_one() -> None:
    assert abs(sum(K.SII_THIRD_OCT_IMPORTANCE) - 1.0) < 1e-9
    assert len(K.SII_THIRD_OCT_IMPORTANCE) == len(K.SII_THIRD_OCT_CENTERS_HZ)
