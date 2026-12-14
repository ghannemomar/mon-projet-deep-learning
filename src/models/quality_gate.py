"""Porte de qualité : un nouveau modèle ne passe en production que s'il fait au moins aussi bien."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Decision:
    promote: bool
    reason: str
    candidate: float | None
    production: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def decide(
    candidate: float | None,
    production: float | None,
    min_improvement: float = 0.0,
    onnx_ok: bool = True,
    force: bool = False,
) -> Decision:
    """Compare la métrique de validation du candidat à celle du modèle en production."""
    if force:
        return Decision(True, "promotion forcée manuellement", candidate, production)
    if candidate is None:
        return Decision(False, "métrique du candidat absente", candidate, production)
    if not onnx_ok:
        return Decision(False, "l'export ONNX dégrade trop la précision", candidate, production)
    if production is None:
        return Decision(True, "aucun modèle en production", candidate, production)
    if candidate >= production + min_improvement:
        return Decision(
            True, f"candidat {candidate:.4f} >= production {production:.4f}", candidate, production
        )
    return Decision(False, f"candidat {candidate:.4f} < production {production:.4f}", candidate, production)
