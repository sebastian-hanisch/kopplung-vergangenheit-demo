"""Gemeinsame Fixtures: die Mini-Instanzen, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import kpv_ring as RG  # noqa: E402


@pytest.fixture
def ring4():
    """Hard-Core-Ring mit 4 Plätzen, λ = 1, Heat-bath: 7 Belegungen (leer, vier einzelne, die Paare {0, 2} und {1, 3}); π = 1/7 je Belegung."""
    return RG.hard_core_ring(4, 1.0)


@pytest.fixture
def ring4_lam2():
    """Wie `ring4`, aber λ = 2: Z = 1 + 4·2 + 2·4 = 17, π = (1, 2, 2, 2, 2, 4, 4)/17."""
    return RG.hard_core_ring(4, 2.0)
