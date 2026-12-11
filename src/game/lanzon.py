"""Lanzón Monolítico central: acumula la energía de rumores hacia el Puma Ancestral."""

from __future__ import annotations


class LanzonMonolith:
    """Núcleo central alimentado por criaturas corruptas y dioses activos."""

    def __init__(self, max_charge: float = 100.0) -> None:
        self.charge = 0.0
        self.max_charge = max_charge
        self.triggered_puma = False

    @property
    def ratio(self) -> float:
        return min(1.0, self.charge / self.max_charge)

    def feed(self, amount: float) -> bool:
        """Suma energía al Lanzón. Devuelve True en el instante en que alcanza el 100 %."""
        if self.triggered_puma or amount <= 0.0:
            return False
        self.charge = min(self.max_charge, self.charge + amount)
        if self.charge >= self.max_charge:
            self.triggered_puma = True
            return True
        return False
