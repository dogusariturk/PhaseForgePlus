"""Test cases for the presence penalty in phaseforgeplus.utils.presence."""

from pathlib import Path

import numpy as np
import pytest
from espei.utils import database_symbols_to_fit, unpack_piecewise

from phaseforgeplus.io import load_tdb
from phaseforgeplus.utils.presence import PresenceOptions, PresencePenalty

SYNTHETIC = Path(__file__).parent.joinpath("data/hinge_synthetic.tdb")
GAS_CONSTANT = 8.3145
CELL = {"T": 1000.0, "phase": "SPURIOUS", "sigma": 700.0, "confidence": 0.8, "against": ["SOLUTION"]}


def setup_synthetic(**symbols):
    """Return the synthetic database, its fit parameters and their values, with some values replaced."""
    db = load_tdb(SYNTHETIC)
    names = database_symbols_to_fit(db)
    values = {name: float(unpack_piecewise(db.symbols[name])) for name in names}
    return db, names, np.array([symbols.get(name, values[name]) for name in names])


def solution_at_half(theta, names):
    """Return the SOLUTION energy at x = 0.5 (the hull at the SPURIOUS formula, SOLUTION being convex)."""
    return GAS_CONSTANT * 1000.0 * np.log(0.5) + 0.25 * theta[names.index("VV0000")]


def central_differences(penalty, theta, step=1e-3):
    """Return the central-difference gradient of the penalty."""
    gradient = np.zeros(len(theta))
    for j in range(len(theta)):
        delta = np.zeros(len(theta))
        delta[j] = step * max(1.0, abs(theta[j]))
        gradient[j] = (penalty(theta + delta)[0] - penalty(theta - delta)[0]) / (2 * delta[j])
    return gradient


class TestPresencePenalty:
    """Unit tests of the penalty and its gradient."""

    def test_metastable_phase_matches_closed_form(self):
        """Test the penalty and gradient of a stoichiometric phase above a convex solution."""
        db, names, theta = setup_synthetic(VV0001=-5000.0)
        presence = PresencePenalty(db, names, [CELL], "W")
        distance = theta[names.index("VV0001")] - solution_at_half(theta, names)
        assert presence.distances(theta)[0]["hull_distance"] == pytest.approx(distance, rel=1e-6)
        scaled = (distance - 100.0) / 700.0
        penalty, gradient = presence(theta)
        assert penalty == pytest.approx(0.5 * 0.8 * scaled**2, rel=1e-6)
        assert gradient[names.index("VV0001")] == pytest.approx(0.8 * scaled / 700.0, rel=1e-6)
        assert gradient[names.index("VV0000")] == pytest.approx(-0.25 * 0.8 * scaled / 700.0, rel=1e-6)

    def test_gradient_matches_finite_differences(self):
        """Test the analytic gradient against central differences at a smooth point, with every other phase."""
        db, names, theta = setup_synthetic(VV0001=-5000.0, VV0002=-4000.0)
        cell = {key: value for key, value in CELL.items() if key != "against"}
        presence = PresencePenalty(db, names, [cell], "W")
        assert presence(theta)[0] > 0
        np.testing.assert_allclose(presence(theta)[1], central_differences(presence, theta), rtol=1e-5, atol=1e-10)

    def test_stable_phase_has_no_penalty(self):
        """Test that a phase below the hull of the others costs nothing."""
        db, names, theta = setup_synthetic()
        presence = PresencePenalty(db, names, [CELL], "W")
        assert presence.distances(theta)[0]["hull_distance"] < 0
        penalty, gradient = presence(theta)
        assert penalty == 0.0
        assert not gradient.any()
        assert presence.violations(theta) == []

    def test_kink_at_margin_has_one_sided_slopes(self):
        """Test the one-sided slopes where the hull distance crosses the margin: zero below, linear onset above."""
        db, names, theta = setup_synthetic()
        index = names.index("VV0001")
        theta[index] = solution_at_half(theta, names) + 100.0   # distance exactly at the margin
        presence = PresencePenalty(db, names, [CELL], "W")
        step = 1e-2
        up, down = theta.copy(), theta.copy()
        up[index] += step
        down[index] -= step
        assert presence(down)[0] == 0.0
        assert presence(up)[0] == pytest.approx(0.5 * 0.8 * (step / 700.0) ** 2, rel=1e-3)
        assert presence(up)[1][index] > 0 and presence(down)[1][index] == 0.0

    def test_rejects_solution_phase_and_bad_cells(self):
        """Test the validation of cells."""
        db, names, _ = setup_synthetic()
        with pytest.raises(NotImplementedError):
            PresencePenalty(db, names, [{"T": 1000.0, "phase": "SOLUTION", "sigma": 100.0}], "W")
        with pytest.raises(ValueError):
            PresencePenalty(db, names, [{**CELL, "sigma": 0.0}], "W")
        with pytest.raises(ValueError):
            PresencePenalty(db, names, [{**CELL, "x": 0.5}], "W")
        with pytest.raises(ValueError):
            PresencePenalty(db, names, [{**CELL, "against": ["SPURIOUS"]}], "W")

    def test_options_grid(self):
        """Test the composition grid: sorted, inside (0, 1), symmetric."""
        grid = PresenceOptions().grid()
        assert np.all(np.diff(grid) > 0) and grid[0] > 0 and grid[-1] < 1
        np.testing.assert_allclose(grid, 1 - grid[::-1], atol=1e-12)
