"""One-sided presence penalty on stoichiometric phases that are observed stable in a binary system.

The mirror of the hinge penalty in ``phaseforgeplus.utils.hinge``: the hinge keeps a phase that is observed absent above
the supporting line, this penalty keeps a phase that is observed present on the lower convex hull. Each cell names one
stoichiometric phase ``p`` observed at a temperature. Its hull distance is

``d = G_p(x_p) - H(x_p)``,

where ``x_p`` is the composition of its formula and ``H`` is the lower convex hull, at the cell temperature, of the other
phases (all other phases of the database unless the cell names them), each sampled on a fixed set of configurations. ``d``
is negative when ``p`` is stable, zero when it touches the hull and positive when it lies above it. The penalty is
``P = 0.5 * sum(conf * (max(0, d - margin) / sigma) ** 2)``, so a phase within ``margin`` of the hull costs nothing.

Energies are in J per mole of atoms and ``P`` is in negative log-likelihood units. As the configuration sets are fixed,
``H(x_p)`` is the interpolation between the two hull vertices that bracket ``x_p`` and the gradient with respect to the
fit parameters follows from the envelope theorem at those vertices. It is the exact derivative of the discretized
function, which has kinks where the bracketing vertices change and where ``d`` crosses ``margin``. Those two operations
are ``_bracket`` and ``_presence_term``.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from pycalphad import Database

from phaseforgeplus.utils.hinge import _VACANCY, HingeOptions, _PhaseEnergy

__all__ = ["PresenceCell", "PresenceOptions", "PresencePenalty"]

_EPS = 1e-12
_MAX_END_WIDTH = 0.5  # end windows must stay below the middle of the composition range


@dataclass(frozen=True)
class PresenceOptions:
    """Settings of the presence penalty.

    Attributes:
        margin (float): Largest hull distance without penalty, in J/mol of atoms.
        grid_points (int): Uniform composition points of a solution phase on ``[end_width, 1 - end_width]``.
        end_points (int): Geometric composition points of a solution phase on ``[x_min, end_width]`` and its mirror.
        end_width (float): Width in mole fraction of the geometric end grids.
        x_min (float): Smallest mole fraction of either element in the composition grid.
        fixed_x_step (float): Site-fraction step on the free sublattices at fixed composition (as ``HingeOptions``).
        vacancy_cap (float): Largest vacancy site fraction on the free sublattices (as ``HingeOptions``).
    """

    margin: float = 100.0
    grid_points: int = 961
    end_points: int = 60
    end_width: float = 0.02
    x_min: float = 1e-6
    fixed_x_step: float = 0.05
    vacancy_cap: float = 0.4

    def __post_init__(self) -> None:
        """Check the settings."""
        if not (math.isfinite(self.margin) and self.margin >= 0):
            raise ValueError(f"margin must be finite and non-negative, got {self.margin}")
        if self.grid_points < 2 or self.end_points < 2:
            raise ValueError("grid_points and end_points must be at least 2")
        if not 0 < self.x_min < self.end_width < _MAX_END_WIDTH:
            raise ValueError(f"need 0 < x_min < end_width < 0.5, got {self.x_min}, {self.end_width}")

    def grid(self) -> np.ndarray:
        """Return the composition grid of the solution phases."""
        low = np.geomspace(self.x_min, self.end_width, self.end_points)
        middle = np.linspace(self.end_width, 1 - self.end_width, self.grid_points)
        return np.unique(np.concatenate([low, middle, 1 - low[::-1]]))


@dataclass(frozen=True)
class PresenceCell:
    """A temperature at which a stoichiometric phase is observed present.

    Attributes:
        temperature (float): Temperature in K.
        phase (str): The stoichiometric phase observed present.
        sigma (float): Scale in J/mol of atoms.
        confidence (float): Non-negative weight of the cell.
        against (tuple[str, ...] | None): Phases whose lower hull ``p`` must touch. All other phases when None.
    """

    temperature: float
    phase: str
    sigma: float
    confidence: float = 1.0
    against: tuple[str, ...] | None = None

    @classmethod
    def from_mapping(cls, cell: Mapping) -> "PresenceCell":
        """Build a cell from a mapping with keys T, phase, sigma and optionally confidence, against.

        Args:
            cell (Mapping): The cell description.

        Returns:
            PresenceCell: The cell.

        Raises:
            ValueError: If a key is missing or unknown.
        """
        required, optional = {"T", "phase", "sigma"}, {"confidence", "against"}
        if missing := required - cell.keys():
            raise ValueError(f"cell {dict(cell)} is missing {sorted(missing)}")
        if unknown := cell.keys() - required - optional:
            raise ValueError(f"cell {dict(cell)} has unknown keys {sorted(unknown)}")
        against = cell.get("against")
        return cls(
            temperature=float(cell["T"]),
            phase=str(cell["phase"]),
            sigma=float(cell["sigma"]),
            confidence=float(cell.get("confidence", 1.0)),
            against=None if against is None else tuple(against),
        )


def _lower_hull(xs: np.ndarray, gs: np.ndarray) -> np.ndarray:
    """Return the indices of the lower convex hull vertices of points (xs, gs), in increasing x."""
    order = np.lexsort((gs, xs))
    keep = np.r_[True, np.diff(xs[order]) > _EPS]  # lowest energy at each composition
    order = order[keep]
    hull: list[int] = []
    for k in order:
        while len(hull) >= 2:
            i, j = hull[-2], hull[-1]
            if (xs[j] - xs[i]) * (gs[k] - gs[i]) - (gs[j] - gs[i]) * (xs[k] - xs[i]) <= 0:
                hull.pop()
            else:
                break
        hull.append(int(k))
    return np.array(hull, int)


def _bracket(xs: np.ndarray, hull: np.ndarray, x: float) -> tuple[int, int, float]:
    """Return the hull vertices that bracket x and the interpolation weight of the second one."""
    hx = xs[hull]
    if not hx[0] - _EPS <= x <= hx[-1] + _EPS:
        raise ValueError(f"composition {x} is outside the sampled hull [{hx[0]}, {hx[-1]}]")
    j = int(np.clip(np.searchsorted(hx, x), 1, len(hx) - 1))
    i = j - 1
    weight = (x - hx[i]) / (hx[j] - hx[i])
    return int(hull[i]), int(hull[j]), float(weight)


def _presence_term(distance: float, margin: float, sigma: float, confidence: float) -> tuple[float, float]:
    """Return the penalty of one cell and its derivative with respect to the hull distance."""
    if distance <= margin:
        return 0.0, 0.0
    scaled = (distance - margin) / sigma
    return 0.5 * confidence * scaled * scaled, confidence * scaled / sigma


class PresencePenalty:
    """Penalty and exact parameter gradient of stoichiometric phases that should be on the hull in the given cells.

    Only binary systems are supported, see the module docstring for the definition.

    Attributes:
        symbols (list[str]): The fit parameters, in the order of ``theta``.
        cells (list[PresenceCell]): The validated cells.
        options (PresenceOptions): The settings.
    """

    def __init__(
        self,
        db: Database,
        symbols: Sequence[str],
        cells: Sequence[PresenceCell | Mapping],
        element: str,
        options: PresenceOptions | None = None,
    ) -> None:
        """Validate the cells and prepare the configuration sets.

        Args:
            db (Database): The database with the fit parameters as symbols.
            symbols (Sequence[str]): The fit parameters, in the order of ``theta``.
            cells (Sequence[PresenceCell | Mapping]): The cells, see ``PresenceCell.from_mapping``.
            element (str): The element whose mole fraction is ``x``.
            options (PresenceOptions | None): The settings. Defaults are used when None.

        Raises:
            ValueError: If a cell is invalid, a symbol is missing, or the database is not a binary system with the element.
            NotImplementedError: If a phase uses a model that is not supported or the present phase is not stoichiometric.
        """
        elements = sorted(str(name) for name in db.elements if str(name) not in ("/-", _VACANCY))
        if len(elements) != 2:
            raise ValueError(f"the presence penalty supports binary systems only, the database has elements {elements}")
        if element not in elements:
            raise ValueError(f"element {element} is not one of the database elements {elements}")
        if not cells:
            raise ValueError("no cells given")
        if missing := [name for name in symbols if name not in db.symbols]:
            raise ValueError(
                f"symbols {missing} are not in the database. Older ESPEI residuals remove them, build the penalty first"
            )
        self.symbols = list(symbols)
        self.options = options or PresenceOptions()
        self.element = element
        self.cells = [cell if isinstance(cell, PresenceCell) else PresenceCell.from_mapping(cell) for cell in cells]
        self.against = [self._validate(cell, db) for cell in self.cells]
        components = [*elements, _VACANCY]
        names = sorted(
            {name for cell, other in zip(self.cells, self.against, strict=True) for name in (cell.phase, *other)}
        )
        self._phases = {name: _PhaseEnergy(db, components, name, self.symbols, element) for name in names}
        for cell in self.cells:
            if not self._phases[cell.phase].stoichiometric:
                raise NotImplementedError(f"cell at T={cell.temperature}: {cell.phase} is not stoichiometric")
        hinge_options = HingeOptions(fixed_x_step=self.options.fixed_x_step, vacancy_cap=self.options.vacancy_cap)
        grid = self.options.grid()
        self._configurations, self._compositions = {}, {}
        for name, phase in self._phases.items():
            if phase.stoichiometric:
                rows, compositions = phase.cloud(hinge_options)
            else:
                rows = np.vstack([phase.at_composition(float(x), hinge_options) for x in grid])
                compositions = phase.composition(rows)
            self._configurations[name], self._compositions[name] = rows, compositions
        self._formula = {cell.phase: float(self._compositions[cell.phase][0]) for cell in self.cells}
        self._groups: dict[tuple[float, tuple[str, ...]], list[int]] = {}
        for k, (cell, other) in enumerate(zip(self.cells, self.against, strict=True)):
            self._groups.setdefault((cell.temperature, other), []).append(k)

    def _validate(self, cell: PresenceCell, db: Database) -> tuple[str, ...]:
        """Check one cell and return the phases that form its hull."""
        where = f"cell at T={cell.temperature}, phase {cell.phase}"
        if not (math.isfinite(cell.temperature) and cell.temperature > 0):
            raise ValueError(f"{where}: temperature must be positive")
        if not (math.isfinite(cell.confidence) and cell.confidence >= 0):
            raise ValueError(f"{where}: confidence must be non-negative")
        if not (math.isfinite(cell.sigma) and cell.sigma > 0):
            raise ValueError(f"{where}: sigma must be positive")
        against = cell.against
        if against is None:
            against = tuple(sorted(name for name in db.phases if name != cell.phase))
        if unknown := [name for name in (cell.phase, *against) if name not in db.phases]:
            raise ValueError(f"{where}: phases {unknown} are not in the database")
        if cell.phase in against:
            raise ValueError(f"{where}: the present phase is also in against")
        if not against:
            raise ValueError(f"{where}: against is empty")
        return tuple(sorted(against))

    def _theta(self, theta: np.ndarray) -> np.ndarray:
        """Return the parameters as a float array after checking their number."""
        theta = np.asarray(theta, float)
        if theta.shape != (len(self.symbols),):
            raise ValueError(f"theta has shape {theta.shape}, expected ({len(self.symbols)},)")
        return theta

    def _distances(self, theta: np.ndarray) -> list[tuple[float, np.ndarray, dict]]:
        """Return the hull distance of every cell, its parameter gradient and the bracketing hull vertices."""
        out: list[tuple[float, np.ndarray, dict] | None] = [None] * len(self.cells)
        for (temperature, other), members in self._groups.items():
            energies, gradients, compositions, labels = [], [], [], []
            for name in other:
                g, dg = self._phases[name].evaluate(temperature, self._configurations[name], theta)
                energies.append(g)
                gradients.append(dg)
                compositions.append(self._compositions[name])
                labels += [name] * len(g)
            energies, gradients, compositions = (
                np.concatenate(energies),
                np.vstack(gradients),
                np.concatenate(compositions),
            )
            hull = _lower_hull(compositions, energies)
            for k in members:
                cell = self.cells[k]
                x = self._formula[cell.phase]
                g_p, dg_p = self._phases[cell.phase].evaluate(temperature, self._configurations[cell.phase], theta)
                i, j, w = _bracket(compositions, hull, x)
                h = (1 - w) * energies[i] + w * energies[j]
                dh = (1 - w) * gradients[i] + w * gradients[j]
                out[k] = (
                    float(g_p[0] - h),
                    dg_p[0] - dh,
                    {"left": (labels[i], float(compositions[i])), "right": (labels[j], float(compositions[j]))},
                )
        return out  # type: ignore[return-value]

    def __call__(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        """Return the penalty and its gradient with respect to the fit parameters.

        Args:
            theta (np.ndarray): The fit parameters, in the order of ``symbols``.

        Returns:
            tuple[float, np.ndarray]: The penalty and its gradient.
        """
        theta = self._theta(theta)
        penalty, gradient = 0.0, np.zeros(len(theta))
        for cell, (distance, ddistance, _) in zip(self.cells, self._distances(theta), strict=True):
            value, slope = _presence_term(distance, self.options.margin, cell.sigma, cell.confidence)
            if slope != 0.0:
                penalty += value
                gradient += slope * ddistance
        return penalty, gradient

    def distances(self, theta: np.ndarray) -> list[dict]:
        """Return the hull distance of every cell with the hull vertices that bracket the present phase.

        Args:
            theta (np.ndarray): The fit parameters, in the order of ``symbols``.

        Returns:
            list[dict]: One entry with T, phase, hull_distance, sigma, left and right per cell.
        """
        theta = self._theta(theta)
        return [
            {"T": cell.temperature, "phase": cell.phase, "hull_distance": distance, "sigma": cell.sigma, **vertices}
            for cell, (distance, _, vertices) in zip(self.cells, self._distances(theta), strict=True)
        ]

    def violations(self, theta: np.ndarray) -> list[dict]:
        """Return the cells whose hull distance is above the margin.

        Args:
            theta (np.ndarray): The fit parameters, in the order of ``symbols``.

        Returns:
            list[dict]: One entry per violation, as in ``distances``.
        """
        return [d for d in self.distances(theta) if d["hull_distance"] > self.options.margin]
