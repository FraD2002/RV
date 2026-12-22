"""Analyst-selected coefficients, starting values and mathematical checks for Chapter 2."""

import ast
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import brentq
from scipy.stats import ncx2, norm

from mean_reversion import SDE, check_parameters, check_states, coefficient


DEGREES = {"Constant": 0, "Linear": 1, "Quadratic": 2, "Cubic": 3}
DRIFTS = {"Constant": "a0", "Linear": "kappa * (mu - x)", "Quadratic": "a0 + a1*x + a2*x**2",
          "Cubic": "a0 + a1*x + a2*x**2 + a3*x**3", "Custom": ""}
DIFFUSIONS = {"Constant": "sigma", "Square root": "sigma * sqrt(x)", "Proportional": "sigma * x",
              "Power": "sigma * x**gamma", "Quadratic variance": "sqrt(sigma0**2 + q*(x - m)**2)",
              "Custom": ""}
EXAMPLE = "sqrt(sigma0**2 + q * (x - mu)**2)"
FLOOR = 1e-10
POWER_LIMIT = 12
FUNCTIONS = dict(sqrt=np.sqrt, exp=np.exp, log=np.log, abs=np.abs, tanh=np.tanh)
OPERATORS = {ast.Add: (np.add, "+"), ast.Sub: (np.subtract, "-"), ast.Mult: (np.multiply, r"\,"),
             ast.Div: (np.divide, "/"), ast.Pow: (np.power, "^")}


class Formula:
    """Parse once. The same restricted syntax tree supplies the equation and numerical operations."""

    def __init__(self, source):
        self.source = source.strip()
        self.names = []
        if not self.source:
            raise ValueError("Enter a formula.")
        if len(self.source) > 240 or not self.source.isascii() or "#" in self.source:
            raise ValueError("Use up to 240 plain ASCII characters without comments.")
        depth = 0
        for char in self.source:
            depth += (char == "(") - (char == ")")
            if depth > 16:
                raise ValueError("Use at most 16 nested parentheses.")
        try:
            self.tree = ast.parse(self.source, mode="eval").body
        except (SyntaxError, RecursionError, ValueError) as exc:
            raise ValueError(f"Check the syntax of {self.source}.") from exc
        self.operations = 0
        self.has_x = False
        self.latex = self._describe(self.tree)

    def __str__(self):
        return self.source

    def _describe(self, node, depth=0):
        def child(n):
            return self._describe(n, depth+1)

        if depth > 16 or self.operations > 40:
            raise ValueError(f"Reduce nesting or operations in {self.source}.")
        if isinstance(node, ast.Constant) and type(node.value) in (float, int) and np.isfinite(float(node.value)):
            literal = str(node.value)
            if "e" in literal:
                mantissa, power = literal.split("e")
                return rf"({mantissa}\times 10^{{{int(power)}}})"
            return literal
        if isinstance(node, ast.Name) and node.id not in FUNCTIONS and not node.id.startswith("_"):
            name = node.id
            if name == "x":
                self.has_x = True
                return "S_t"
            if name not in self.names:
                self.names.append(name)
            if name in ("mu", "kappa", "gamma", "sigma", "sigma0"):
                return "\\" + name.replace("0", "_0")
            if name in ("a0", "a1", "a2", "a3"):
                return "a_" + name[1]
            return r"\mathrm{" + name.replace("_", r"\_") + "}"
        self.operations += 1
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return ("+" if isinstance(node.op, ast.UAdd) else "-") + child(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left, right = child(node.left), child(node.right)
            if isinstance(node.op, ast.Div):
                return rf"\frac{{{left}}}{{{right}}}"
            if isinstance(node.op, ast.Pow):
                if isinstance(node.right, ast.Constant) and abs(node.right.value) > POWER_LIMIT:
                    raise ValueError(f"Exponents must be between −{POWER_LIMIT} and {POWER_LIMIT}.")
                return rf"{{({left})}}^{{{right}}}"
            return rf"({left} {OPERATORS[type(node.op)][1]} {right})"
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS
                and len(node.args) == 1 and not node.keywords):
            arg = child(node.args[0])
            return rf"\sqrt{{{arg}}}" if node.func.id == "sqrt" else rf"\operatorname{{{node.func.id}}}({arg})"
        raise ValueError(f"Unsupported syntax in {self.source}. Use real numbers, names and the listed operations.")

    def __call__(self, x, params):
        x = np.asarray(x, dtype=float)

        def calculate(node):
            if isinstance(node, ast.Constant):
                return float(node.value)
            if isinstance(node, ast.Name):
                return x if node.id == "x" else float(params[node.id])
            if isinstance(node, ast.UnaryOp):
                value = calculate(node.operand)
                return value if isinstance(node.op, ast.UAdd) else np.negative(value)
            if isinstance(node, ast.Call):
                result = FUNCTIONS[node.func.id](calculate(node.args[0]))
            else:
                a, b = calculate(node.left), calculate(node.right)
                if isinstance(node.op, ast.Pow) and np.any(np.abs(b) > POWER_LIMIT):
                    raise ValueError(f"Exponent {np.ravel(b)[np.argmax(np.abs(b))]:g} in {self.source} "
                                     f"exceeds the range [−{POWER_LIMIT}, {POWER_LIMIT}].")
                result = OPERATORS[type(node.op)][0](a, b)
            invalid = ~np.isfinite(result)
            if np.any(invalid):
                point = x[invalid][0] if np.ndim(invalid) else x.flat[0]
                raise ValueError(f"{self.source} is undefined at x = {point:g}. Check domains, division and overflow.")
            return result

        with np.errstate(all="ignore"):
            return calculate(self.tree)


def _ou_factors(k, h):
    """Fraction of the equilibrium gap closed and variance per unit of σ²."""
    return -np.expm1(-k*h), -np.expm1(-2*k*h)/(2*k)


def ou(x, h, p):
    fraction, variance = _ou_factors(p["kappa"], h)
    return norm(x + (p["mu"]-x)*fraction, p["sigma"]*np.sqrt(variance))


def cir(x, h, p):
    k, mu, sigma = p["kappa"], p["mu"], p["sigma"]
    c = sigma**2*(-np.expm1(-k*h))/(4*k)
    return ncx2(df=4*k*mu/sigma**2, nc=x*np.exp(-k*h)/c, scale=c)


def brownian(x, h, p):
    return norm(x + p["a0"]*h, p["sigma"]*np.sqrt(h))


EXACT = {("Linear", "Constant"): ou, ("Linear", "Square root"): cir,
         ("Constant", "Constant"): brownian}
MLE = "Exact conditional MLE"
PMLE = "Gaussian PMLE (short-step approximation)"


def parameter_names(components):
    """Drift first, counting parameters shared by both functions once."""
    return list(dict.fromkeys(name for part in components if part for name in part.names))


@dataclass(frozen=True)
class Specification:
    drift: str | None = None
    diffusion: str | None = None
    dt: float = 1.
    initial: dict = field(default_factory=dict)
    bounds: dict = field(default_factory=dict)
    drift_formula: str = ""
    diffusion_formula: str = ""
    domain: str = "real"

    @property
    def forms(self):
        return self.drift, self.diffusion

    @property
    def space(self):
        if self.domain not in ("real", "positive"):
            raise ValueError("Use the real line or the positive half-line.")
        if self.diffusion in ("Square root", "Proportional", "Power"):
            return "positive"
        return self.domain if "Custom" in self.forms else "real"

    def component(self, kind, errors=None):
        """During editing, keep the other component usable after a parse error."""
        form, choices, custom = ((self.drift, DRIFTS, self.drift_formula) if kind == "Drift" else
                                 (self.diffusion, DIFFUSIONS, self.diffusion_formula))
        if form is None and errors is not None:
            return None
        try:
            if form not in choices:
                raise ValueError(f"Choose a {kind.lower()} function.")
            return Formula(choices[form] or custom)
        except ValueError as exc:
            if errors is None:
                raise
            errors.append(f"{kind} · {exc}")

    def components(self, errors=None):
        return self.component("Drift", errors), self.component("Diffusion", errors)

    @property
    def names(self):
        return parameter_names(self.components())

    def limits(self, name):
        # Extend the built-in restrictions only to the documented custom examples.
        linear = self.drift == "Custom" and self.drift_formula.replace(" ", "") == "kappa*(mu-x)"
        quadratic = self.diffusion == "Custom" and self.diffusion_formula.replace(" ", "") == EXAMPLE.replace(" ", "")
        if name == "gamma" and self.diffusion == "Power":
            return -float(POWER_LIMIT), float(POWER_LIMIT)
        positive = ((name == "kappa" and (self.drift == "Linear" or linear)) or
                    (name == "mu" and self.forms == ("Linear", "Square root")) or
                    (name == "sigma" and self.diffusion in ("Constant", "Square root", "Proportional", "Power")) or
                    (name in ("sigma0", "q") and (self.diffusion == "Quadratic variance" or quadratic)))
        return (FLOOR if positive else None), None

    def parameters(self, names):
        initial, bounds = {}, {}
        for name in names:
            initial[name] = self.initial.get(name)
            minimum, maximum = self.limits(name)
            low, high = self.bounds.get(name, (None, None))
            if minimum is not None and low is not None and low < minimum:
                raise ValueError(f"The minimum lower bound for {name} is {minimum:g}.")
            if maximum is not None and high is not None and high > maximum:
                raise ValueError(f"The maximum upper bound for {name} is {maximum:g}.")
            bounds[name] = (minimum if low is None else low, maximum if high is None else high)
        check_parameters(initial, bounds)
        return initial, bounds


def build_model(spec, components=None):
    drift, diffusion = components or spec.components()
    names = parameter_names((drift, diffusion))
    if (spec.initial.keys() | spec.bounds.keys()) - set(names):
        raise ValueError("Remove parameters absent from the equation.")
    initial, bounds = spec.parameters(names)
    return SDE(drift, diffusion, initial, spec.dt, EXACT.get(spec.forms), bounds,
               f"Drift {drift}, diffusion {diffusion}", spec.space, spec.forms)


def suggest(spec, spread, table, drift=None):
    """Count-weighted grouped regression for starts only. Never fit a likelihood to the groups."""
    h = spec.dt
    starts, notes = {}, []
    degree = DEGREES.get(spec.drift)
    if degree is not None:
        groups = table.loc[table["size"] > 0]
        x, y = groups.start_mean.to_numpy(), groups.drift.to_numpy()
        weights = np.sqrt(groups["size"].to_numpy())
        scale = np.ptp(x) or 1.
        centered = (x-x.mean())/scale
        design = np.vander(centered, degree+1, increasing=True)*weights[:, None]
        coef, _, rank, singular = np.linalg.lstsq(design, y*weights, rcond=None)
        if rank < degree+1 or singular[-1] <= np.sqrt(np.finfo(float).eps)*singular[0]:
            notes.append("Too few distinct starting levels for a reliable weighted regression.")
        else:
            poly = Polynomial(coef)(Polynomial([-x.mean()/scale, 1/scale]))
            if degree == 1:
                b = coef[1]/scale
                if b >= -np.finfo(float).eps**.5 * max(abs(y).max(), 1.)/scale or 1+h*b <= 0:
                    notes.append("No mean-reverting start. The slope must be clearly negative with 0 < 1 + h b < 1.")
                else:
                    starts.update(mu=-poly(0)/b, kappa=-np.log1p(h*b)/h)
            else:
                starts.update({f"a{i}": poly.coef[i] if i < len(poly.coef) else 0. for i in range(degree+1)})
                if degree > 1:
                    notes.append("The grouped polynomial regression gives only a local approximation.")
    if "Custom" in spec.forms:
        notes.append("Enter custom parameters using your own assumptions.")
    if spec.diffusion == "Constant":
        f = drift or (spec.component("Drift") if spec.drift else None)
        p = spec.initial | starts
        if f is None or any(p.get(name) is None for name in f.names):
            notes.append("Specify the proposed drift first to estimate residual volatility.")
        else:
            values = spread.to_numpy()
            if spec.drift == "Linear":
                k = p["kappa"]
                if k <= 0:
                    raise ValueError("Use positive kappa for an OU volatility suggestion.")
                fraction, variance_factor = _ou_factors(k, h)
                drift_step = fraction/k
                notes.append("Volatility uses the exact OU one-step residual variance.")
            else:
                drift_step = variance_factor = h
                notes.append("Volatility uses the short-step approximation with residuals divided by √h.")
            residuals = np.diff(values) - f(values[:-1], p)*drift_step
            sd = residuals.std(ddof=1) if len(residuals) > 1 else np.nan
            if np.isfinite(sd) and sd > 0:
                starts["sigma"] = sd/np.sqrt(variance_factor)
            else:
                notes.append("The residual standard deviation is unavailable or zero.")
    return starts, notes


def grids(spread, domain):
    values = check_states(spread.to_numpy(), domain)
    lo, hi = values.min(), values.max()
    margin = (hi-lo)/2
    if domain == "positive":
        wider = np.linspace(lo/2, hi+margin, 801)
    else:
        radius = max(abs(lo), abs(hi))+margin
        wider = np.linspace(-radius, radius, 801)
        wider[400] = 0.
    return np.linspace(lo, hi, 401), wider


def _roots(model, grid, values):
    """Polynomial roots, or a numerical search for zero crossings on the wider grid."""
    form = model.forms[0]
    p = model.params
    if form == "Linear":
        return [p["mu"]], [p["mu"]*p["kappa"], -p["kappa"]]
    if form in DEGREES:
        poly = Polynomial([p[f"a{i}"] for i in range(DEGREES[form]+1)]).trim()
        return [v.real for v in poly.roots() if np.isreal(v)], poly.coef
    if isinstance(model.drift, Formula) and not model.drift.has_x:
        return [], [values[0]]
    if np.ptp(values) == 0:
        return [], None
    roots = list(grid[values == 0])
    for i in np.flatnonzero(np.sign(values[1:])*np.sign(values[:-1]) < 0):
        root = brentq(lambda x: float(model.drift(x, p)), grid[i], grid[i+1])
        if np.isclose(model.drift(root, p), 0):
            roots.append(root)
    return roots, None


def assess(model, spread):
    """Separate analytical restrictions from evidence on a finite grid."""
    grid, wider = grids(spread, model.domain)
    model.coefficients(spread.to_numpy())
    model.coefficients(grid)
    try:
        f, _ = model.coefficients(wider)
    except (ValueError, ArithmeticError) as exc:
        raise ValueError(f"Extrapolation check failed. {exc}") from exc
    return assess_drift(model, grid, wider, f, spread.attrs.get("unit", "quote units"))


def assess_drift(model, grid, wider, f, unit="quote units"):
    """Use coefficients already checked on the sample and both grids."""
    p = model.params
    drift, diffusion = model.forms
    positive = model.domain == "positive"
    facts = [f"Checked all observations and a finite grid from {wider[0]:.6g} to {wider[-1]:.6g} {unit}."]
    warnings, blocks = [], []
    roots, poly = _roots(model, wider, f)
    roots = sorted({r for r in roots if not positive or r > 0})
    restoring = []
    for i, root in enumerate(roots):
        delta = 1e-5*max(1., abs(root))
        if positive:
            delta = min(delta, root/2)
        for neighbor in roots[max(0, i-1):i+2]:
            if neighbor != root:
                delta = min(delta, abs(root-neighbor)/3)
        left, right = model.coefficients(np.array([root-delta, root+delta]))[0]
        if left > 0 > right:
            restoring.append(root)
            kind = "locally restoring"
        else:
            kind = "repelling" if left < 0 < right else "inconclusive"
        facts.append(f"Drift zero at {root:.6g} {unit} is {kind}.")
        if not grid[0] <= root <= grid[-1]:
            warnings.append(f"The root at {root:.6g} {unit} is outside the sample.")
    if len(roots) > 1:
        warnings.append("Multiple equilibria. Review the relevant region and both tails.")
    if poly is None and np.ptp(f) == 0:
        blocks.append("Constant drift over the checked range. No restoring equilibrium was identified.")
    elif poly is not None and len(poly) == 1:
        blocks.append("Constant drift has no unique restoring equilibrium. Use this fit for comparison only.")
    elif poly is not None and not positive and drift != "Linear":
        if len(poly) % 2:
            blocks.append("Even-degree drift points in the same direction in both tails on the real line.")
        elif poly[-1] > 0:
            blocks.append("Drift points outward in both tails. The specification lacks mean reversion.")
        else:
            facts.append("The leading coefficient gives inward drift in both tails.")
    elif drift == "Linear":
        facts.append("Positive kappa directs drift toward mu.")
    else:
        if f[0] <= 0 or f[-1] >= 0:
            warnings.append("Drift does not point inward at both ends of the checked range.")
        else:
            facts.append("Drift points inward at both ends of the checked range.")
        if poly is not None and poly[-1] > 0:
            blocks.append("The polynomial drift points outward in the upper tail.")
    if not restoring and not blocks:
        if poly is not None:
            blocks.append("No restoring equilibrium in the domain.")
        elif roots and f[0] < 0 < f[-1]:
            blocks.append("Only non-restoring roots and outward drift were found. Reconsider the specification.")
        else:
            warnings.append("The numerical search found no restoring root. Check the equation outside this range.")
    if poly is None:
        warnings.append("A numerical search can miss roots and cannot establish tail behavior.")
    if model.forms == ("Linear", "Constant"):
        facts.append(f"OU has stationary SD {p['sigma']/np.sqrt(2*p['kappa']):.6g} {unit}. "
                     "Finite-horizon risk depends on the horizon.")
    elif model.forms == ("Linear", "Square root"):
        facts.append("CIR has a stationary gamma law for positive parameters.")
        if 2*p["kappa"]*p["mu"] < p["sigma"]**2:
            blocks.append("CIR can reach zero because 2κμ < σ². A stationary law still exists, "
                          "but this implementation requires strictly positive paths.")
        else:
            facts.append("Zero is inaccessible from a positive start because 2κμ ≥ σ².")
    elif model.forms == ("Linear", "Quadratic variance"):
        facts.append("Positive kappa gives an invariant law. Finite stationary variance requires 2κ > q.")
        if 2*p["kappa"] <= p["q"]:
            warnings.append("The stationary second moment is infinite. Interpret finite-horizon risk separately.")
    elif model.forms == ("Linear", "Proportional") and p["mu"] > 0:
        facts.append("Positive equilibrium and speed give an invariant law on the positive half-line.")
        if 2*p["kappa"] <= p["sigma"]**2:
            warnings.append("Stationary variance is infinite because 2κ ≤ σ².")
    elif drift == "Cubic" and p["a3"] < 0 and diffusion == "Constant":
        facts.append("Inward cubic drift with constant diffusion gives an integrable stationary density. "
                     "Euler simulation can still be unstable.")
    elif not blocks:
        warnings.append("Stationarity has not been established for this specification.")
    if positive and model.forms not in (("Linear", "Square root"), ("Linear", "Proportional")):
        accessible = False
        if drift in DEGREES and diffusion in ("Square root", "Power"):
            zero_drift = p["kappa"]*p["mu"] if drift == "Linear" else p["a0"]
            power = .5 if diffusion == "Square root" else p["gamma"]
            accessible = power < .5 or (power == .5 and 2*zero_drift < p["sigma"]**2)
        if accessible:
            blocks.append("Zero is accessible with this diffusion and regular drift. Boundary handling is unsupported.")
        else:
            warnings.append("Behavior at zero is unverified. Check that the process cannot leave its domain.")
    return dict(facts=facts, warnings=warnings, blocks=blocks, roots=roots, restoring=restoring)


def estimation_warnings(model, spread):
    """Flag binding constraints and local rank loss in the conditional moments."""
    messages, columns = [], []
    x = spread.to_numpy()[:-1]
    a, b = model.coefficients(x)
    for name, value in model.params.items():
        low, high = (model.bounds or {}).get(name, (None, None))
        if any(b is not None and np.isclose(value, b, atol=1e-10, rtol=1e-6) for b in (low, high)):
            messages.append(f"{name} is at a bound. Check sensitivity to bounds and initial values.")
        delta = np.sqrt(np.finfo(float).eps)*max(abs(value), 1.)
        if high is not None and value+delta > high:
            delta = -delta
        try:
            other = replace(model, params=model.params | {name: value+delta})
            c, d = other.coefficients(x)
            column = np.r_[(c-a)*np.sqrt(model.dt)/b, (d-b)/b]
            scale = np.linalg.norm(column)
            columns.append(column/scale if scale else column)
        except (ValueError, ArithmeticError):
            messages.append(f"Could not assess local sensitivity to {name}.")
    if columns and np.linalg.matrix_rank(columns, rtol=np.sqrt(np.finfo(float).eps)) < len(columns):
        messages.append("Weak identification. The local coefficient changes do not distinguish all parameters.")
    return messages
