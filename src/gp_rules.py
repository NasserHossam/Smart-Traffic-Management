"""GP primitive set and the adaptive controller that executes an evolved rule.

The evolved program is a PRIORITY function. Every second (once the current green has lasted at
least MIN_GREEN) it is evaluated for each of the 4 phases of a junction, using only that
junction's local detector data. The light switches to the phase with the highest priority if
that is not the current phase; otherwise the current green continues. The same program runs at
both junctions. Evaluation is vectorised: every terminal is a length-4 array (one per phase).
"""
import random
from functools import partial
import numpy as np
from deap import gp

# Terminals (per phase p, all measured on the incoming lanes served by phase p)
TERMINALS = {
    "Q": "queue: halting vehicles (speed < 0.1 m/s)",
    "N": "vehicles present on the lanes (moving or not)",
    "W": "accumulated waiting time of those vehicles / 10 (s)",
    "T": "time since phase p was last green / 10 (s); 0 for the current phase",
    "G": "elapsed green time of the CURRENT phase / 10 (s); same value for every p",
    "C": "1 if p is the current phase, else 0",
}


def pdiv(a, b):
    """Protected division: a / b, or 1 where |b| < 1e-6."""
    b = np.asarray(b, float)
    safe = np.where(np.abs(b) < 1e-6, 1.0, b)
    return np.where(np.abs(b) < 1e-6, 1.0, np.asarray(a, float) / safe)


def if_gt(a, b, c, d):
    """c if a > b else d (element-wise)."""
    return np.where(np.asarray(a) > np.asarray(b), c, d)


def _constant(lo, hi):
    return round(random.uniform(lo, hi), 1)


def build_pset():
    ps = gp.PrimitiveSet("PRIORITY", len(TERMINALS))
    ps.renameArguments(**{f"ARG{i}": n for i, n in enumerate(TERMINALS)})
    ps.addPrimitive(np.add, 2, name="add")
    ps.addPrimitive(np.subtract, 2, name="sub")
    ps.addPrimitive(np.multiply, 2, name="mul")
    ps.addPrimitive(pdiv, 2, name="div")
    ps.addPrimitive(np.maximum, 2, name="max")
    ps.addPrimitive(np.minimum, 2, name="min")
    ps.addPrimitive(if_gt, 4, name="if_gt")
    ps.addEphemeralConstant("K", partial(_constant, -2, 2))
    return ps


PSET = build_pset()
INFIX = {"add": "+", "sub": "-", "mul": "*", "div": "/"}


def to_infix(expr):
    """Readable infix string of a DEAP tree (or its string form)."""
    tree = gp.PrimitiveTree.from_string(expr, PSET) if isinstance(expr, str) else expr

    def rec(i):
        node = tree[i]
        if node.arity == 0:
            return str(node.value if hasattr(node, "value") else node.name), i + 1
        args, j = [], i + 1
        for _ in range(node.arity):
            s, j = rec(j)
            args.append(s)
        if node.name in INFIX:
            return f"({args[0]} {INFIX[node.name]} {args[1]})", j
        if node.name == "if_gt":
            return f"({args[2]} if {args[0]} > {args[1]} else {args[3]})", j
        return f"{node.name}({', '.join(args)})", j

    return rec(0)[0]


class GPController:
    """Executes an evolved priority rule. Picklable (stores the program as a string)."""

    def __init__(self, expr):
        self.expr = str(expr)
        self._f = None

    def __getstate__(self):
        return {"expr": self.expr, "_f": None}

    def __call__(self, inter, obs, t):
        if inter.green_time < 5:  # MIN_GREEN is also enforced by the signal state machine
            return None
        if self._f is None:
            self._f = gp.compile(gp.PrimitiveTree.from_string(self.expr, PSET), PSET)
        cur = obs["phase"]
        C = np.zeros(4); C[cur] = 1.0
        G = np.full(4, obs["green_time"] / 10.0)
        with np.errstate(all="ignore"):
            pr = np.broadcast_to(np.asarray(
                self._f(obs["queue"], obs["count"], obs["wait"] / 10.0, obs["since_green"] / 10.0, G, C),
                float), (4,))
        pr = np.nan_to_num(pr, nan=-1e9, posinf=1e9, neginf=-1e9)
        best = int(np.argmax(pr))
        return best if pr[best] > pr[cur] else None
