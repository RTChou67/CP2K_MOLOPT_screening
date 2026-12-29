"""Spherical atomic HF in a contracted radial Gaussian basis (atomic units)."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from scipy.linalg import block_diag, eigh
from scipy.special import erf, gamma

EV = 27.211386
# Squared Wigner 3j(l, j, k; 0, 0, 0), indexed by (l, j) then multipole k.
EXCHANGE = {
    (0, 0): {0: 1}, (0, 1): {1: 1/3}, (0, 2): {2: 1/5},
    (1, 1): {0: 1/3, 2: 2/15}, (1, 2): {1: 2/15, 3: 3/35},
    (2, 2): {0: 1/5, 2: 2/35, 4: 2/35},
}


@dataclass
class Potential:
    q: int
    occupations: dict
    radius: float
    coefficients: list
    projectors: list


def occupations(populations):
    """Fill radial shells in each angular momentum channel, innermost first."""
    occ = {}
    for l, count in enumerate(populations):
        if count:
            capacity = 4*l + 2
            full, last = divmod(count, capacity)
            occ[l] = [capacity]*full + ([last] if last else [])
    return occ


def read_inputs(directory: Path):
    """Read the pinned UZH files. Each basis maps l to (exponents, contractions)."""
    bases, lines, potentials = {}, {}, {}
    rows = (directory / "BASIS_MOLOPT_UZH_2026.2").read_text().splitlines()
    for i, row in enumerate(rows):
        match = re.match(r"\s*(\w+)\s+(DZVP|TZVP|TZV2P)-MOLOPT-(PBE0|PBE|SCAN)-GTH-q(\d+)\b", row)
        if not match:
            continue
        element, size, family, q = match.groups()
        key = element, int(q), family, size
        lines[key] = i + 1
        blocks = defaultdict(list)
        j = i + 2
        for _ in range(int(rows[i + 1])):
            _, lowest, _, count, *widths = map(int, rows[j].split())
            values = np.array([x.split() for x in rows[j+1:j+1+count]], float)
            j += 1 + count
            column = 1
            for l, width in enumerate(widths, lowest):
                if width:
                    blocks[l].append((values[:, 0], values[:, column:column+width]))
                column += width
        bases[key] = {}
        for l, group in blocks.items():
            exponents, contractions = zip(*group)
            bases[key][l] = np.concatenate(exponents), block_diag(*contractions)

    rows = (directory / "POTENTIAL_UZH").read_text().splitlines()
    for i, row in enumerate(rows):
        match = re.match(r"\s*(\w+)\s+GTH-(PBE0|PBE|SCAN)-q(\d+)\b", row)
        if not match:
            continue
        element, family, q = match.groups()
        key = element, int(q), family
        if (*key, "DZVP") not in bases:
            continue
        occ = occupations(map(int, rows[i+1].split()))
        radius, _, *coeffs = map(float, rows[i+2].split())
        projectors = []
        j = i + 4
        for _ in range(int(rows[i+3])):
            rho, count, *_ = rows[j].split()
            n = int(count)
            h = np.zeros((n, n))
            for k in range(n):
                h[k, k:] = rows[j+k].split()[-(n-k):]
                h[k:, k] = h[k, k:]
            j += max(1, n)
            projectors.append((float(rho), h))
        potentials[key] = Potential(int(q), occ, radius, coeffs, projectors)
    return bases, potentials, lines


def ladder(n):
    return np.geomspace(.003, 180., n), np.eye(n)


def overlap(a, b, l):
    return (2*np.sqrt(a[:, None]*b) / (a[:, None]+b)) ** (l+1.5)


def orthogonalize(shell, l):
    a, c = shell
    values, vectors = eigh(c.T @ overlap(a, a, l) @ c)
    return a, c @ (vectors / np.sqrt(values))


def radial_matrices(pot, basis, occ, r):
    """Return weighted orbitals and one-electron Hamiltonians by angular momentum."""
    weight = r * np.log(r[1] / r[0])
    x = (r / pot.radius)**2
    local = -pot.q/r * erf(r / (np.sqrt(2)*pot.radius))
    local += np.exp(-.5*x) * np.polynomial.polynomial.polyval(x, pot.coefficients or [0])
    radial, core = {}, {}
    for l in occ:
        a, c = orthogonalize(basis[l], l)
        norm = np.sqrt(2*(2*a)**(l+1.5) / gamma(l+1.5))
        primitive = (np.sqrt(weight)*r**(l+1))[:, None] * norm * np.exp(-r[:, None]**2*a)
        y = primitive @ c
        if np.max(abs(y.T @ y - np.eye(y.shape[1]))) >= 1e-7:
            raise ValueError("Radial quadrature failed the overlap check")
        kinetic = overlap(a, a, l) * (2*l+3) * a[:, None]*a / (a[:, None]+a)
        h = c.T @ kinetic @ c + y.T @ (local[:, None]*y)
        if l < len(pot.projectors):
            rho, coupling = pot.projectors[l]
            i = np.arange(len(coupling))
            norm = np.sqrt(2/(rho**(2*l+3+4*i) * gamma(l+1.5+2*i)))
            p = np.sqrt(weight[:, None]) * r[:, None]**(l+1+2*i)
            p = p * np.exp(-.5*(r[:, None]/rho)**2) * norm
            h += y.T @ p @ coupling @ p.T @ y
        radial[l], core[l] = y, h
    return radial, core


def multipole(r, product, k):
    """Integrate the radial Coulomb kernel using inner and outer cumulative sums."""
    u, v = (r**k)[:, None], (r**(-k-1))[:, None]
    inner = v * np.cumsum(u*product, axis=0)
    outer = u * np.cumsum((v*product)[::-1], axis=0)[::-1]
    return inner + outer - product/r[:, None]


def fock(r, radial, core, orbitals, populations, degeneracy):
    occupied = [(l, spin, n, radial[l] @ c)
                for (l, spin), block in orbitals.items()
                for n, c in zip(populations[l, spin], block.T)]
    density = sum(n*z*z for _, _, n, z in occupied)
    hartree = multipole(r, density[:, None], 0)
    result = {}
    for l, spin in orbitals:
        y = radial[l]
        f = core[l] + y.T @ (hartree*y)
        for j, other, n, z in occupied:
            if spin != other:
                continue
            product = y*z[:, None]
            for k, factor in EXCHANGE[tuple(sorted((l, j)))].items():
                f -= (n/degeneracy)*factor * (product.T @ multipole(r, product, k))
        result[l, spin] = f
    return result


def scf(r, radial, core, populations, degeneracy, shift, guess):
    orbitals = {key: guess[key[0]][:, :len(ns)] for key, ns in populations.items()}
    history = []
    for _ in range(180):
        F = fock(r, radial, core, orbitals, populations, degeneracy)
        errors = []
        for key, c in orbitals.items():
            fd = F[key] @ (c*populations[key]) @ c.T
            errors.append((fd - fd.T).ravel())
        residual = np.concatenate(errors)
        if np.linalg.norm(residual) < (1e-8 if degeneracy == 2 else 3e-8):
            return EV * sum(.5*n*(v @ (F[key] + core[key[0]]) @ v)
                            for key, c in orbitals.items() for n, v in zip(populations[key], c.T))

        # Pulay extrapolation of the last eight Fock matrices.
        history = (history + [(F, residual)])[-8:]
        matrix = np.array([err for _, err in history])
        gram = matrix @ matrix.T + np.eye(len(history))*1e-12
        weights = np.linalg.solve(gram, np.ones(len(history)))
        weights /= weights.sum()
        for key, c in orbitals.items():
            f = sum(w*old[key] for w, (old, _) in zip(weights, history))
            f -= shift * (c*populations[key]) @ c.T / (degeneracy*(2*key[0]+1))
            orbitals[key] = eigh(f)[1][:, :c.shape[1]]
    return None


def energy(pot, basis, occ=None, *, grid=800, spin=False):
    """Spherical HF energy in eV. Share all radial and DIIS code across spin models."""
    occ = pot.occupations if occ is None else occ
    r = np.geomspace(1e-6, 100., grid)
    radial, core = radial_matrices(pot, basis, occ, r)
    if spin and sum(map(sum, occ.values())) == 1:
        return EV * eigh(core[0], eigvals_only=True)[0]

    populations = {}
    for l, shells in occ.items():
        if not spin:
            populations[l, 0] = np.array(shells)
            continue
        capacity = 2*l + 1
        for channel in (0, 1):
            ns = np.clip(np.array(shells) - channel*capacity, 0, capacity)
            if ns.any():
                populations[l, channel] = ns[ns > 0]

    # Try both core and screened starting orbitals, then occupied level shifts.
    attempts = [(0, 1), (0, 0), (.25, 1), (.5, 0), (.08, .8)] if spin else [
        (0, 0), (.3, 0), (.6, 0), (.12, 0), (1., 0), (0, 1)]
    for shift, start in attempts:
        screen = start*(pot.q-1)*erf(r/1.4)/r
        guess = {l: eigh(core[l] + y.T @ (screen[:, None]*y))[1] for l, y in radial.items()}
        result = scf(r, radial, core, populations, 1 if spin else 2, shift, guess)
        if result is not None:
            return result
    raise RuntimeError(f"SCF failed for q={pot.q}, occupations={occ}")
