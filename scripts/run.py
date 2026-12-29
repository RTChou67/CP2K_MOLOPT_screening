"""Screen CP2K MOLOPT-UZH bases. Run without options for the full neutral table."""
import argparse
import csv
import os
from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
from atom import energy, ladder, occupations, orthogonalize, overlap, read_inputs

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("PBE", "SCAN", "PBE0")
SIZES = ("DZVP", "TZVP", "TZV2P")
COMMIT = "bd889df7c818f707e258f48a07d049eed50c66bd"
BASE = f"https://raw.githubusercontent.com/cp2k/cp2k/{COMMIT}/data/"
HASHES = {
    "BASIS_MOLOPT_UZH_2026.2": "4d0ca385c8d0b2411ac668d90c02ac1b06089148c79b60df431aab0ea0322ef8",
    "POTENTIAL_UZH": "0666fb46fffa92e2a199678cc1884d07f695939235dd28eb00594c55ca5a2233",
}


def prepare(directory, offline):
    if not offline:
        directory.mkdir(parents=True, exist_ok=True)
    for name, expected in HASHES.items():
        path = directory / name
        existing = path.is_file()
        if existing or offline:
            data = path.read_bytes()
        else:
            with urlopen(BASE + name, timeout=60) as source:
                data = source.read()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected contents of {name}. Use CP2K {COMMIT} with LF line endings.")
        if not existing:
            with path.open("xb") as stream:
                stream.write(data)
        print(f"Verified {name}")


def uncontract(basis):
    return {l: (a, np.eye(len(a))) for l, (a, _) in basis.items()}


def screen(bases, potentials, lines):
    """Hold GTH and occupations fixed while varying the basis within a row."""
    yield ("element", "q", "family", "basis", "line", "delta_eV", *FAMILIES, "uncontracted")
    for key, potential in sorted(potentials.items()):
        element, q, _ = key
        occ = potential.occupations
        reference = energy(potential, {l: ladder(26) for l in occ})
        cache = {}

        def error(basis):
            # The larger basis often adds only unoccupied polarization shells.
            signature = tuple((basis[l][0].tobytes(), basis[l][1].tobytes()) for l in occ)
            if signature not in cache:
                cache[signature] = energy(potential, basis) - reference
            return cache[signature]

        for size in SIZES:
            entry = (*key, size)
            base = bases[entry]
            swaps = [error(bases[element, q, g, size]) if (element, q, g, size) in bases
                     else None for g in FAMILIES]
            yield (*key, size, lines[entry], error(base), *swaps, error(uncontract(base)))


def angles(bases, potentials, lines):
    yield ("element", "q", "family", "basis", "line", "channel", "m",
           "vs_PBE", "vs_SCAN", "vs_PBE0", "min_if_two")
    for key, base in sorted(bases.items()):
        e, q, family, size = key
        for l, shells in potentials[key[:3]].occupations.items():
            a, c = orthogonalize(base[l], l)
            scores = []
            for g in FAMILIES:
                trial = bases.get((e, q, g, size))
                if trial is None or g == family:
                    scores.append(None)
                    continue
                b, d = orthogonalize(trial[l], l)
                sv = np.linalg.svd(c.T @ overlap(a, b, l) @ d, compute_uv=False)
                scores.append(max(0., 1 - sv[len(shells)-1]**2))
            valid = [x for x in scores if x is not None]
            yield (*key, lines[key], "spd"[l], len(shells), *scores,
                   min(valid) if len(valid) == 2 else None)


def write(path, rows):
    print(f"Computing {path.name}", flush=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as out:
        csv.writer(out, lineterminator="\n").writerows(rows)
    temp.replace(path)


def trial_basis(bases, element, q, family, size, trial):
    """An unmodified family or one change to the matched basis."""
    base = bases[element, q, family, size]
    if trial in FAMILIES:
        return bases[element, q, trial, size]
    if trial == "uncontracted":
        return uncontract(base)
    channel, value = trial.split("=")
    if channel == "add_s":
        a, c = base[0]
        augmented = np.pad(c, ((0, 1), (0, 1)))
        augmented[-1, -1] = 1
        return {**base, 0: (np.append(a, float(value)), augmented)}
    l = "spd".index(channel)
    shell = ladder(21) if value == "ladder" else bases[element, q, value, size][l]
    return {**base, l: shell}


def diagnostics(bases, potentials, element=None):
    """Replay the explicit test cases. The archived energy is never an input."""
    references = {}
    with (ROOT / "results/diagnostics.csv").open() as source:
        rows = csv.reader(source)
        yield next(rows)
        for row in rows:
            e, q, family, size, charge, s, p, d, model, grid, n, trial = row[:-1]
            if element and e != element:
                continue
            q = int(q)
            pot = potentials[e, q, family]
            occ = occupations(map(int, (s, p, d)))
            if sum(map(sum, occ.values())) != q - int(charge):
                raise ValueError(f"Invalid occupation for {e}-q{q}")
            settings = dict(occ=occ, grid=int(grid), spin=model == "spin")
            key = e, q, family, s, p, d, model, grid, n
            if key not in references:
                ref = {l: ladder(int(n)) for l in occ}
                references[key] = energy(pot, ref, **settings)
            basis = trial_basis(bases, e, q, family, size, trial)
            delta = energy(pot, basis, **settings) - references[key]
            yield (*row[:-1], delta)


def render(directory):
    """One row per element and valence choice. Keep full precision in the CSV."""
    values = {}
    with (directory / "neutral.csv").open() as source:
        for row in csv.DictReader(source):
            key = row["element"], int(row["q"])
            values.setdefault(key, {})[row["family"], row["basis"]] = float(row["delta_eV"])
    lines = [
        "# MOLOPT-UZH · neutral atoms",
        "",
        "Each cell gives **DZVP / TZVP / TZV2P** energy errors in **eV**. "
        "Each family uses its own GTH potential. A dash marks a missing family.",
        "",
        "For a fixed-potential comparison, open [neutral.csv](neutral.csv) and compare "
        "the PBE, SCAN and PBE0 columns **within a row**. [Method and limitations](../README.md)",
        "",
        "| Element | PBE | SCAN | PBE0 |",
        "|---|---:|---:|---:|",
    ]
    for (element, q), errors in sorted(values.items()):
        cells = [" / ".join(f"{errors[f, size]:.4f}" for size in SIZES)
                 if (f, "DZVP") in errors else "—" for f in FAMILIES]
        lines.append(f"| {element}-q{q} | " + " | ".join(cells) + " |")
    (directory / "CP2K_7490_screening.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify(path, element=None):
    """Compare identifiers exactly and numerical values to within 1 micro-eV or 1e-8 relative."""
    archive = ROOT / "results" / ("diagnostics.csv" if element else path.name)
    with archive.open() as expected, path.open() as actual:
        rows = csv.reader(expected)
        header = next(rows)
        reference = [header] + [row for row in rows if not element or row[0] == element]
        for i, (a, b) in enumerate(zip(reference, csv.reader(actual), strict=True), 1):
            for x, y in zip(a, b, strict=True):
                if x == y:
                    continue
                try:
                    if np.isclose(float(x), float(y), atol=1e-6, rtol=1e-8):
                        continue
                except ValueError:
                    pass
                raise ValueError(f"{path.name} row {i}: expected {a}, got {b}")
        print(f"{path.name}: {len(reference)-1} rows verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Use pinned CP2K data offline")
    parser.add_argument("--out", type=Path, default=ROOT / "run")
    parser.add_argument("--mode", choices=("main", "all", "static", "ba"), default="main",
                        help="Neutral screen (default), all checks, overlaps only, or Ba diagnostics")
    parser.add_argument("--check", action="store_true", help="Compare new results with the archive")
    args = parser.parse_args()
    out = args.out.resolve()
    if out == ROOT / "results":
        parser.error("Choose an output directory separate from the archived results")
    directory = args.data or ROOT / "inputs"
    prepare(directory, offline=args.data is not None)
    bases, potentials, lines = read_inputs(directory)
    out.mkdir(parents=True, exist_ok=True)

    def save(name, rows, element=None):
        path = out / name
        write(path, rows)
        if args.check:
            verify(path, element)

    if args.mode in ("main", "all"):
        save("neutral.csv", screen(bases, potentials, lines))
        render(out)
    if args.mode in ("static", "all"):
        save("angles.csv", angles(bases, potentials, lines))
    if args.mode in ("ba", "all"):
        element = "Ba" if args.mode == "ba" else None
        name = "ba.csv" if element else "diagnostics.csv"
        save(name, diagnostics(bases, potentials, element), element)


if __name__ == "__main__":
    main()
