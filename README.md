# CP2K MOLOPT-UZH basis screening

**[Full table · 71 elements, 669 basis sets](results/CP2K_7490_screening.md)** · [Fixed-potential basis swaps](results/neutral.csv) · [CP2K #7490](https://github.com/cp2k/cp2k/pull/7490)

How much does the atomic energy change if we keep the GTH pseudopotential and switch to the PBE basis? These TZVP examples show the basis error in eV. Each row keeps the potential and occupations fixed.

| Atom | GTH potential | Original basis | PBE basis |
|---|---|---:|---:|
| Ir | PBE0-q17 | 5.4823 | 0.0565 |
| Ir | SCAN-q17 | 4.5518 | 0.1175 |
| Ba | PBE0-q10 | 0.1680 | 0.0815 |
| Ba²⁺ | PBE0-q10 | 0.1231 | 0.1112 |

For neutral Ba, swapping only the s channel lowers the error to **0.0893 eV**. For Ba²⁺ the same swap raises it slightly to **0.1256 eV**. The Ba rows use the finer grid from [the channel tests](results/diagnostics.csv).

## Reading the numbers

The error is $E_{\mathrm{basis}}-E_{\mathrm{reference}}$ in spherical atomic Hartree–Fock with fixed occupations. PBE, SCAN and PBE0 label the basis sets and pseudopotentials. No DFT calculation enters this screen. Crystal properties need separate tests.

**Why do TZVP and TZV2P agree in 208 of 223 pairs?** Their occupied channels have identical radial functions. Extra polarization shells cannot mix with them in a spherical atom. The 15 exceptions add a p contraction for Na-q9, Mg-q10, Ca-q10, Sr-q10 and Ba-q10 across all three families.

## Reproduce

With Python 3.10 or later, run from the repository root.

```sh
python -m pip install -r requirements.txt
python scripts/run.py --check
```

This downloads and verifies [the two original CP2K data files](https://github.com/cp2k/cp2k/tree/bd889df7c818f707e258f48a07d049eed50c66bd/data), writes the neutral table and basis swaps to `run/`, and checks the CSV against the archive. For offline use, add `--data /path/to/cp2k/data` at that revision.

Add `--mode ba` for Ba alone, `--mode static` for overlaps without SCF, or `--mode all` for every test.

<details>
<summary>CSV columns and numerical settings</summary>

- [neutral.csv](results/neutral.csv) gives the matched error in `delta_eV` and the errors after each basis swap in `PBE`, `SCAN` and `PBE0`. The `uncontracted` column frees all original primitives. The main run uses 800 radial points and 26 reference Gaussians per occupied channel, with exponents from 0.003 to 180 bohr⁻².
- [diagnostics.csv](results/diagnostics.csv) lists each test and its error. The s, p and d columns count electrons. The grid and reference columns give the radial point and Gaussian counts (1,800 and 29 for Ba). A trial such as `s=PBE` replaces only s, `d=ladder` uses 21 free d primitives and `add_s` adds one exponent in bohr⁻². The runner reads the test settings and recomputes the last column.
- [angles.csv](results/angles.csv) compares radial subspaces using $1-\sigma_m^2$, where $m$ counts occupied radial shells and $\sigma_m$ is the m-th largest singular value of the overlap between orthonormalized bases.

</details>

Prepared with AI assistance.
