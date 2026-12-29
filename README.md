# Curvature moduli of twisted Hilbert spaces

Willy Nilsson · December 2026

[Read the paper](paper.pdf) · [LaTeX source](paper.tex) · [Bibliography](references.bib)

The main theorem realizes each admissible curvature scale up to universal factors in a twisted Hilbert space, with corresponding regular-graph bounds. This gives a negative answer to Pisier’s Problem 2.3. For an explicit normalized quotient the optimal coefficient of t log(1/t) is one when a single section is used and one half when the section can vary with the scale.

In a specified norm on the classical Kalton–Peck space, both the regular-matrix and graph tests have expansion t log(1/t) + O(t) with leading coefficient one. We credit [Shakhmurov and Shahmurov, Appendix E](https://arxiv.org/pdf/2612.23591#page=27) for estimates already giving the matrix order up to constants and for the Walsh test. The optimum among sections at any fixed scale and budget is attained for this quotient.

## Scope of verification

The coefficient statement concerns the specified quotient and normalization. It does not assert universal numerical constants for arbitrary quotient maps. The graph statement uses the paper’s definition of the modulus. The dependent graph results, analytic interpolation, infinite sums, and uniform asymptotics are written arguments.

`verify.py` exercises the finite tree and interpolation ingredients. `verify_leading.py` probes the two leading estimates and the uniform size budget. The latter numerical diagnostics do not compute the infinite-dimensional infimum or independently evaluate every norm.

`verify_curvature.py` checks signed kernels, symmetric Hadamard matrices and the simple graph construction in exact arithmetic. It also checks examples of the scalar derivative estimate numerically.

## Finite checks

Run each program from the repository root with Python 3.12. All use the standard library and require no network. Run with assertions enabled.

```sh
python3.12 -IB verify.py
python3.12 -IB verify_leading.py
python3.12 -IB verify_curvature.py
```

## Typesetting

The bibliography is embedded in the manuscript. The separate BibTeX file is for reference checking. With a current TeX Live installation, use

```sh
for pass in 1 2 3
do
  pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error paper.tex || exit 1
done
```

OpenAI ChatGPT and Codex provided substantial assistance with mathematics, writing, review and verification. The author is responsible for the article. The project makes no claim of historical priority.
