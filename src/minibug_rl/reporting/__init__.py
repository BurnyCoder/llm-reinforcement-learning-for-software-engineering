"""Global context: regenerate every public table, figure, and site dataset from evidence.

The reporting package is a CPU-only consumer of the checked JSON files under
`reports/evidence/`. It never loads a model, never generates text, and never executes
candidate code on the host; the two commands that touch Docker (`extract` replay and the
unchanged-bug `control`) reuse the shared sandbox and reward modules.

Source: https://packaging.python.org/en/latest/guides/packaging-namespace-packages/
"""
