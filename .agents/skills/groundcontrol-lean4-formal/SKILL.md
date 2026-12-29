---
name: groundcontrol-lean4-formal
description: Writing sorry-free Lean 4 formal models and theorems in `formal/`, linking Dual Tree `formalizes`/`depends_on` edges, writing differential conformance tests, and running `lake build`. Activate when formalizing specifications or fixing Lean verification errors (`E301`-`E304`, `E503`).
managed-by: groundcontrol
---

# Lean 4 Dual-Tree Formalization & Conformance

GroundControl separates **Model Proof** (Lean 4 proves abstract invariants hold for the formal model) from **Implementation Conformance** (Python differential tests confirm the Python code obeys the modeled contract). Never conflate the two.

## 1. Dual-Tree Grounding Rule (`E503`)

Every active Lean 4 artifact in `.spec/` MUST be grounded:
- **`theorem` (`THM*`):** Linked via `formalizes` to at least one grounded active specification (`S*`), and via `depends_on` to the foundational `formal_model` (`FM*`) module it uses.
- **`formal_model` (`FM*`):** Used (`depends_on`) by at least one formally grounded theorem.

Register new theorems cleanly via CLI:

```bash
spec formal create \
  --id THM001 --kind theorem \
  --title "Theorem Title" \
  --path formal/Shop/Orders.lean \
  --module Shop.Orders \
  --lean-theorem Shop.Orders.my_theorem_name \
  --statement "Concise summary of proven properties" \
  --parent FM008 --formalizes S001 --depends-on FM008
```

## 2. Writing High-Quality Lean 4 Proofs

- Write **meaningful, non-trivial models and proofs** (inductive state machines, conservation equations, monotonicity, subset/prefix preservation, boundary safety)—never tautologies like `True` or `x = x`.
- **CRITICAL (`E302` pitfall):** GroundControl's static Lean scanner checks raw `.lean` source text for placeholder proof tokens (`\bsorry\b`, `\badmit\b`, `axiom`). Never write those literal tokens even inside Lean docstrings or comments!
- Keep module headers clear with `Module Connections` (`Imports:` and `Formalizes:`).

## 3. Building & Verifying Lean 4

Ensure `~/.elan/bin` is on `PATH`, then build inside `formal/`:

```bash
# PowerShell
$env:PATH = "$env:USERPROFILE\.elan\bin;$env:PATH"
Push-Location formal; lake build; Pop-Location
```

Verify zero warnings and zero errors, then check alignment with:

```bash
spec formal list
spec formal get THM001
spec inspect
```

## 4. Differential Conformance Tests

Always pair every new Lean theorem with a Python conformance test in `tests/` that exercises the exact state transitions, edge cases, and boundary conditions proven in Lean 4.
