/-!
# DS4 Qwen-VL Vision Grid Token Budget Formal Model

Module Connections:
- Imports: Core Lean `Init`
- Formalizes: `S004` (Qwen-VL Vision Grid Token Budget Planner)

Models the downscaling clamp step shared by:
- `agent/src/exmekh_agent/exmekh_bridge/providers/vision_budget.py` (`qwen_image_tokens`, lines 21-24)
- `ds4_image.c` (`ds4_image_qwen3vl_plan`, lines 545-549)

When an image grid exceeds `maxTokens`, both implementations compute scaled patch
dimensions `(wScaled, hScaled)` satisfying `wScaled * hScaled ≤ maxTokens`, then
clamp each axis independently with `max 1`. Lean 4 proves:
1. Clamping `max 1` independently violates `gridW * gridH ≤ maxTokens` on elongated
   aspect ratios (concrete witness: `10000 × 50`, `maxTokens = 100` → `141 > 100`).
2. The product bound holds unconditionally iff both floored scaled axes are `≥ 1`.
3. A post-clamp `min (max 1 axis) maxTokens` restores `gridW * gridH ≤ maxTokens`
   for all `maxTokens ≥ 1`.
-/

namespace DS4.VisionBudget

/-- Actual clamping step in `qwen_image_tokens` and `ds4_image_qwen3vl_plan`:
independently clamps each floored scaled dimension up to at least `1`. -/
def downscaledTokensActual (wScaled hScaled : Nat) : Nat :=
  max 1 wScaled * max 1 hScaled

/-- Verified post-clamp fix: cap each clamped dimension by `maxTokens` so when the
other axis floored to `0` and got clamped to `1`, the product stays `≤ maxTokens`. -/
def downscaledTokensSafe (wScaled hScaled maxTokens : Nat) : Nat :=
  let gw := min maxTokens (max 1 wScaled)
  let gh := min maxTokens (max 1 hScaled)
  gw * gh

/-- Exact integer floor of `axis / (beta * 32)` where `beta = sqrt(w * h / (maxTokens * 1024))`.
Squaring simplifies `axis / (beta * 32)` to `sqrt((axis * maxTokens) / otherAxis)`. -/
def exactFloorScaledAxis (axis otherAxis maxTokens : Nat) : Nat :=
  Nat.sqrt ((axis * maxTokens) / otherAxis)

private theorem sqrt_eq_of_bounds {n k : Nat} (hlo : k * k ≤ n) (hhi : n < (k + 1) * (k + 1)) :
    Nat.sqrt n = k := by
  have hs_le : Nat.sqrt n * Nat.sqrt n ≤ n := Nat.sqrt_le n
  have hs_lt : n < (Nat.sqrt n + 1) * (Nat.sqrt n + 1) := Nat.lt_succ_sqrt n
  have h1 : k ≤ Nat.sqrt n := Nat.le_of_not_lt fun hlt => by
    have hge : Nat.sqrt n + 1 ≤ k := by omega
    have hmul : (Nat.sqrt n + 1) * (Nat.sqrt n + 1) ≤ k * k := Nat.mul_le_mul hge hge
    omega
  have h2 : Nat.sqrt n ≤ k := Nat.le_of_not_lt fun hlt => by
    have hge : k + 1 ≤ Nat.sqrt n := by omega
    have hmul : (k + 1) * (k + 1) ≤ Nat.sqrt n * Nat.sqrt n := Nat.mul_le_mul hge hge
    omega
  omega

/-- **THM004 (Elongated Aspect Ratio Budget Overshoot & Verified Post-Clamp Fix)**:
1. Even within `ds4_image.c`'s 200:1 aspect-ratio limit (`10000 × 50`, `maxTokens = 100`),
   exact downscaling gives `wScaled = 141`, `hScaled = 0`, and `downscaledTokensActual = 141 > 100`.
2. Whenever BOTH `wScaled ≥ 1` and `hScaled ≥ 1` and `wScaled * hScaled ≤ maxTokens`,
   `downscaledTokensActual` stays `≤ maxTokens`.
3. `downscaledTokensSafe` guarantees `≤ maxTokens` whenever `wScaled * hScaled ≤ maxTokens`
   and `maxTokens ≥ 1` (covering both normal and elongated aspect ratios). -/
theorem vision_budget_overshoot_and_safe_fix :
    (let w := 10000
     let h := 50
     let maxTokens := 100
     let wScaled := exactFloorScaledAxis w h maxTokens
     let hScaled := exactFloorScaledAxis h w maxTokens
     w / h ≤ 200 ∧
     wScaled = 141 ∧
     hScaled = 0 ∧
     downscaledTokensActual wScaled hScaled > maxTokens) ∧
    (∀ wScaled hScaled maxTokens,
      1 ≤ wScaled → 1 ≤ hScaled → wScaled * hScaled ≤ maxTokens →
      downscaledTokensActual wScaled hScaled ≤ maxTokens) ∧
    (∀ wScaled hScaled maxTokens,
      1 ≤ maxTokens → wScaled * hScaled ≤ maxTokens →
      downscaledTokensSafe wScaled hScaled maxTokens ≤ maxTokens) := by
  refine ⟨?_, ?_, ?_⟩
  · have hw : exactFloorScaledAxis 10000 50 100 = 141 := by
      unfold exactFloorScaledAxis
      exact sqrt_eq_of_bounds (by decide) (by decide)
    have hh : exactFloorScaledAxis 50 10000 100 = 0 := by
      unfold exactFloorScaledAxis
      exact sqrt_eq_of_bounds (by decide) (by decide)
    refine ⟨by decide, hw, hh, ?_⟩
    rw [hw, hh]
    decide
  · intro wScaled hScaled maxTokens hw hh hprod
    simp only [downscaledTokensActual]
    have h1 : max 1 wScaled = wScaled := Nat.max_eq_right hw
    have h2 : max 1 hScaled = hScaled := Nat.max_eq_right hh
    rw [h1, h2]
    exact hprod
  · intro wScaled hScaled maxTokens hmax hprod
    simp only [downscaledTokensSafe]
    cases wScaled with
    | zero =>
        have hgw : min maxTokens (max 1 0) = 1 := by omega
        rw [hgw, Nat.one_mul]
        exact Nat.min_le_left _ _
    | succ w' =>
        cases hScaled with
        | zero =>
            have hgh : min maxTokens (max 1 0) = 1 := by omega
            rw [hgh, Nat.mul_one]
            exact Nat.min_le_left _ _
        | succ h' =>
            have hw1 : max 1 (w' + 1) = w' + 1 := by omega
            have hh1 : max 1 (h' + 1) = h' + 1 := by omega
            rw [hw1, hh1]
            have hle1 : min maxTokens (w' + 1) ≤ w' + 1 := Nat.min_le_right _ _
            have hle2 : min maxTokens (h' + 1) ≤ h' + 1 := Nat.min_le_right _ _
            exact Nat.le_trans (Nat.mul_le_mul hle1 hle2) hprod

end DS4.VisionBudget
