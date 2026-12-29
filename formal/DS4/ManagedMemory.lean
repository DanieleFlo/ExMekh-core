/-!
# DS4 Managed Memory & Context Admission Formal Model

Module Connections:
- Imports: Core Lean `Init`
- Formalizes: `S001` (Model Graph Geometry & Monotonic Prefill Sizing),
  `S002` (Maximum Context Admission Binary Search),
  `S003` (Replacement Worker Memory Accounting & Credit Conservation)

Models the core algorithms in `tools/managed_memory.py`:
1. `prefillRows` and `worstCaseGraphBytes` across tiered prefill chunk thresholds.
2. `binarySearchMax` upper-mid binary search in `max_context`.
3. `creditUnifiedActual` (faithful model of the falsy-zero bug on line 287) vs
   `creditUnifiedFixed` (present-key `Option Nat` specification).
-/

namespace DS4.ManagedMemory

/-- Apply the first matching `(minTokens, cap)` rule where `tokens > minTokens`,
mirroring `ModelMemory.prefill_rows` in `tools/managed_memory.py`. -/
def effectiveCap (baseRows : Nat) : List (Nat × Nat) → Nat → Nat
  | [], _ => baseRows
  | (minTokens, cap) :: rest, tokens =>
      if tokens > minTokens then min baseRows cap
      else effectiveCap baseRows rest tokens

/-- Effective prefill rows for a tiered model descriptor. -/
def prefillRows (baseRows : Nat) (thresholds : List (Nat × Nat)) (tokens : Nat) : Nat :=
  min tokens (effectiveCap baseRows thresholds tokens)

/-- Monotonic upper bound envelope mirroring `ModelMemory.worst_case_graph_bytes`. -/
def foldWorstCase (graphBytes : Nat → Nat → Nat) (baseRows : Nat)
    (allThresholds : List (Nat × Nat)) (tokens : Nat) : List (Nat × Nat) → Nat → Nat
  | [], acc => acc
  | (minTokens, _) :: rest, acc =>
      let acc' :=
        if tokens > minTokens then
          max acc (graphBytes minTokens (prefillRows baseRows allThresholds minTokens))
        else acc
      foldWorstCase graphBytes baseRows allThresholds tokens rest acc'

def worstCaseGraphBytes (graphBytes : Nat → Nat → Nat) (baseRows : Nat)
    (thresholds : List (Nat × Nat)) (tokens : Nat) : Nat :=
  let base := graphBytes tokens (prefillRows baseRows thresholds tokens)
  foldWorstCase graphBytes baseRows thresholds tokens thresholds base

/-- Structural invariant on `tiered_prefill_thresholds`:
thresholds are listed in strictly descending order of `minTokens`,
and each threshold cap is bounded above by the next smaller threshold's cap
(and by `baseRows`), so larger token counts never receive a larger row cap. -/
def ValidThresholds (baseRows : Nat) : List (Nat × Nat) → Prop
  | [] => True
  | [(_, cap)] => cap ≤ baseRows
  | (m1, c1) :: (m2, c2) :: rest =>
      m2 < m1 ∧ c1 ≤ c2 ∧ ValidThresholds baseRows ((m2, c2) :: rest)

private theorem validThresholds_lt_all (baseRows m1 c1 : Nat) (rest : List (Nat × Nat))
    (h : ValidThresholds baseRows ((m1, c1) :: rest)) :
    ∀ p ∈ rest, p.1 < m1 := by
  induction rest generalizing m1 c1 with
  | nil => intro p hp; cases hp
  | cons hd tl ih =>
      rcases hd with ⟨m2, c2⟩
      intro p hp
      have hm12 : m2 < m1 := h.1
      cases hp with
      | head => exact hm12
      | tail _ hmem =>
          have hlt := ih m2 c2 h.2.2 p hmem
          omega

private theorem foldWorstCase_ge_acc (g : Nat → Nat → Nat) (b : Nat)
    (all : List (Nat × Nat)) (t : Nat) (l : List (Nat × Nat)) (acc : Nat) :
    acc ≤ foldWorstCase g b all t l acc := by
  induction l generalizing acc with
  | nil => exact Nat.le_refl _
  | cons hd tl ih =>
      rcases hd with ⟨m, c⟩
      simp only [foldWorstCase]
      by_cases hgt : t > m
      · simp only [hgt, ite_true]
        exact Nat.le_trans (Nat.le_max_left _ _) (ih _)
      · simp only [hgt, ite_false]
        exact ih _

private theorem foldWorstCase_ge_mem (g : Nat → Nat → Nat) (b : Nat)
    (all : List (Nat × Nat)) (t : Nat) (l : List (Nat × Nat)) (acc : Nat)
    {m c : Nat} (hmem : (m, c) ∈ l) (hgt : t > m) :
    g m (prefillRows b all m) ≤ foldWorstCase g b all t l acc := by
  induction l generalizing acc with
  | nil => cases hmem
  | cons hd tl ih =>
      rcases hd with ⟨m0, c0⟩
      cases hmem with
      | head =>
          simp only [foldWorstCase, hgt, ite_true]
          exact Nat.le_trans (Nat.le_max_right _ _) (foldWorstCase_ge_acc _ _ _ _ _ _)
      | tail _ htl =>
          simp only [foldWorstCase]
          exact ih _ htl

/-- **THM001 (Upper Bound & Monotonicity of `worst_case_graph_bytes`)**:
For any graph memory estimator `graphBytes` that is monotonically non-decreasing in both
`tokens` and `rows`, whenever `thresholds` satisfies `ValidThresholds`,
`worstCaseGraphBytes` upper-bounds `graphBytes s (prefillRows s)` for every `s ≤ t`. -/
theorem worst_case_graph_bytes_upper_bound
    (graphBytes : Nat → Nat → Nat)
    (hmono : ∀ t1 t2 r1 r2, t1 ≤ t2 → r1 ≤ r2 → graphBytes t1 r1 ≤ graphBytes t2 r2)
    (baseRows : Nat) (thresholds : List (Nat × Nat))
    (hvalid : ValidThresholds baseRows thresholds)
    (s t : Nat) (hst : s ≤ t) :
    graphBytes s (prefillRows baseRows thresholds s) ≤
      worstCaseGraphBytes graphBytes baseRows thresholds t := by
  have helper : ∀ (ts : List (Nat × Nat)), ValidThresholds baseRows ts →
      ∀ s t, s ≤ t →
      graphBytes s (prefillRows baseRows ts s) ≤ graphBytes t (prefillRows baseRows ts t) ∨
      ∃ p ∈ ts, p.1 < t ∧
        graphBytes s (prefillRows baseRows ts s) ≤ graphBytes p.1 (prefillRows baseRows ts p.1) := by
    intro ts
    induction ts with
    | nil =>
        intro _ s t hst
        left
        apply hmono s t _ _ hst
        simp only [prefillRows, effectiveCap]
        omega
    | cons hd tl ih =>
        rcases hd with ⟨m, c⟩
        intro hv s t hst
        by_cases hsm : s > m
        · have htm : t > m := by omega
          left
          apply hmono s t _ _ hst
          simp only [prefillRows, effectiveCap, hsm, htm, ite_true]
          omega
        · by_cases htm : t > m
          · by_cases hsm_eq : s = m
            · rw [hsm_eq]
              right
              exact ⟨(m, c), List.Mem.head _, by omega, Nat.le_refl _⟩
            · have hlt_all := validThresholds_lt_all baseRows m c tl hv
              have htl_valid : ValidThresholds baseRows tl := by
                cases tl with | nil => trivial | cons _ _ => exact hv.2.2
              have hs_le_m : s ≤ m := by omega
              have h_eq_s : prefillRows baseRows ((m, c) :: tl) s = prefillRows baseRows tl s := by
                simp only [prefillRows, effectiveCap, hsm, ite_false]
              have h_eq_m : prefillRows baseRows ((m, c) :: tl) m = prefillRows baseRows tl m := by
                have hnot : ¬ (m > m) := by omega
                simp only [prefillRows, effectiveCap, hnot, ite_false]
              rcases ih htl_valid s m hs_le_m with hle | ⟨p, hp, hpm, hgp⟩
              · right
                refine ⟨(m, c), List.Mem.head _, by omega, ?_⟩
                rw [h_eq_s, h_eq_m]
                exact hle
              · right
                have hp_lt_m : p.1 < m := hlt_all p hp
                have h_eq_p : prefillRows baseRows ((m, c) :: tl) p.1 = prefillRows baseRows tl p.1 := by
                  have hnot : ¬ (p.1 > m) := by omega
                  simp only [prefillRows, effectiveCap, hnot, ite_false]
                refine ⟨p, List.Mem.tail _ hp, by omega, ?_⟩
                rw [h_eq_s, h_eq_p]
                exact hgp
          · have htl_valid : ValidThresholds baseRows tl := by
              cases tl with | nil => trivial | cons _ _ => exact hv.2.2
            have h_eq_s : prefillRows baseRows ((m, c) :: tl) s = prefillRows baseRows tl s := by
              simp only [prefillRows, effectiveCap, hsm, ite_false]
            have h_eq_t : prefillRows baseRows ((m, c) :: tl) t = prefillRows baseRows tl t := by
              simp only [prefillRows, effectiveCap, htm, ite_false]
            rcases ih htl_valid s t hst with hle | ⟨p, hp, hpt, hgp⟩
            · left
              rw [h_eq_s, h_eq_t]
              exact hle
            · right
              have hlt_all := validThresholds_lt_all baseRows m c tl hv
              have hp_lt_m : p.1 < m := hlt_all p hp
              have h_eq_p : prefillRows baseRows ((m, c) :: tl) p.1 = prefillRows baseRows tl p.1 := by
                have hnot : ¬ (p.1 > m) := by omega
                simp only [prefillRows, effectiveCap, hnot, ite_false]
              refine ⟨p, List.Mem.tail _ hp, hpt, ?_⟩
              rw [h_eq_s, h_eq_p]
              exact hgp
  rcases helper thresholds hvalid s t hst with hle | ⟨p, hp, hpt, hgp⟩
  · exact Nat.le_trans hle (foldWorstCase_ge_acc _ _ _ _ _ _)
  · rcases p with ⟨mp, cp⟩
    exact Nat.le_trans hgp (foldWorstCase_ge_mem _ _ _ _ _ _ hp hpt)

/-- **Corollary**: `worstCaseGraphBytes` is monotonically non-decreasing in `tokens`
under `ValidThresholds`. -/
theorem worst_case_graph_bytes_monotone
    (graphBytes : Nat → Nat → Nat)
    (hmono : ∀ t1 t2 r1 r2, t1 ≤ t2 → r1 ≤ r2 → graphBytes t1 r1 ≤ graphBytes t2 r2)
    (baseRows : Nat) (thresholds : List (Nat × Nat))
    (hvalid : ValidThresholds baseRows thresholds)
    (t1 t2 : Nat) (ht : t1 ≤ t2) :
    worstCaseGraphBytes graphBytes baseRows thresholds t1 ≤
      worstCaseGraphBytes graphBytes baseRows thresholds t2 := by
  have hbase := worst_case_graph_bytes_upper_bound graphBytes hmono baseRows thresholds hvalid t1 t2 ht
  have hstep : ∀ (l : List (Nat × Nat)) (acc : Nat),
      (∀ p ∈ l, p ∈ thresholds) →
      acc ≤ worstCaseGraphBytes graphBytes baseRows thresholds t2 →
      foldWorstCase graphBytes baseRows thresholds t1 l acc ≤
        worstCaseGraphBytes graphBytes baseRows thresholds t2 := by
    intro l
    induction l with
    | nil => intro acc _ hacc; exact hacc
    | cons hd tl ih =>
        rcases hd with ⟨m, c⟩
        intro acc hsub hacc
        simp only [foldWorstCase]
        apply ih _ (fun p hp => hsub p (List.Mem.tail _ hp))
        by_cases hgt : t1 > m
        · simp only [hgt, ite_true]
          apply Nat.max_le.mpr
          refine ⟨hacc, ?_⟩
          exact foldWorstCase_ge_mem _ _ _ _ _ _ (hsub (m, c) (List.Mem.head _)) (by omega)
        · simp only [hgt, ite_false]
          exact hacc
  exact hstep thresholds _ (fun _ hp => hp) hbase

/-- Counterexample proving why the descending threshold invariant is necessary:
if `thresholds` is ordered ascending `[(65536, 1024), (131072, 512)]`, the `(131072, 512)` cap
is dead code and `prefillRows` returns `1024` instead of `512` at `tokens = 200000`. -/
theorem unsorted_thresholds_dead_cap_counterexample :
    prefillRows 2048 [(65536, 1024), (131072, 512)] 200000 = 1024 ∧
    prefillRows 2048 [(131072, 512), (65536, 1024)] 200000 = 512 := by
  decide

/-! ## Section 2: `max_context` Upper-Mid Binary Search (`S002`) -/

/-- Exact upper-mid binary search from `tools/managed_memory.py` lines 411-418:
```python
while low < high:
    middle = (low + high + 1) // 2
    if fits(middle):
        low = middle
    else:
        high = middle - 1
return low
```
-/
def binarySearchMax (fits : Nat → Bool) (low high : Nat) : Nat :=
  if h : low < high then
    let middle := (low + high + 1) / 2
    if fits middle then
      binarySearchMax fits middle high
    else
      binarySearchMax fits low (middle - 1)
  else
    low
termination_by high - low
decreasing_by
  all_goals omega

def Antimonotone (fits : Nat → Bool) : Prop :=
  ∀ a b, a ≤ b → fits b = true → fits a = true

private theorem binarySearchMax_spec (fits : Nat → Bool) (hanti : Antimonotone fits)
    (low high : Nat) (hle : low ≤ high)
    (hlow : low = 0 ∨ fits low = true)
    (hhi : ∀ j, high < j → fits j = false) :
    let res := binarySearchMax fits low high
    low ≤ res ∧ res ≤ high ∧
    (res = 0 ∨ fits res = true) ∧
    (∀ j, res < j → fits j = false) := by
  unfold binarySearchMax
  by_cases hlt : low < high
  · simp only [hlt, dite_true]
    let middle := (low + high + 1) / 2
    have hm_gt : low < middle := by omega
    have hm_le : middle ≤ high := by omega
    cases hfm : fits middle with
    | true =>
        simp only [ite_true]
        have hstep := binarySearchMax_spec fits hanti middle high hm_le (Or.inr hfm) hhi
        dsimp only [middle] at hstep ⊢
        exact ⟨Nat.le_trans (Nat.le_of_lt hm_gt) hstep.1, hstep.2.1, hstep.2.2.1, hstep.2.2.2⟩
    | false =>
        simp only [Bool.false_eq_true, ite_false]
        have hhi' : ∀ j, middle - 1 < j → fits j = false := by
          intro j hj
          cases hfj : fits j with
          | false => rfl
          | true =>
              have hm_true : fits middle = true := hanti middle j (by omega) hfj
              rw [hm_true] at hfm
              cases hfm
        have hstep := binarySearchMax_spec fits hanti low (middle - 1) (by omega) hlow hhi'
        dsimp only [middle] at hstep ⊢
        exact ⟨hstep.1, Nat.le_trans hstep.2.1 (by omega), hstep.2.2.1, hstep.2.2.2⟩
  · simp only [hlt, dite_false]
    have heq : low = high := by omega
    subst heq
    exact ⟨Nat.le_refl _, Nat.le_refl _, hlow, hhi⟩
termination_by high - low
decreasing_by
  all_goals omega

/-- **THM002 (Exact Optimality of `max_context` Binary Search)**:
When `fits` is antimonotone, `binarySearchMax fits 0 maxTokens` returns the exact
greatest `k ∈ [0, maxTokens]` such that either `k = 0` (nothing in `1..maxTokens` fits)
or `fits k = true` and no `j ∈ (k, maxTokens]` fits. -/
theorem max_context_binary_search_exact
    (fits : Nat → Bool) (maxTokens : Nat) (hanti : Antimonotone fits) :
    let clampedFits := fun t => if t ≤ maxTokens then fits t else false
    let res := binarySearchMax clampedFits 0 maxTokens
    res ≤ maxTokens ∧
    (res = 0 ∨ fits res = true) ∧
    (∀ j, res < j → j ≤ maxTokens → fits j = false) := by
  let clampedFits := fun t => if t ≤ maxTokens then fits t else false
  have hanti' : Antimonotone clampedFits := by
    intro a b hab hb
    simp only [clampedFits] at hb ⊢
    by_cases hbm : b ≤ maxTokens
    · simp only [hbm, ite_true] at hb
      have ham : a ≤ maxTokens := by omega
      simp only [ham, ite_true]
      exact hanti a b hab hb
    · simp only [hbm, ite_false] at hb
      cases hb
  have hhi : ∀ j, maxTokens < j → clampedFits j = false := by
    intro j hj
    simp only [clampedFits]
    have hnot : ¬ (j ≤ maxTokens) := by omega
    simp [hnot]
  have hspec := binarySearchMax_spec clampedFits hanti' 0 maxTokens (Nat.zero_le _) (Or.inl rfl) hhi
  refine ⟨hspec.2.1, ?_, ?_⟩
  · rcases hspec.2.2.1 with h0 | ht
    · exact Or.inl h0
    · right
      simp only [clampedFits, hspec.2.1, ite_true] at ht
      exact ht
  · intro j hgt hle
    have hf := hspec.2.2.2 j hgt
    simp only [clampedFits, hle, ite_true] at hf
    exact hf

/-! ## Section 3: `ReplacementMemory.credit` Bug Proof & Verified Fix (`S003`) -/

/-- Faithful model of `tools/managed_memory.py` line 287:
`if host.get(key): host[key] = min(host["ram_bytes"], host[key] + max(0, reclaim + delta))`
Notice that Python's truthiness check treats `some 0` as falsy and skips crediting! -/
def creditUnifiedActual (ramBytes : Nat) (currentFree : Option Nat) (reclaim : Nat) : Option Nat :=
  match currentFree with
  | none => none
  | some 0 => some 0
  | some free => some (min ramBytes (free + reclaim))

/-- Specification-compliant credit using explicit presence check (`is not None`). -/
def creditUnifiedFixed (ramBytes : Nat) (currentFree : Option Nat) (reclaim : Nat) : Option Nat :=
  match currentFree with
  | none => none
  | some free => some (min ramBytes (free + reclaim))

/-- **THM003 (Real Logical Defect in `ReplacementMemory.credit` at Zero Free RAM)**:
1. `creditUnifiedActual` violates reclaim progress whenever `currentFree = some 0`,
   `ramBytes > 0`, and `reclaim > 0`: it returns `some 0` instead of `some (min ramBytes reclaim)`.
2. `creditUnifiedFixed` satisfies BOTH upper-bound safety (`≤ ramBytes`) AND strict
   reclaim progress (`free < ramBytes ∧ reclaim > 0 → free < credited`), including at `free = 0`. -/
theorem credit_unified_actual_bug_and_fixed_sound :
    (∀ ramBytes reclaim, 0 < ramBytes → 0 < reclaim →
      creditUnifiedActual ramBytes (some 0) reclaim = some 0 ∧
      creditUnifiedActual ramBytes (some 0) reclaim ≠ creditUnifiedFixed ramBytes (some 0) reclaim) ∧
    (∀ ramBytes free reclaim,
      match creditUnifiedFixed ramBytes (some free) reclaim with
      | none => False
      | some credited =>
          credited ≤ ramBytes ∧
          (free < ramBytes → 0 < reclaim → free < credited)) := by
  constructor
  · intro ramBytes reclaim hram hrec
    refine ⟨rfl, ?_⟩
    simp only [creditUnifiedActual, creditUnifiedFixed, Nat.zero_add, ne_eq, Option.some.injEq]
    omega
  · intro ramBytes free reclaim
    simp only [creditUnifiedFixed]
    refine ⟨Nat.min_le_left _ _, ?_⟩
    intro hlt hrec
    omega

end DS4.ManagedMemory
