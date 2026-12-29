/-!
# DS4 Qwen4 MoE Expert Reclaim Plan Formal Model

Module Connections:
- Imports: Core Lean `Init`
- Formalizes: `S005` (Cooperative Qwen4 MoE Expert Reclaim Plan, `ds4_qwen4_reclaim_plan.h`)

Faithfully models `qwen4_reclaim::build_plan` in `ds4_qwen4_reclaim_plan.h`:
- Filters out permanent and zero-byte arenas.
- Computes `max_reclaim = (eligible_bytes * 17) / 20`, bumped to `eligible[0].device_bytes`
  when `eligible.length ≥ 2` and `max_reclaim < eligible[0].device_bytes`.
- Direct per-arena packing (`maxGroups > 16`) and bounded geometric bucketing (`maxGroups ≤ 16`).

Lean 4 proves:
1. Universal safety & conservation: no permanent or zero-byte arena is ever reclaimed,
   `offeredBytes = sumGroupBytes groups ≤ maxReclaim`, and `groups.length ≤ min maxGroups 6`
   when `1 ≤ maxGroups ≤ 16`.
2. Concrete counterexamples exposing two real spec-vs-code subtleties:
   - Skipping oversized arenas via `continue` breaks strict coldest-first prefix ordering
     (reclaiming a hotter smaller arena past a colder larger arena).
   - The 2-arena fallback can exceed 85% up to `eligible_bytes - 1`.
-/

namespace DS4.ReclaimPlan

structure Candidate where
  index : Nat
  deviceBytes : Nat
  reloadBytes : Nat
  latestUse : Nat
  permanent : Bool
  deriving DecidableEq, Repr

structure ReclaimGroup where
  arenas : List Candidate
  deviceBytes : Nat
  reloadBytes : Nat
  deriving DecidableEq, Repr

structure PlanResult where
  groups : List ReclaimGroup
  eligibleBytes : Nat
  offeredBytes : Nat
  maxReclaim : Nat
  deriving DecidableEq, Repr

structure FillStep where
  rest : List Candidate
  rem : Nat
  picked : List Candidate
  gDev : Nat
  gRel : Nat

def isEligible (c : Candidate) : Bool :=
  (!c.permanent) && (c.deviceBytes > 0)

def sumCandidateBytes : List Candidate → Nat
  | [] => 0
  | c :: cs => c.deviceBytes + sumCandidateBytes cs

def sumGroupBytes : List ReclaimGroup → Nat
  | [] => 0
  | g :: gs => g.deviceBytes + sumGroupBytes gs

/-- Compute `max_reclaim` mirroring lines 61-63 of `ds4_qwen4_reclaim_plan.h`. -/
def computeMaxReclaim (eligible : List Candidate) : Nat :=
  let total := sumCandidateBytes eligible
  let base := (total * 17) / 20
  match eligible with
  | c0 :: _ :: _ => if base < c0.deviceBytes then c0.deviceBytes else base
  | _ => base

/-- Direct per-arena packing (`maxGroups > 16`, lines 66-80). -/
def packDirect (maxGroups : Nat) : List Candidate → Nat → List ReclaimGroup → Nat → List ReclaimGroup × Nat
  | [], _, acc, offered => (acc.reverse, offered)
  | c :: cs, rem, acc, offered =>
      if acc.length ≥ maxGroups then
        (acc.reverse, offered)
      else if c.deviceBytes > rem then
        packDirect maxGroups cs rem acc offered
      else
        let g : ReclaimGroup := ⟨[c], c.deviceBytes, c.reloadBytes⟩
        packDirect maxGroups cs (rem - c.deviceBytes) (g :: acc) (offered + c.deviceBytes)

/-- Inner bucket fill loop (`lines 93-100`). -/
def fillBucket (bucketTarget : Nat) :
    List Candidate → Nat → List Candidate → Nat → Nat → FillStep
  | [], rem, picked, gDev, gRel => ⟨[], rem, picked.reverse, gDev, gRel⟩
  | c :: cs, rem, picked, gDev, gRel =>
      if gDev < bucketTarget then
        if c.deviceBytes > rem then
          fillBucket bucketTarget cs rem picked gDev gRel
        else
          fillBucket bucketTarget cs (rem - c.deviceBytes) (c :: picked)
            (gDev + c.deviceBytes) (gRel + c.reloadBytes)
      else
        ⟨c :: cs, rem, picked.reverse, gDev, gRel⟩

/-- Outer geometric bucketing loop (`lines 89-106`). -/
def packGeometric (bucketCap : Nat) :
    Nat → List Candidate → Nat → Nat → List ReclaimGroup → Nat → List ReclaimGroup × Nat
  | 0, _, _, _, acc, offered => (acc.reverse, offered)
  | fuel + 1, eligible, rem, target, acc, offered =>
      if eligible.isEmpty || acc.length ≥ bucketCap || rem == 0 then
        (acc.reverse, offered)
      else
        let lastBucket := acc.length + 1 == bucketCap
        let bucketTarget := if lastBucket then rem else min target rem
        let step := fillBucket bucketTarget eligible rem [] 0 0
        let acc' :=
          if step.picked.isEmpty then acc
          else ⟨step.picked, step.gDev, step.gRel⟩ :: acc
        let offered' :=
          if step.picked.isEmpty then offered
          else offered + step.gDev
        packGeometric bucketCap fuel step.rest step.rem (target * 2) acc' offered'

/-- Build the reclaim plan assuming `sortedInput` is already ordered by `latestUse` ascending. -/
def buildPlanFromOrdered (sortedInput : List Candidate) (maxGroups : Nat) : PlanResult :=
  if maxGroups == 0 then
    ⟨[], 0, 0, 0⟩
  else
    let eligible := sortedInput.filter isEligible
    let eligibleBytes := sumCandidateBytes eligible
    let maxRec := computeMaxReclaim eligible
    if eligible.isEmpty || maxRec == 0 then
      ⟨[], eligibleBytes, 0, maxRec⟩
    else if maxGroups > 16 then
      let res := packDirect maxGroups eligible maxRec [] 0
      ⟨res.1, eligibleBytes, res.2, maxRec⟩
    else
      let bucketCap := min maxGroups 6
      let denom := (1 <<< bucketCap) - 1
      let minUnit := 256 * 1024 * 1024
      let target := max minUnit ((maxRec + denom - 1) / denom)
      let res := packGeometric bucketCap eligible.length eligible maxRec target [] 0
      ⟨res.1, eligibleBytes, res.2, maxRec⟩

private theorem sumGroupBytes_append (xs ys : List ReclaimGroup) :
    sumGroupBytes (xs ++ ys) = sumGroupBytes xs + sumGroupBytes ys := by
  induction xs with
  | nil => simp [sumGroupBytes]
  | cons x xs ih => simp [sumGroupBytes, ih, Nat.add_assoc]

private theorem sumGroupBytes_reverse (xs : List ReclaimGroup) :
    sumGroupBytes xs.reverse = sumGroupBytes xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      simp [List.reverse_cons, sumGroupBytes_append, sumGroupBytes, ih, Nat.add_comm]

private theorem packDirect_invariants (maxGroups : Nat) (cs : List Candidate)
    (hElig : ∀ c ∈ cs, isEligible c = true)
    (rem : Nat) (acc : List ReclaimGroup) (offered : Nat)
    (hAccElig : ∀ g ∈ acc, ∀ c ∈ g.arenas, isEligible c = true)
    (hAccSum : sumGroupBytes acc = offered)
    (hAccLen : acc.length ≤ maxGroups) :
    let res := packDirect maxGroups cs rem acc offered
    (∀ g ∈ res.1, ∀ c ∈ g.arenas, isEligible c = true) ∧
    sumGroupBytes res.1 = res.2 ∧
    res.2 ≤ offered + rem ∧
    res.1.length ≤ maxGroups := by
  induction cs generalizing rem acc offered with
  | nil =>
      simp only [packDirect]
      refine ⟨?_, ?_, by omega, ?_⟩
      · intro g hg c hc
        exact hAccElig g (List.mem_reverse.mp hg) c hc
      · rw [sumGroupBytes_reverse]; exact hAccSum
      · rw [List.length_reverse]; exact hAccLen
  | cons c cs ih =>
      simp only [packDirect]
      by_cases hlen : acc.length ≥ maxGroups
      · simp only [hlen, ite_true]
        refine ⟨?_, ?_, by omega, ?_⟩
        · intro g hg c0 hc0
          exact hAccElig g (List.mem_reverse.mp hg) c0 hc0
        · rw [sumGroupBytes_reverse]; exact hAccSum
        · rw [List.length_reverse]; exact hAccLen
      · simp only [hlen, ite_false]
        by_cases hfit : c.deviceBytes > rem
        · simp only [hfit, ite_true]
          exact ih (fun x hx => hElig x (List.Mem.tail _ hx)) rem acc offered hAccElig hAccSum hAccLen
        · simp only [hfit, ite_false]
          have hcElig : isEligible c = true := hElig c (List.Mem.head _)
          have hStep := ih
            (fun x hx => hElig x (List.Mem.tail _ hx))
            (rem - c.deviceBytes)
            (⟨[c], c.deviceBytes, c.reloadBytes⟩ :: acc)
            (offered + c.deviceBytes)
            (by
              intro g hg x hx
              cases hg with
              | head =>
                  simp only [List.mem_singleton] at hx
                  subst hx; exact hcElig
              | tail _ hga => exact hAccElig g hga x hx)
            (by simp [sumGroupBytes, hAccSum, Nat.add_comm])
            (by simp; omega)
          refine ⟨hStep.1, hStep.2.1, ?_, hStep.2.2.2⟩
          omega

private theorem fillBucket_invariants (bucketTarget : Nat) (cs : List Candidate)
    (hElig : ∀ c ∈ cs, isEligible c = true)
    (rem : Nat) (picked : List Candidate) (gDev gRel : Nat)
    (hPickElig : ∀ c ∈ picked, isEligible c = true) :
    let res := fillBucket bucketTarget cs rem picked gDev gRel
    (∀ c ∈ res.rest, isEligible c = true) ∧
    (∀ c ∈ res.picked, isEligible c = true) ∧
    res.rem + res.gDev = rem + gDev := by
  induction cs generalizing rem picked gDev gRel with
  | nil =>
      simp only [fillBucket]
      exact ⟨(fun _ h => nomatch h), (fun c hc => hPickElig c (List.mem_reverse.mp hc)), trivial⟩
  | cons c cs ih =>
      simp only [fillBucket]
      by_cases hlt : gDev < bucketTarget
      · simp only [hlt, ite_true]
        by_cases hfit : c.deviceBytes > rem
        · simp only [hfit, ite_true]
          exact ih (fun x hx => hElig x (List.Mem.tail _ hx)) rem picked gDev gRel hPickElig
        · simp only [hfit, ite_false]
          have hcElig : isEligible c = true := hElig c (List.Mem.head _)
          have hStep := ih
            (fun x hx => hElig x (List.Mem.tail _ hx))
            (rem - c.deviceBytes)
            (c :: picked)
            (gDev + c.deviceBytes)
            (gRel + c.reloadBytes)
            (by
              intro x hx
              cases hx with
              | head => exact hcElig
              | tail _ hxp => exact hPickElig x hxp)
          refine ⟨hStep.1, hStep.2.1, ?_⟩
          omega
      · simp only [hlt, ite_false]
        exact ⟨hElig, (fun x hx => hPickElig x (List.mem_reverse.mp hx)), trivial⟩

private theorem packGeometric_invariants (bucketCap fuel : Nat) (cs : List Candidate)
    (hElig : ∀ c ∈ cs, isEligible c = true)
    (rem target : Nat) (acc : List ReclaimGroup) (offered : Nat)
    (hAccElig : ∀ g ∈ acc, ∀ c ∈ g.arenas, isEligible c = true)
    (hAccSum : sumGroupBytes acc = offered)
    (hAccLen : acc.length ≤ bucketCap) :
    let res := packGeometric bucketCap fuel cs rem target acc offered
    (∀ g ∈ res.1, ∀ c ∈ g.arenas, isEligible c = true) ∧
    sumGroupBytes res.1 = res.2 ∧
    res.2 ≤ offered + rem ∧
    res.1.length ≤ bucketCap := by
  induction fuel generalizing cs rem target acc offered with
  | zero =>
      simp only [packGeometric]
      refine ⟨?_, ?_, by omega, ?_⟩
      · intro g hg c hc
        exact hAccElig g (List.mem_reverse.mp hg) c hc
      · rw [sumGroupBytes_reverse]; exact hAccSum
      · rw [List.length_reverse]; exact hAccLen
  | succ f ih =>
      simp only [packGeometric]
      by_cases hstop : (cs.isEmpty || decide (acc.length ≥ bucketCap) || (rem == 0)) = true
      · simp only [hstop, ite_true]
        refine ⟨?_, ?_, by omega, ?_⟩
        · intro g hg c hc
          exact hAccElig g (List.mem_reverse.mp hg) c hc
        · rw [sumGroupBytes_reverse]; exact hAccSum
        · rw [List.length_reverse]; exact hAccLen
      · have hstopF : (cs.isEmpty || decide (acc.length ≥ bucketCap) || (rem == 0)) = false :=
          Bool.eq_false_iff.mpr hstop
        simp only [hstopF, Bool.false_eq_true, ite_false]
        have hlen_lt : acc.length < bucketCap := by
          simp only [Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq, not_or] at hstop
          omega
        let lastBucket := (acc.length + 1 == bucketCap)
        let bucketTarget := if lastBucket then rem else min target rem
        let step := fillBucket bucketTarget cs rem [] 0 0
        have hfill := fillBucket_invariants bucketTarget cs hElig rem [] 0 0 (fun _ h => nomatch h)
        have hsum_step : step.rem + step.gDev = rem := by
          have hs := hfill.2.2
          omega
        by_cases hemp : step.picked.isEmpty = true
        · have hStep := ih step.rest hfill.1 step.rem (target * 2) acc offered hAccElig hAccSum hAccLen
          simp only [step, bucketTarget, lastBucket] at hemp hStep hsum_step ⊢
          simp only [hemp, ite_true]
          exact ⟨hStep.1, hStep.2.1, by omega, hStep.2.2.2⟩
        · have hempF : step.picked.isEmpty = false := Bool.eq_false_iff.mpr hemp
          have hStep := ih step.rest hfill.1 step.rem (target * 2)
            (⟨step.picked, step.gDev, step.gRel⟩ :: acc) (offered + step.gDev)
            (by
              intro g hg c hc
              cases hg with
              | head => exact hfill.2.1 c hc
              | tail _ hga => exact hAccElig g hga c hc)
            (by simp [sumGroupBytes, hAccSum, Nat.add_comm])
            (by simp; omega)
          simp only [step, bucketTarget, lastBucket] at hempF hStep hsum_step ⊢
          simp only [hempF, Bool.false_eq_true, ite_false]
          exact ⟨hStep.1, hStep.2.1, by omega, hStep.2.2.2⟩

/-- **THM005 (Universal Safety, Conservation, and Bucket Bound of `build_plan`)**:
For EVERY input list of arenas `sortedInput` and EVERY `maxGroups`:
1. No permanent or zero-byte arena ever appears in any emitted group.
2. `offeredBytes = sumGroupBytes groups`.
3. `offeredBytes ≤ maxReclaim`.
4. When `maxGroups ≤ 16`, `groups.length ≤ min maxGroups 6`. -/
theorem reclaim_plan_conservation_and_safety
    (sortedInput : List Candidate) (maxGroups : Nat) :
    let plan := buildPlanFromOrdered sortedInput maxGroups
    (∀ g ∈ plan.groups, ∀ c ∈ g.arenas, c.permanent = false ∧ c.deviceBytes > 0) ∧
    sumGroupBytes plan.groups = plan.offeredBytes ∧
    plan.offeredBytes ≤ plan.maxReclaim ∧
    (maxGroups ≤ 16 → plan.groups.length ≤ min maxGroups 6) := by
  unfold buildPlanFromOrdered
  by_cases h0 : (maxGroups == 0) = true
  · simp only [h0, ite_true]
    have hmg : maxGroups = 0 := beq_iff_eq.mp h0
    exact ⟨(fun _ h => nomatch h), rfl, Nat.le_refl _, (fun _ => by simp [hmg])⟩
  · have h0F : (maxGroups == 0) = false := Bool.eq_false_iff.mpr h0
    simp only [h0F, Bool.false_eq_true, ite_false]
    let eligible := sortedInput.filter isEligible
    have hElig : ∀ c ∈ eligible, isEligible c = true := by
      intro c hc
      exact (List.mem_filter.mp hc).2
    by_cases hemp : (eligible.isEmpty || (computeMaxReclaim eligible == 0)) = true
    · simp only [eligible] at hemp ⊢
      simp only [hemp, ite_true]
      exact ⟨(fun _ h => nomatch h), rfl, Nat.zero_le _, (fun _ => Nat.zero_le _)⟩
    · have hempF : (eligible.isEmpty || (computeMaxReclaim eligible == 0)) = false :=
        Bool.eq_false_iff.mpr hemp
      simp only [eligible] at hempF ⊢
      simp only [hempF, Bool.false_eq_true, ite_false]
      by_cases hgt16 : maxGroups > 16
      · simp only [hgt16, ite_true]
        have hpack := packDirect_invariants maxGroups eligible hElig
          (computeMaxReclaim eligible) [] 0 (fun _ h => nomatch h) rfl (Nat.zero_le _)
        refine ⟨?_, hpack.2.1, ?_, fun hle => by omega⟩
        · intro g hg c hc
          have he := hpack.1 g hg c hc
          simp only [isEligible, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at he
          exact he
        · simpa using hpack.2.2.1
      · simp only [hgt16, ite_false]
        let bucketCap := min maxGroups 6
        let denom := (1 <<< bucketCap) - 1
        let target := max (256 * 1024 * 1024) ((computeMaxReclaim eligible + denom - 1) / denom)
        have hpack := packGeometric_invariants bucketCap eligible.length eligible hElig
          (computeMaxReclaim eligible) target [] 0 (fun _ h => nomatch h) rfl (Nat.zero_le _)
        refine ⟨?_, hpack.2.1, ?_, fun _ => hpack.2.2.2⟩
        · intro g hg c hc
          have he := hpack.1 g hg c hc
          simp only [isEligible, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at he
          exact he
        · simpa using hpack.2.2.1

/-- **THM006 (Counterexamples to Naive Spec Assumptions in `ds4_qwen4_reclaim_plan.h`)**:
1. Strict coldest-first prefix is FALSE: on ordered eligible arenas
   `[(idx=0, 100B, use=1), (idx=1, 900B, use=2), (idx=2, 100B, use=3)]`,
   `build_plan` selects arenas `0` and `2` while SKIPPING colder arena `1` (`use=2 < use=3`).
2. Strict 85% cap is FALSE for skewed 2-arena caches: on `[(idx=0, 900B), (idx=1, 100B)]`,
   the 2-arena override offers `900B > 850B = 85%` of `1000B`. -/
theorem reclaim_plan_coldest_prefix_and_85pct_counterexamples :
    (let xs : List Candidate := [
        ⟨0, 100, 100, 1, false⟩,
        ⟨1, 900, 900, 2, false⟩,
        ⟨2, 100, 100, 3, false⟩
      ]
     let plan := buildPlanFromOrdered xs 32
     let selectedIds := (plan.groups.map (fun g => g.arenas.map (·.index))).flatten
     selectedIds = [0, 2]) ∧
    (let ys : List Candidate := [
        ⟨0, 900, 900, 1, false⟩,
        ⟨1, 100, 100, 2, false⟩
      ]
     let plan := buildPlanFromOrdered ys 6
     plan.offeredBytes = 900 ∧ plan.offeredBytes * 20 > plan.eligibleBytes * 17) := by
  decide

end DS4.ReclaimPlan
