/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.IR.RungeKuttaSyntax
public import Mathlib.Analysis.SpecificLimits.Normed
public import Mathlib.Topology.Algebra.Module.Basic
public import Mathlib.Tactic.FunProp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.NormNum

/-!
# Explicit Runge–Kutta steps

`T.step G θ` is one step of the method `T` on the flow `θ' = G θ`. The step size
is absorbed in `G`. For an optimizer, `G` is minus the learning rate times the
gradient, and `euler` is plain gradient descent.

* `step_map`: a linear map that carries one vector field to another carries the
  steps as well. Every later theorem about Runge–Kutta training rests on it.
* `step_eigen`: on a linear flow a step multiplies the error by the polynomial
  `T.stability`, which is the Taylor polynomial of `exp` of degree 1, 2 and 4
  for `euler`, `heun` and `rk4`.
* `euler_stable_iff`, `heun_stable_iff`, `rk4_stable_iff`: the exact step sizes
  at which that factor is below one in absolute value.
-/

@[expose] public section

noncomputable section
namespace JaxHPLean.RungeKutta
open Filter
open scoped Topology

variable {E F : Type*} [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]

/-- The sum of the stages `ks` with coefficients `c`. -/
def combine (c : List ℚ) (ks : List E) : E :=
  (List.zipWith (fun (a : ℚ) k ↦ (a : ℝ) • k) c ks).sum

/-- The stages. Each one evaluates `G` at `θ` plus a combination of the earlier ones. -/
def stages (G : E → E) (θ : E) : List (List ℚ) → List E → List E
  | [], ks => ks
  | row :: rows, ks => stages G θ rows (ks ++ [G (θ + combine row ks)])

/-- One step of the method on the flow `θ' = G θ`. -/
def Tableau.step (T : Tableau) (G : E → E) (θ : E) : E := θ + combine T.b (stages G θ T.a [])

theorem euler_step (G : E → E) (θ : E) : euler.step G θ = θ + G θ := by
  simp [Tableau.step, euler, stages, combine]

/-- A zero coefficient lets us omit the corresponding stage from the combination. -/
private theorem combine_erase (c : List ℚ) (ks : List E) (i : ℕ) (h : c[i]? = some 0) :
    combine (c.eraseIdx i) (ks.eraseIdx i) = combine c ks := by
  induction i generalizing c ks with
  | zero =>
    cases c <;> cases ks <;> simp_all [combine]
  | succ i ih =>
    cases c with
    | nil => simp at h
    | cons a c =>
      cases ks with
      | nil => simp [combine]
      | cons k ks =>
        simpa [combine] using ih c ks (by simpa using h)

/-- If no remaining stage uses column `i`, omitting that column and its stored slope
commutes with computing the remaining stages. -/
private theorem stages_erase (G : E → E) (θ : E) (rows : List (List ℚ)) (ks : List E)
    (i : ℕ) (hi : i < ks.length) (h : ∀ r ∈ rows, r[i]? = some 0) :
    stages G θ (rows.map (·.eraseIdx i)) (ks.eraseIdx i) =
      (stages G θ rows ks).eraseIdx i := by
  induction rows generalizing ks with
  | nil => rfl
  | cons row rows ih =>
    simp only [List.forall_mem_cons] at h
    rw [List.map_cons, stages, stages, combine_erase row ks i h.1,
      ← List.eraseIdx_append_of_lt_length hi]
    exact ih _ (by simp; omega) h.2

/-- Pruning a suffix preserves its final weighted sum for any prefix of stored slopes. -/
private theorem pruneStages_sum (G : E → E) (θ : E) (rows : List (List ℚ)) (b : List ℚ)
    (ks : List E) :
    let T := pruneStages ks.length rows b
    combine T.b (stages G θ T.a ks) = combine b (stages G θ rows ks) := by
  induction rows generalizing ks with
  | nil => rfl
  | cons row rows ih =>
    let k := G (θ + combine row ks)
    let tail := pruneStages (ks.length + 1) rows b
    have e := ih (ks ++ [k])
    simp only [List.length_append, List.length_singleton] at e
    simp only [pruneStages, stages]
    split
    · rename_i h
      have hks : (ks ++ [k]).eraseIdx ks.length = ks := by
        rw [List.eraseIdx_append_of_length_le (le_refl _)]
        simp
      have hs := stages_erase G θ tail.a (ks ++ [k]) ks.length (by simp) h.2
      rw [hks] at hs
      rw [hs, combine_erase _ _ _ h.1]
      exact e
    · exact e

/-- A removed column contributes its coefficient times the stored slope. -/
private theorem combine_column (c : List ℚ) (ks : List E) (j : ℕ) (k : E)
    (h : ks[j]? = some k) :
    ((c[j]?.getD 0 : ℚ) : ℝ) • k + combine (c.eraseIdx j) (ks.eraseIdx j) = combine c ks := by
  induction j generalizing c ks with
  | zero => cases c <;> cases ks <;> simp_all [combine]
  | succ j ih =>
    cases ks with
    | nil => simp at h
    | cons v ks =>
      cases c with
      | nil => simp [combine]
      | cons a c =>
        simpa [combine, add_left_comm] using congrArg ((a : ℝ) • v + ·)
          (ih c ks (by simpa using h))

/-- Combining the coefficients of equal slopes preserves a row's weighted sum. -/
private theorem combine_merge (c : List ℚ) (ks : List E) (i j : ℕ) (k : E)
    (lt : i < j) (hi : ks[i]? = some k) (hj : ks[j]? = some k) :
    combine (mergeColumn i j c) (ks.eraseIdx j) = combine c ks := by
  induction i generalizing j c ks with
  | zero =>
    obtain _ | j := j
    · omega
    obtain _ | ⟨v, ks⟩ := ks
    · simp at hi
    simp only [List.getElem?_cons_zero, Option.some.injEq] at hi
    subst v
    cases c with
    | nil => simp [mergeColumn, combine]
    | cons a c =>
      simpa [mergeColumn, combine, add_smul, add_assoc] using
        congrArg ((a : ℝ) • k + ·) (combine_column c ks j k (by simpa using hj))
  | succ i ih =>
    obtain _ | j := j
    · omega
    obtain _ | ⟨v, ks⟩ := ks
    · simp at hi
    cases c with
    | nil => simp [mergeColumn, combine]
    | cons a c =>
      simpa [mergeColumn, combine] using ih c ks j (by omega) (by simpa using hi)
        (by simpa using hj)

/-- Once two slopes agree, transferring the later column preserves all subsequent
evaluations and the final update. -/
private theorem merge_sum (G : E → E) (θ : E) (rows : List (List ℚ)) (b : List ℚ)
    (ks : List E) (i j : ℕ) (k : E) (lt : i < j) (hi : ks[i]? = some k)
    (hj : ks[j]? = some k) :
    combine (mergeColumn i j b) (stages G θ (rows.map (mergeColumn i j)) (ks.eraseIdx j)) =
      combine b (stages G θ rows ks) := by
  induction rows generalizing ks with
  | nil => exact combine_merge b ks i j k lt hi hj
  | cons row rows ih =>
    have h := (List.getElem?_eq_some_iff.mp hj).choose
    rw [List.map_cons, stages, stages, combine_merge row ks i j k lt hi hj,
      ← List.eraseIdx_append_of_lt_length h]
    exact ih _ (by rwa [List.getElem?_append_left (lt.trans h)])
      (by rwa [List.getElem?_append_left h])

/-- Earlier rows padded to the current width describe the slopes already stored.
Merging a matching row preserves the method's final weighted sum. -/
private theorem mergeStage_sum (G : E → E) (θ : E) (rows : List (List ℚ)) (b : List ℚ)
    (prev : List (List ℚ)) (ks : List E) (hlen : prev.length = ks.length)
    (width : ∀ r ∈ prev, r.length = ks.length)
    (stored : prev.map (fun r ↦ G (θ + combine r ks)) = ks) :
    let T := mergeStage prev rows b
    combine T.b (stages G θ T.a ks) = combine b (stages G θ rows ks) := by
  induction rows generalizing prev ks with
  | nil => rfl
  | cons row rows ih =>
    let k := G (θ + combine row ks)
    simp only [mergeStage, stages]
    split
    · rename_i h
      have lt := List.idxOf_lt_length_iff.mpr h
      have hi : ks[prev.idxOf row]? = some k := by
        have e := congrArg (fun l : List E ↦ l[prev.idxOf row]?) stored
        simpa [List.getElem?_map, List.getElem?_idxOf h, k] using e.symm
      rw [hlen] at lt ⊢
      have e := merge_sum G θ rows b (ks ++ [k]) _ _ k lt
        (by rwa [List.getElem?_append_left lt]) (by simp)
      rw [List.eraseIdx_append_of_length_le (le_refl _)] at e
      simpa using e
    split
    · rename_i hr
      have widths : ∀ r ∈ prev ++ [row], r.length = ks.length := by
        intro r h
        rcases List.mem_append.mp h with h | h
        · exact width r h
        · rw [List.mem_singleton.mp h, hr, hlen]
      refine ih _ (ks ++ [k]) (by simp [hlen]) ?_ ?_
      · intro r h
        obtain ⟨a, ha, rfl⟩ := List.mem_map.mp h
        simp [widths a ha]
      · rw [List.map_map]
        have pad (r : List ℚ) (h : r ∈ prev ++ [row]) :
            combine (r ++ [0]) (ks ++ [k]) = combine r ks := by
          simp [combine, List.zipWith_append (widths r h)]
        rw [List.map_congr_left (g := fun r ↦ G (θ + combine r ks))
          (fun r h ↦ by simp [pad r h]), List.map_append, stored]
        rfl
    · rfl

/-- Every pass preserves the update on an arbitrary vector field. -/
private theorem reduceStages_step (T : Tableau) (G : E → E) (θ : E) (n : ℕ) :
    (reduceStages n T).step G θ = T.step G θ := by
  induction n generalizing T with
  | zero => rfl
  | succ n ih =>
    let P := pruneStages 0 T.a T.b
    have h : (mergeStage [] P.a P.b).step G θ = T.step G θ := by
      unfold Tableau.step
      exact congrArg (θ + ·) ((mergeStage_sum G θ P.a P.b [] [] rfl (by simp) rfl).trans
        (pruneStages_sum G θ T.a T.b []))
    simp only [reduceStages]
    split
    · exact (ih _).trans h
    · exact h

/-- Removing unused stages and merging repeated stages preserves the step on every field. -/
theorem Tableau.reduce_step (T : Tableau) (G : E → E) (θ : E) :
    T.reduce.step G θ = T.step G θ :=
  reduceStages_step T G θ T.a.length

/-! ## Linear maps carry steps to steps -/

theorem combine_map (L : E →ₗ[ℝ] F) (c : List ℚ) (ks : List E) :
    combine c (ks.map L) = L (combine c ks) := by
  induction c generalizing ks with
  | nil => simp [combine]
  | cons a c ih =>
    cases ks with
    | nil => simp [combine]
    | cons k ks => simpa [combine] using ih ks

theorem stages_map (L : E →ₗ[ℝ] F) {G : E → E} {H : F → F} {θ : E} {φ : F}
    (h : ∀ v, H (φ + L v) = L (G (θ + v))) (rows : List (List ℚ)) (ks : List E) :
    stages H φ rows (ks.map L) = (stages G θ rows ks).map L := by
  induction rows generalizing ks with
  | nil => rfl
  | cons row rows ih =>
    rw [stages, stages, combine_map, h, ← ih]
    simp

/-- If `L` carries the field `G` around `θ` to the field `H` around `φ`, it
carries the displacement of a step to the displacement of a step. -/
theorem step_map (L : E →ₗ[ℝ] F) {G : E → E} {H : F → F} {θ : E} {φ : F}
    (h : ∀ v, H (φ + L v) = L (G (θ + v))) (T : Tableau) :
    T.step H φ = φ + L (T.step G θ - θ) := by
  have e := stages_map L h T.a []
  rw [List.map_nil] at e
  rw [Tableau.step, Tableau.step, e, combine_map, add_sub_cancel_left]

/-! ## Linear flows -/

/-- Starting at `x`, take `t` steps of the method `T` along the fields `G 0, …, G (t - 1)`. -/
def run {X : Type*} [AddCommGroup X] [Module ℝ X] (T : Tableau) (G : ℕ → X → X) (x : X) : ℕ → X
  | 0 => x
  | t + 1 => T.step (G t) (run T G x t)

/-- **One principle behind every reparametrization result.** If a linear map carries each
field `G t` to `H t`, it carries every iterate of every explicit Runge–Kutta method. -/
theorem run_map (L : E →ₗ[ℝ] F) (T : Tableau) {G : ℕ → E → E} {H : ℕ → F → F}
    (h : ∀ t θ, H t (L θ) = L (G t θ)) (θ : E) (t : ℕ) :
    run T H (L θ) t = L (run T G θ t) := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [run, run, ih, step_map L (G := G t) (θ := run T G θ t)
      (fun v ↦ by rw [← map_add, h]), map_sub, add_sub_cancel]

/-- On a constant field a step moves by the sum of the final weights times the field, if
there is one final weight per stage. -/
theorem step_const (T : Tableau) (hb : T.b.length = T.a.length) (v θ : E) :
    T.step (fun _ ↦ v) θ = θ + ((T.b.sum : ℚ) : ℝ) • v := by
  have hs (rows : List (List ℚ)) (ks : List E) :
      stages (fun _ ↦ v) θ rows ks = ks ++ List.replicate rows.length v := by
    induction rows generalizing ks with
    | nil => simp [stages]
    | cons row rows ih => simp [stages, ih, List.replicate_succ]
  have hc (c : List ℚ) : combine c (List.replicate c.length v) = (c.sum : ℝ) • v := by
    induction c with
    | nil => simp [combine]
    | cons a c ih => simpa [combine, List.replicate_succ, add_smul] using ih
  rw [Tableau.step, hs, List.nil_append, ← hb, hc]

/-- The factor by which one step multiplies the solution of `r' = z r`. -/
def Tableau.stability (T : Tableau) (z : ℝ) : ℝ := T.step (fun r ↦ z * r) 1

/-- Along an eigendirection `v` of a flow with rest point `y`, a step multiplies
the error by `T.stability z`. For gradient descent on a least squares problem,
`z` is minus the learning rate times an eigenvalue of the kernel. -/
theorem step_eigen (T : Tableau) {H : E → E} {y v : E} {z : ℝ}
    (h : ∀ s : ℝ, H (y + s • v) = (z * s) • v) :
    T.step H (y + v) = y + T.stability z • v := by
  have e := step_map (LinearMap.toSpanSingleton ℝ E v) (G := fun r : ℝ ↦ z * r) (H := H)
    (θ := 1) (φ := y + v) (fun s ↦ by
      have := h (1 + s)
      rw [add_smul, one_smul, ← add_assoc] at this
      simpa using this) T
  rw [e, Tableau.stability, LinearMap.toSpanSingleton_apply, sub_smul, one_smul]
  abel

/-- The scalar case, with rest point `y`. -/
theorem step_linear (T : Tableau) (z y r : ℝ) :
    T.step (fun f ↦ z * (f - y)) r - y = T.stability z * (r - y) := by
  have e := step_eigen T (H := fun f : ℝ ↦ z * (f - y)) (y := y) (v := r - y) (z := z)
    (fun s ↦ by simp; ring)
  rw [add_sub_cancel] at e
  rw [e, smul_eq_mul]
  ring

theorem combine_cast (c ks : List ℚ) :
    combine c (ks.map fun k : ℚ ↦ (k : ℝ)) = ((dot c ks : ℚ) : ℝ) := by
  induction c generalizing ks with
  | nil => simp [combine, dot]
  | cons a c ih =>
    cases ks with
    | nil => simp [combine, dot]
    | cons k ks => simpa [combine, dot] using ih ks

theorem stages_cast (z : ℚ) (rows : List (List ℚ)) (ks : List ℚ) :
    stages (fun r : ℝ ↦ (z : ℝ) * r) 1 rows (ks.map fun k : ℚ ↦ (k : ℝ)) =
      (stagesRat z rows ks).map fun k : ℚ ↦ (k : ℝ) := by
  induction rows generalizing ks with
  | nil => rfl
  | cons row rows ih =>
    rw [stages, stagesRat, combine_cast, ← ih]
    simp

/-- The exact rational computation agrees with the real factor. -/
theorem stability_cast (T : Tableau) (z : ℚ) : T.stability z = (T.stabilityRat z : ℚ) := by
  have e := stages_cast z T.a []
  rw [List.map_nil] at e
  rw [Tableau.stability, Tableau.step, e, combine_cast, Tableau.stabilityRat]
  push_cast
  rfl

theorem euler_stability (z : ℝ) : euler.stability z = 1 + z := by
  simp [Tableau.stability, Tableau.step, euler, stages, combine]

theorem heun_stability (z : ℝ) : heun.stability z = 1 + z + z ^ 2 / 2 := by
  simp [Tableau.stability, Tableau.step, heun, stages, combine]
  ring

theorem rk4_stability (z : ℝ) :
    rk4.stability z = 1 + z + z ^ 2 / 2 + z ^ 3 / 6 + z ^ 4 / 24 := by
  simp [Tableau.stability, Tableau.step, rk4, stages, combine]
  ring

/-! ## Stable step sizes

Here `x` is the learning rate times the curvature. -/

theorem euler_stable_iff (x : ℝ) : |euler.stability (-x)| < 1 ↔ 0 < x ∧ x < 2 := by
  rw [euler_stability, abs_lt]
  constructor <;> rintro ⟨h₁, h₂⟩ <;> constructor <;> linarith

theorem heun_stable_iff (x : ℝ) : |heun.stability (-x)| < 1 ↔ 0 < x ∧ x < 2 := by
  rw [heun_stability, abs_lt]
  constructor
  · rintro ⟨-, h⟩
    constructor <;> by_contra hx <;> push Not at hx <;> nlinarith
  · rintro ⟨h₁, h₂⟩
    constructor <;> nlinarith [sq_nonneg (x - 1)]

/-- The right end of the interval is the real root of `x³ - 4x² + 12x - 24`,
about 2.785. -/
theorem rk4_stable_iff (x : ℝ) :
    |rk4.stability (-x)| < 1 ↔ 0 < x ∧ x ^ 3 - 4 * x ^ 2 + 12 * x < 24 := by
  have low : 0 < 1 + -x + (-x) ^ 2 / 2 + (-x) ^ 3 / 6 + (-x) ^ 4 / 24 := by
    nlinarith [sq_nonneg (x ^ 2 - 2 * x), sq_nonneg (x - 2), sq_nonneg (x ^ 2 - 2 * x - 1)]
  have gap : 1 + -x + (-x) ^ 2 / 2 + (-x) ^ 3 / 6 + (-x) ^ 4 / 24 - 1 =
      x * (x ^ 3 - 4 * x ^ 2 + 12 * x - 24) / 24 := by ring
  rw [rk4_stability, abs_lt]
  constructor
  · rintro ⟨-, h⟩
    have neg : x * (x ^ 3 - 4 * x ^ 2 + 12 * x - 24) < 0 := by linarith
    rcases mul_neg_iff.mp neg with ⟨h₁, h₂⟩ | ⟨h₁, h₂⟩
    · exact ⟨h₁, by linarith⟩
    · nlinarith [sq_nonneg x, mul_nonneg_of_nonpos_of_nonpos h₁.le h₁.le]
  · rintro ⟨h₁, h₂⟩
    have neg := mul_neg_of_pos_of_neg h₁ (by linarith : x ^ 3 - 4 * x ^ 2 + 12 * x - 24 < 0)
    constructor <;> linarith

/-! ## Continuity in parameters -/

theorem continuous_combine [TopologicalSpace E] [ContinuousAdd E] [ContinuousSMul ℝ E]
    {X : Type*} [TopologicalSpace X] (c : List ℚ) (ks : List (X → E))
    (hk : ∀ k ∈ ks, Continuous k) : Continuous fun x ↦ combine c (ks.map (· x)) := by
  induction c generalizing ks with
  | nil => simpa [combine] using continuous_const
  | cons a c ih =>
    cases ks with
    | nil => simpa [combine] using continuous_const
    | cons k ks =>
      simp only [List.mem_cons, forall_eq_or_imp] at hk
      simpa [combine] using! (hk.1.const_smul (a : ℝ)).add (ih ks hk.2)

/-- A step depends continuously on any parameter of the field and the start. -/
theorem continuous_step [TopologicalSpace E] [ContinuousAdd E] [ContinuousSMul ℝ E]
    {X : Type*} [TopologicalSpace X] (T : Tableau) {G : X → E → E} {θ : X → E}
    (hG : Continuous fun q : X × E ↦ G q.1 q.2) (hθ : Continuous θ) :
    Continuous fun x ↦ T.step (G x) (θ x) := by
  have key (rows : List (List ℚ)) (ks : List (X → E)) (hk : ∀ k ∈ ks, Continuous k) :
      ∃ ks' : List (X → E), (∀ k ∈ ks', Continuous k) ∧
        ∀ x, stages (G x) (θ x) rows (ks.map (· x)) = ks'.map (· x) := by
    induction rows generalizing ks with
    | nil => exact ⟨ks, hk, fun _ ↦ rfl⟩
    | cons row rows ih =>
      obtain ⟨ks', h, e⟩ := ih (ks ++ [fun x ↦ G x (θ x + combine row (ks.map (· x)))]) (by
        simp only [List.mem_append, List.mem_singleton]
        rintro k (hk' | rfl)
        · exact hk k hk'
        · exact hG.comp (continuous_id.prodMk (hθ.add (continuous_combine row ks hk))))
      exact ⟨ks', h, fun x ↦ by rw [stages, ← e x]; simp⟩
  obtain ⟨ks', h, e⟩ := key T.a [] (by simp)
  have e' : (fun x ↦ T.step (G x) (θ x)) = fun x ↦ θ x + combine T.b (ks'.map (· x)) := by
    funext x
    rw [Tableau.step, ← e x, List.map_nil]
  rw [e']
  exact hθ.add (continuous_combine T.b ks' h)

end JaxHPLean.RungeKutta
