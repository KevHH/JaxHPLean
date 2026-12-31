/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.BinaryHead

/-! On copies of the same input, the fraction of class-one labels controls
every coordinate of the actual loss gradient. Hard labels realize any rational
frequency between zero and one. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer
open Filter Set
open scoped Topology
variable {h d L B : ℕ+}
local notation "S" => binaryShape h d L

/-- Binary probability of class one when the margin is logit zero minus logit one. -/
def classOneProb (m : ℝ) := Real.exp (-m) / (1 + Real.exp (-m))

/-- The fraction of the `B` labels that are class one. -/
def classOneShare (labels : Fin B → Fin 2) : ℝ :=
  average fun b ↦ if labels b = 0 then 0 else 1

private theorem copy_loss (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (labels : Fin B → Fin 2) :
    loss (B := B) (T := 1) r θ sl (fun _ _ ↦ u) (fun b _ ↦ labels b) =
      loss (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) +
        classOneShare labels * binaryMargin r θ sl u := by
  let f : Fin 2 → ℝ := logits r θ sl (fun _ : Fin 1 ↦ u) 0
  let ce := fun j ↦ Real.log (∑ v, Real.exp (f v)) - f j
  have single (j : Fin 2) : ce j = ce 0 + (if j = 0 then 0 else 1) * (f 0 - f 1) := by
    by_cases z : j = 0
    · simp [z]
    · have one : j = 1 := by fin_cases j <;> simp_all
      simp [ce, one]
  have avg1 (v : Fin ((1 : ℕ+) : ℕ) → ℝ) : average v = v 0 := by
    change average (ι := Fin 1) v = v 0
    simp [average]
    exact Finset.sum_singleton _ _
  have lhs : loss (B := B) (T := 1) r θ sl (fun _ _ ↦ u) (fun b _ ↦ labels b) =
      average (fun b ↦ ce (labels b)) :=
    congrArg average (funext fun _ ↦ avg1 _)
  have rhs : loss (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) = ce 0 :=
    (avg1 _).trans (avg1 _)
  rw [lhs, rhs]
  change average (fun b ↦ ce (labels b)) = ce 0 + classOneShare labels * (f 0 - f 1)
  unfold average
  simp_rw [single (labels _)]
  simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul,
    ← Finset.sum_mul, classOneShare, average, add_div]
  field_simp

/-- Every margin-gradient coordinate has the same signed multiplier for a
minibatch of identical inputs, including when both hard labels occur. -/
theorem copy_gradient (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (labels : Fin B → Fin 2) (p : Parameter S) :
    gradient (fun w ↦ loss (B := B) (T := 1) r w sl (fun _ _ ↦ u) (fun b _ ↦ labels b)) θ p =
      -(classOneProb (binaryMargin r θ sl u) - classOneShare labels) *
        gradient (fun w ↦ binaryMargin r w sl u) θ p := by
  let margin := fun w : Weights S ↦ binaryMargin r w sl u
  have scores := logits_differentiable r (θ := id) (z := θ)
      (fun _ ↦ by fun_prop) sl (fun _ : Fin 1 ↦ u) 0
  have diff : DifferentiableAt ℝ margin θ := (scores 0).sub (scores 1)
  have dm : HasDerivAt (fun a ↦ margin (Function.update θ p a)) (gradient margin θ p) (θ p) :=
    ((show DifferentiableAt ℝ margin (Function.update θ p (θ p)) by simpa using diff).comp (θ p)
      (hasDerivAt_update θ p (θ p)).differentiableAt).hasDerivAt
  have base := gradient_hasDerivAt (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) p
  have sum := (base.add (dm.const_mul (classOneShare labels))).deriv
  change deriv _ _ = _
  simp_rw [copy_loss r _ sl u labels]
  apply sum.trans
  rw [singleton_loss_gradient]
  dsimp only [margin, classOneProb]; ring

/-- Label the first k of B copies with class one and the remaining copies with zero. -/
def countedLabels (B : ℕ+) (k : ℕ) (i : Fin B) : Fin 2 := if i.val < k then 1 else 0

theorem counted_share (B : ℕ+) {k : ℕ} (hk : k ≤ B) : classOneShare (countedLabels B k) = (k : ℝ) /
    B := by
  have count (i : Fin B) : (if countedLabels B k i = 0 then 0 else 1 : ℝ) =
      if i.val < k then 1 else 0 := by by_cases less : i.val < k <;> simp [countedLabels, less]
  simp only [classOneShare, average, count, Finset.sum_boole, Fin.card_filter_val_lt,
    min_eq_right hk, Fintype.card_fin]

/-- Use one fewer class-one example than the rounded-down predicted count.
This leaves a strictly positive residual even if B*q is an integer. -/
def lowerCount (B : ℕ+) (q : ℝ) := ⌊(B : ℝ) * q⌋₊ - 1

theorem lower_count_error (B : ℕ+) {q : ℝ} (low : 2 ≤ (B : ℝ) * q) (high : q < 1) :
    let k := lowerCount B q
    0 < k ∧ k < B ∧ q - classOneShare (countedLabels B k) ∈ Ioc 0 (2 / (B : ℝ)) := by
  let x := (B : ℝ) * q
  let n := ⌊x⌋₊
  have bp : 0 < (B : ℝ) := by positivity
  have pos : 0 ≤ x := (by norm_num : (0 : ℝ) ≤ 2).trans low
  have sn : 2 ≤ n := Nat.le_floor (by simpa using low)
  have exactCount : (lowerCount B q : ℝ) = n - 1 :=
      Nat.cast_sub (by omega : 1 ≤ n) |>.trans (by simp)
  have below : n < B := (Nat.floor_lt pos).mpr (by simpa [x] using mul_lt_mul_of_pos_left high bp)
  have klt : lowerCount B q < B := (Nat.sub_le n 1).trans_lt below
  refine ⟨by change 0 < n - 1; omega, klt, ?_⟩
  rw [counted_share B klt.le, exactCount]
  have f := Nat.floor_le pos
  have upper := Nat.lt_floor_add_one x
  constructor
  · apply sub_pos.mpr ((div_lt_iff₀ bp).mpr ?_)
    change (n : ℝ) - 1 < q * B
    rw [mul_comm]; linarith only [f]
  · change q - ((n : ℝ) - 1) / B ≤ 2 / B
    rw [sub_div' bp.ne', div_le_div_iff_of_pos_right bp, mul_comm q]
    linarith only [upper]

/-- Every sufficiently large prescribed batch size gives a genuine hard-label
mixture whose share approximates q from below with error at most w. -/
theorem eventually_counted_share {q w : ℝ} (hq : 0 < q) (h₁ : q < 1) (hw : 0 < w) :
    ∃ n : ℕ, ∀ B : ℕ+, n ≤ B →
      let k := lowerCount B q
      0 < k ∧ k < B ∧ q - classOneShare (countedLabels B k) ∈ Ioc 0 w := by
  obtain ⟨n, hn⟩ := exists_nat_gt (max (2 / q) (2 / w))
  refine ⟨n, ?_⟩
  intro B large
  have le : (max (2 / q) (2 / w)) ≤ (B : ℝ) := hn.le.trans (by exact_mod_cast large)
  obtain ⟨kp, kb, gap⟩ := lower_count_error B ((div_le_iff₀ hq).mp ((le_max_left ..).trans le)) h₁
  exact ⟨kp, kb, gap.1, gap.2.trans ((div_le_iff₀ (by positivity : 0 < (B : ℝ))).mpr (by
    simpa only [mul_comm w] using (div_le_iff₀ hw).mp ((le_max_right ..).trans le)))⟩

end JaxHPLean.Transformer
