/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.MLP.MLPGates
public import JaxHPLean.CompleteP.Initialization.TransformerStack

/-! Trace the fixed-rate upper bound to the learned input normalization.
The estimate is pointwise in the parameter displacement. In particular, the
normalization direction may depend on the same up matrix that acts on it. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open GaussianMatrix MeasureTheory ProbabilityTheory Filter Set
open scoped NNReal Topology
variable {s : Shape}

/-- Response of the original up projection to a change in the normalized
input, keeping the residual stream x fixed. -/
def normInputImage (r : Recipe) (θ next : Weights s) (l : Layer s) (x : Channel s → ℝ)
    (j : Hidden s) :=
  ∑ i, θ (.up l j i) * (normalize r next (.mlp l) x i - normalize r θ (.mlp l) x i)

private theorem matrix_delta (r : Recipe) (θ next : Weights s) (l : Layer s) {η : ℝ}
    (move : ∀ p, |next p - θ p| ≤ (group r η 1 1 0 p).rate) :
    (∀ j i, |next (.up l j i) - θ (.up l j i)| ≤ η * r.baseWidth / (Fintype.card (Channel s) : ℝ)) ∧
    (∀ i j, |next (.down l i j) - θ (.down l i j)| ≤ η * r.baseWidth /
        (Fintype.card (Channel s) : ℝ)) := by
  constructor <;> intro i j
  · apply (move (.up l i j)).trans_eq
    simp only [group, CompleteP.multiplier, widthRatio, Channel, Fintype.card_prod,
        Fintype.card_fin, Nat.cast_mul]; field_simp
  · apply (move (.down l i j)).trans_eq
    simp only [group, CompleteP.multiplier, widthRatio, Channel, Fintype.card_prod,
        Fintype.card_fin, Nat.cast_mul]; field_simp

/-- All preactivation change apart from the original up matrix applied to
the normalization change is uniformly bounded coordinate by coordinate. -/
theorem preactivation_minus_norm_image (r : Recipe) (θ next : Weights s) (l : Layer s)
    (x : Channel s → ℝ)
    {η : ℝ} (hr : 0 ≤ η) (small : η ≤ 1) (fixed : initialized θ = θ)
    (move : ∀ p, |next p - θ p| ≤ (group r η 1 1 0 p).rate) (j : Hidden s) :
    |(mlpPreactivation r next l x j - mlpPreactivation r θ l x j) - normInputImage r θ next l x j|
      ≤ η * (1 + 3 * r.baseWidth) := by
  let z := normalize r θ (.mlp l) x
  let z' := normalize r next (.mlp l) x
  let db := next (.upBias l j) - θ (.upBias l j)
  let W := fun ik : Channel s × Channel s ↦ next (.up l j ik.2) - θ (.up l j ik.2)
  have bp : (0 : ℝ) ≤ r.baseWidth := Nat.cast_nonneg _
  obtain ⟨old, diff⟩ := normalization_update_bounds r θ next (.mlp l) x hr fixed
    (fun i ↦ by simpa only [group, CompleteP.multiplier, mul_one] using move (.gain (.mlp l) i))
    (fun i ↦ by simpa only [group, CompleteP.multiplier, mul_one] using move (.shift (.mlp l) i))
  have nz : rms z' ≤ 3 := by
    have eq : z' = (z' - z) + z := by abel
    have tri := rms_add (z' - z) z
    rw [← eq] at tri
    linarith only [tri, old, diff, small]
  have row := (entry_bound W (fun _ i ↦ (matrix_delta r θ next l move).1 j i) z' 0).trans
    (mul_le_mul_of_nonneg_left ((avgAbs_le_rms z').trans nz) (mul_nonneg hr bp))
  have bias : |db| ≤ η :=
      by simpa only [db, group, CompleteP.multiplier, mul_one] using move (.upBias l j)
  have eq : (mlpPreactivation r next l x j - mlpPreactivation r θ l x j) -
      normInputImage r θ next l x j =
      db + applyMatrix W z' 0 := by
    simp only [db, W, z', mlpPreactivation, affine, normInputImage, applyMatrix, mul_sub, sub_mul,
        Finset.sum_sub_distrib]; ring
  rw [eq]; exact (abs_add_le _ _).trans ((add_le_add bias row).trans_eq (by ring))

private theorem square_perturbation {ι : Type*} [Fintype ι] [Nonempty ι] (x z : ι → ℝ)
    {k : ℝ} (near : ∀ i, |x i - z i| ≤ k) :
    rms (fun i ↦ x i ^ 2) ≤ 2 * rms (fun i ↦ z i ^ 2) + 2 * k ^ 2 := by
  let y := fun i ↦ 2 * z i ^ 2 + (2 * k ^ 2)
  have dom (i) : |x i ^ 2| ≤ 1 * |y i| := by
    have bound := pow_le_pow_left₀ (abs_nonneg _) (near i) 2
    rw [sq_abs] at bound
    simp only [y, one_mul, abs_of_nonneg (sq_nonneg (x i)),
        abs_of_nonneg (by positivity : 0 ≤ 2 * z i ^ 2 + 2 * k ^ 2)]
    nlinarith only [bound, sq_nonneg (x i - 2 * z i)]
  have rhs := rms_add (fun i ↦ 2 * z i ^ 2) (fun _ : ι ↦ 2 * k ^ 2)
  have cn := rms_sup (fun _ : ι ↦ 2 * k ^ 2)
      (by positivity) (fun _ ↦ (abs_of_nonneg (by positivity)).le)
  rw [rms_scale, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)] at rhs
  simpa only [one_mul] using (rms_dominate _ y zero_le_one dom).trans
    (by rw [one_mul]; exact rhs.trans (add_le_add le_rfl cn))

/-- The fourth moment of the complete preactivation change is controlled by
the image of the learned normalization direction and the entrywise budgets. -/
theorem preactivation_change_fourth (r : Recipe) (θ next : Weights s) (l : Layer s)
    (x : Channel s → ℝ)
    {η J : ℝ} (hr : 0 ≤ η) (small : η ≤ 1) (fixed : initialized θ = θ)
    (move : ∀ p, |next p - θ p| ≤ (group r η 1 1 0 p).rate)
    (image : rms (fun j ↦ normInputImage r θ next l x j ^ 2) ≤ η ^ 2 * J) :
    rms (fun j ↦ (mlpPreactivation r next l x j - mlpPreactivation r θ l x j) ^ 2) ≤ η ^ 2 *
        (2 * J + 2 * (1 + 3 * r.baseWidth) ^ 2) := by
  have sq := square_perturbation _ (normInputImage r θ next l x)
    (preactivation_minus_norm_image r θ next l x hr small fixed move)
  exact sq.trans (by nlinarith only [image])

/-- An N-channel slice of the 4N hidden units has RMS at most twice
the RMS over all hidden units. No independence is needed. -/
theorem rms_hidden_slice (z : Hidden s → ℝ) (b : Fin 4) :
    rms (fun i ↦ z (hiddenIndex s (b, i))) ≤ 2 * rms z := by
  apply (sq_le_sq₀ (Real.sqrt_nonneg _)
    (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) (Real.sqrt_nonneg _))).mp
  change rms (fun i ↦ z (hiddenIndex s (b, i))) ^ 2 ≤ (2 * rms z) ^ 2
  rw [mul_pow, rms_sq, rms_sq]
  let S := fun a : Fin 4 ↦ ∑ i, z (hiddenIndex s (a, i)) ^ 2
  have one := Finset.single_le_sum (f := S) (fun a _ ↦ Finset.sum_nonneg (fun i _ ↦ sq_nonneg _))
      (Finset.mem_univ b)
  have total : (∑ j, z j ^ 2) = ∑ a, S a := by
    rw [← (hiddenIndex s).sum_comp (fun j ↦ z j ^ 2), Fintype.sum_prod_type]
  unfold meanSquare average
  rw [hidden_card, total]
  change S b / _ ≤ (2 : ℝ) ^ 2 * ((∑ a, S a) / (4 * _))
  exact (div_le_div_of_nonneg_right one (by positivity)).trans_eq (by ring)

private theorem gate_change_bound {ι : Type*} [Fintype ι] (y h : ι → ℝ)
    {η Y J : ℝ} (hr : 0 < η) (small : η ≤ 1) (jp : 0 ≤ J)
    (old : rms (fun j ↦ y j ^ 2) ≤ Y) (change : rms (fun j ↦ h j ^ 2) ≤ η ^ 2 * J) :
    rms (fun j ↦ relu (y j + h j) ^ 2 - relu (y j) ^ 2) ≤ η * (Y + 2 * J) := by
  let z := fun j ↦ η * y j ^ 2 + (1 + 1 / η) * h j ^ 2
  have hp : 0 ≤ 1 + 1 / η := by positivity
  have dom (j) : |relu (y j + h j) ^ 2 - relu (y j) ^ 2| ≤ 1 * |z j| := by
    let c := relu (y j + h j) ^ 2 - relu (y j) ^ 2
    have tri := abs_add_le (c - 2 * relu (y j) * h j) (2 * relu (y j) * h j)
    rw [sub_add_cancel, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)] at tri
    have er : |c - 2 * relu (y j) * h j| ≤ h j ^ 2 := reluSq_error _ _
    have rel : |relu (y j)| ≤ |y j| :=
        by rw [relu, abs_of_nonneg (le_max_right _ _)]; exact max_le (le_abs_self _) (abs_nonneg _)
    have cross : 2 * (|y j| * |h j|) ≤ η * y j ^ 2 + (1 / η) * h j ^ 2 := by
      apply (le_of_mul_le_mul_left (a := η) _ hr)
      rw [mul_add, ← mul_assoc η (1 / η), mul_one_div_cancel hr.ne', one_mul]
      have square := sq_nonneg (η * |y j| - |h j|)
      rw [sub_sq, mul_pow, sq_abs, sq_abs] at square; linarith only [square]
    rw [one_mul, abs_of_nonneg (by dsimp [z]; positivity : 0 ≤ z j)]
    change |c| ≤ η * y j ^ 2 + (1 + 1 / η) * h j ^ 2
    linarith only [tri, er, mul_le_mul_of_nonneg_right rel (abs_nonneg (h j)), cross]
  have tri := rms_add (fun j ↦ η * y j ^ 2) (fun j ↦ (1 + 1 / η) * h j ^ 2)
  rw [rms_scale, rms_scale, abs_of_pos hr, abs_of_nonneg hp] at tri
  apply (rms_dominate _ z zero_le_one dom).trans
  rw [one_mul]
  apply tri.trans ((add_le_add (mul_le_mul_of_nonneg_left old hr.le)
    (mul_le_mul_of_nonneg_left change hp)).trans _)
  have eq : (1 + 1 / η) * (η ^ 2 * J) = η ^ 2 * J + η * J := by field_simp
  rw [eq]; nlinarith only [mul_le_mul_of_nonneg_right small (mul_nonneg hr.le jp)]

/-- The shape-independent coefficient for the raw whole-MLP movement.
Y bounds RMS of squared old preactivations. J bounds RMS of the squared
normalization image per unit squared learning rate. -/
def normMovementCap (B C Y J : ℝ) :=
  let E := 2 * J + 2 * (1 + 3 * B) ^ 2
  1 + 4 * B * Y + (4 * C + 4 * B) * (Y + 2 * E)

/-- Over one AdamW step from an initialized draw, the whole MLP output at layer `l` moves by at
most `η` times `normMovementCap` in RMS. The down blocks have operator norm at most `C`, the
squared old preactivations have RMS at most `Y`, and the squared normalization image has RMS at
most `η² J`. -/
theorem mlp_norm_movement_upper (r : Recipe) (θ next : Weights s) (l : Layer s) (x : Channel s → ℝ)
    {η C Y J : ℝ} (hr : 0 < η) (small : η ≤ 1) (cp : 0 ≤ C) (yp : 0 ≤ Y) (jp : 0 ≤ J)
    (fixed : initialized θ = θ) (move : ∀ p, |next p - θ p| ≤ (group r η 1 1 0 p).rate)
    (down : ∀ b, ‖matrixOperator (mlpMatrix θ l false b)‖ ≤ C)
    (old : rms (fun j ↦ mlpPreactivation r θ l x j ^ 2) ≤ Y)
    (image : rms (fun j ↦ normInputImage r θ next l x j ^ 2) ≤ η ^ 2 * J) :
    rms (mlp next l (normalize r next (.mlp l) x) - mlp θ l (normalize r θ (.mlp l) x))
      ≤ η * normMovementCap r.baseWidth C Y J := by
  let B := (r.baseWidth : ℝ)
  let y := mlpPreactivation r θ l x
  let y' := mlpPreactivation r next l x
  let h := y' - y
  let E := 2 * J + 2 * (1 + 3 * B) ^ 2
  let act := fun j ↦ relu (y j) ^ 2
  let act' := fun j ↦ relu (y' j) ^ 2
  let step := act' - act
  let db := fun i ↦ next (.downBias l i) - θ (.downBias l i)
  have bp : 0 ≤ B := Nat.cast_nonneg _
  have ep : 0 ≤ E := by dsimp [E]; positivity
  have hh : rms (fun j ↦ h j ^ 2) ≤ η ^ 2 * E :=
      preactivation_change_fourth r θ next l x hr.le small fixed move image
  have sc : rms step ≤ η * (Y + 2 * E) := by
    convert gate_change_bound y h hr small ep old hh using 2
    ext j; simp [step, act', act, h]
  have base : rms act ≤ Y := by
    refine (rms_dominate act (fun j ↦ y j ^ 2) zero_le_one ?_).trans
      (by simpa only [one_mul] using old)
    intro j
    have rr : |relu (y j)| ≤ |y j| :=
        by rw [relu, abs_of_nonneg (le_max_right _ _)]; exact max_le (le_abs_self _) (abs_nonneg _)
    simpa only [act, one_mul, abs_of_nonneg (sq_nonneg (relu (y j))),
        abs_of_nonneg (sq_nonneg (y j)), sq_abs] using pow_le_pow_left₀ (abs_nonneg _) rr 2
  have total : avgAbs act' ≤ Y + η * (Y + 2 * E) := by
    apply (avgAbs_le_rms _).trans
    have eq : act' = act + step := by dsimp only [step]; abel
    rw [eq]; exact (rms_add _ _).trans (add_le_add base sc)
  let dV := fun i j ↦ next (.down l i j) - θ (.down l i j)
  let update := fun i ↦ ∑ j, dV i j * act' j
  have npos : (0 : ℝ) < Fintype.card (Channel s) := Nat.cast_pos.mpr Fintype.card_pos
  have each (i) : |update i| ≤ η * (4 * B) * (Y + η * (Y + 2 * E)) := by
    have ent := (matrix_delta r θ next l move).2
    apply (Finset.abs_sum_le_sum_abs _ _).trans
    have terms := Finset.sum_le_sum (s := Finset.univ)
        (fun j _ ↦ mul_le_mul_of_nonneg_right (ent i j) (abs_nonneg (act' j)))
    simp only [abs_mul, ← Finset.mul_sum] at terms ⊢
    apply terms.trans
    have eq : (η * B / (Fintype.card (Channel s) : ℝ)) * (∑ j, |act' j|) = η * (4 * B) *
        avgAbs act' := by
      rw [avgAbs, average, hidden_card]; field_simp
    rw [eq]; exact mul_le_mul_of_nonneg_left total (by positivity)
  have mat := rms_sup update (by positivity) each
  have bias :=
      rms_sup db hr.le (fun i ↦
          by simpa only [db, group, CompleteP.multiplier, mul_one] using move (.downBias l i))
  have op := (rms_down θ l step cp down).trans (mul_le_mul_of_nonneg_left sc (by positivity))
  have eq : mlp next l (normalize r next (.mlp l) x) - mlp θ l (normalize r θ (.mlp l) x) =
      db + update + downImage θ l step := by
    ext i
    simp only [mlp, affine, db, update, dV, act', act, y, y', step, downImage, mlpPreactivation,
        Pi.add_apply, Pi.sub_apply,
      sub_mul, Finset.sum_sub_distrib]
    simp_rw [mul_comm (relu _ ^ 2)]; ring
  rw [eq]
  apply (rms_add _ _).trans ((add_le_add ((rms_add _ _).trans (add_le_add bias mat)) op).trans _)
  dsimp only [normMovementCap]; change _ ≤ η * (1 + 4 * B * Y + (4 * C + 4 * B) * (Y + 2 * E))
  nlinarith only [mul_le_mul_of_nonneg_right small (by positivity : 0 ≤ η * (4 * B) * (Y + 2 * E))]

theorem mlp_path_change (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ) (x : Stream s 1)
    (l : Layer s) :
    netChange (fun a ↦ rawBranch r (.mlp l) (groupPath (.mlp l) θ next a) sl x 0) =
      mlp next l (normalize r next (.mlp l) (x 0)) - mlp θ l (normalize r θ (.mlp l) (x 0)) := by
  let g := ResidualGroup.mlp l
  let path := groupPath g θ next
  have one := raw_congr r g (path 1) next (fun p hp ↦ by simp [path, groupPath, hp]) sl x
  have zero : path 0 = θ := by ext p; simp [path, groupPath]
  change rawBranch r g (path 1) sl x 0 - rawBranch r g (path 0) sl x 0 = _
  rw [one, zero]; rfl

/-- The same observed normalization moment controls both the raw finite
change (order η) and its nonlinear Taylor remainder (order η²). -/
theorem mlp_norm_rate_bounds (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ)
    (x : Stream s 1) (l : Layer s)
    {η C Y J : ℝ} (hr : 0 < η) (small : η ≤ 1) (cp : 0 ≤ C) (yp : 0 ≤ Y) (jp : 0 ≤ J)
    (fixed : initialized θ = θ) (move : ∀ p, |next p - θ p| ≤ (group r η 1 1 0 p).rate)
    (op : ∀ up b, ‖matrixOperator (mlpMatrix θ l up b)‖ ≤ C)
    (old : rms (fun j ↦ mlpPreactivation r θ l (x 0) j ^ 2) ≤ Y)
    (image : rms (fun j ↦ normInputImage r θ next l (x 0) j ^ 2) ≤ η ^ 2 * J) :
    let f := fun a ↦ rawBranch r (.mlp l) (groupPath (.mlp l) θ next a) sl x 0
    rms (netChange f) ≤ η * normMovementCap r.baseWidth C Y J ∧
      rms (remainder f) ≤
          η ^ 2 * mlpErrorCap r.baseWidth C (4 * J + 4 * (1 + 3 * r.baseWidth) ^ 2) := by
  intro f
  constructor
  · dsimp only [f]; rw [mlp_path_change]
    exact mlp_norm_movement_upper r θ next l (x 0) hr small cp yp jp fixed move (op false) old image
  · apply mlp_remainder_bound r θ next sl x l hr.le small cp fixed move op
    left; intro b
    let z := fun j ↦ (mlpPreactivation r next l (x 0) j - mlpPreactivation r θ l (x 0) j) ^ 2
    rw [mlpFourthMomentRoot_eq]
    apply (rms_hidden_slice z b).trans
    have full := preactivation_change_fourth r θ next l (x 0) hr.le small fixed move image
    exact (mul_le_mul_of_nonneg_left full (by norm_num : (0 : ℝ) ≤ 2)).trans_eq (by ring)

end JaxHPLean.Transformer.BranchSignal
