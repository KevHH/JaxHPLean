/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Attention.AttentionBound

/-! Finite perturbation estimates for causal multi-head attention. The
score bounds include changing queries and keys and allow arbitrary ALiBi
slopes. RMS is over all residual channels at a fixed sequence position. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open GaussianMatrix Finset Set
variable {s : Shape} {T : ℕ}

/-- The causal softmax weight that query position `t` puts on key position `k`: `exp (score k)`
divided by the sum over the visible keys `j ≤ t`, and zero for a future key. `headValue` is the
mixture of values with these weights (`head_mix`). -/
def causalWeight (t : Fin T) (score : Fin T → ℝ) (k : Fin T) : ℝ :=
  if k ≤ t then Real.exp (score k) / ∑ j ∈ univ.filter (· ≤ t), Real.exp (score j) else 0

private theorem weight_unit (t k : Fin T) (score : Fin T → ℝ) : |causalWeight t score k| ≤ 1 := by
  unfold causalWeight; split_ifs with hk
  · rw [abs_of_nonneg (div_nonneg (Real.exp_pos _).le (partition_pos t score).le),
      div_le_one (partition_pos t score)]
    exact single_le_sum (fun j _ ↦ (Real.exp_pos _).le) (by simp [hk] : k ∈ univ.filter (· ≤ t))
  · norm_num

/-- Each causal softmax weight is globally 2-Lipschitz in the maximum
visible score change. The bound is independent of scores and context length. -/
theorem causal_weight_change (t k : Fin T) (x y : Fin T → ℝ) {D : ℝ} (hd : 0 ≤ D)
    (bound : ∀ j ≤ t, |y j - x j| ≤ D) : |causalWeight t y k - causalWeight t x k| ≤ 2 * D := by
  by_cases hk : k ≤ t
  swap
  · simpa [causalWeight, hk] using (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) hd)
  let P := univ.filter (· ≤ t)
  let d := fun j ↦ y j - x j
  let e := fun (a : ℝ) j ↦ Real.exp (x j + a * d j)
  let Z := fun a ↦ ∑ j ∈ P, e a j
  let dZ := fun a ↦ ∑ j ∈ P, e a j * d j
  let f := fun a ↦ e a k / Z a
  let df := fun a ↦ (e a k * d k * Z a - e a k * dZ a) / (Z a) ^ 2
  have pos (a) : 0 < Z a := partition_pos t _
  have de (a j) : HasDerivAt (fun b ↦ e b j) (e a j * d j) a := by
    simpa [e] using (((hasDerivAt_id a).mul_const (d j)).const_add (x j)).exp
  have der (a) : HasDerivAt f (df a) a :=
    (de a k).div (HasDerivAt.fun_sum (u := P) fun j _ ↦ de a j) (pos a).ne'
  have control (a) : |dZ a| ≤ Z a * D := by
    apply (abs_sum_le_sum_abs _ _).trans
    rw [show Z a * D = ∑ j ∈ P, e a j * D from sum_mul ..]
    apply sum_le_sum; intro j hj
    rw [abs_mul, abs_of_pos (Real.exp_pos _)]
    exact mul_le_mul_of_nonneg_left (bound j (mem_filter.mp hj).2) (Real.exp_pos _).le
  have small (a) : |df a| ≤ 2 * D := by
    have z := pos a
    have ek : e a k ≤ Z a := single_le_sum (f := e a) (fun j _ ↦ (Real.exp_pos _).le)
        (by simp [P, hk] : k ∈ P)
    rw [show |df a| = |e a k * d k * Z a - e a k * dZ a| / (Z a) ^ 2 by simp [df, abs_div, sq_abs]]
    apply (div_le_iff₀ (sq_pos_of_pos z)).mpr
    apply (abs_sub _ _).trans
    simp only [abs_mul, abs_of_pos (show 0 < e a k from Real.exp_pos _), abs_of_pos z, d]
    have b₁ := mul_le_mul_of_nonneg_right (mul_le_mul ek (bound k hk) (abs_nonneg _) z.le) z.le
    have b₂ := mul_le_mul ek (control a) (abs_nonneg _) z.le
    linarith only [b₁, b₂]
  have mv := norm_image_sub_le_of_norm_deriv_le_segment_01' (fun a _ ↦ (der a).hasDerivWithinAt)
    (fun a _ ↦ (small a : ‖df a‖ ≤ 2 * D))
  simpa [f, e, Z, d, P, causalWeight, hk, Real.norm_eq_abs] using mv

private def headDot (h : Fin s.heads) (x y : Channel s → ℝ) :=
  (∑ j : Fin s.headDim, x (h, j) * y (h, j)) / (s.headDim : ℝ)

private theorem headDot_bound (h : Fin s.heads) (x y : Channel s → ℝ) :
    |headDot h x y| ≤ s.heads * rms x * rms y := by
  have dp : (0 : ℝ) < s.headDim := by positivity
  have hp : (0 : ℝ) < s.heads := by positivity
  have subset : ∑ j, |x (h, j) * y (h, j)| ≤ ∑ i : Channel s, |x i * y i| := by
    rw [Fintype.sum_prod_type]
    exact single_le_sum (f := fun g : Fin s.heads ↦ ∑ j : Fin s.headDim, |x (g, j) * y (g, j)|)
        (fun _ _ ↦ sum_nonneg fun _ _ ↦ abs_nonneg _) (mem_univ h)
  have cs := average_mul_le_rms_mul_rms (fun i ↦ |x i|) (fun i ↦ |y i|)
  have ab (z : Channel s → ℝ) : rms (fun i ↦ |z i|) = rms z := by simp [rms, meanSquare]
  simp only [ab, ← abs_mul, average, Channel, Fintype.card_prod, Fintype.card_fin,
      Nat.cast_mul] at cs
  rw [headDot, abs_div, abs_of_pos dp, div_le_iff₀ dp]
  apply (abs_sum_le_sum_abs _ _).trans (subset.trans ?_)
  linarith only [(div_le_iff₀ (mul_pos hp dp)).mp cs]

private def scores (sl : Fin s.heads → ℝ) (t : Fin T) (q : Channel s → ℝ) (key : Stream s T)
    (h : Fin s.heads) (k : Fin T) :=
  headDot h q (key k) + sl h * ((k.val : ℝ) - t.val)

private theorem score_change (sl : Fin s.heads → ℝ) (t k : Fin T) (h : Fin s.heads)
    (q Q : Channel s → ℝ) (key K : Stream s T) :
    |scores sl t Q K h k - scores sl t q key h k| ≤
      s.heads * rms (Q - q) * rms (K k) + s.heads * rms q * rms (K k - key k) := by
  have eq : scores sl t Q K h k - scores sl t q key h k =
      headDot h (Q - q) (K k) + headDot h q (K k - key k) := by
    simp only [scores, headDot, Pi.sub_apply, sub_mul, mul_sub, sum_sub_distrib]; ring
  rw [eq]; exact (abs_add_le _ _).trans (add_le_add (headDot_bound ..) (headDot_bound ..))

private theorem head_mix (sl : Fin s.heads → ℝ) (t : Fin T) (q : Channel s → ℝ)
    (key value : Stream s T) :
    headValue sl t q key value = ∑ k, fun i ↦ causalWeight t (scores sl t q key i.1) k *
        value k i := by
  funext i
  simp only [Finset.sum_apply, headValue, attend, causalWeight, scores, headDot, ite_mul, zero_mul,
      ← Finset.sum_filter,
    div_mul_eq_mul_div, Finset.sum_div]

private theorem rms_mix {ι κ : Type*} [Fintype ι] [Fintype κ] (v : κ → ι → ℝ) (w : κ → ι → ℝ)
    {A B : ℝ} (ha : 0 ≤ A) (hw : ∀ k i, |w k i| ≤ A) (hv : ∀ k, rms (v k) ≤ B) :
    rms (∑ k, fun i ↦ w k i * v k i) ≤ (Fintype.card κ : ℝ) * A * B := by
  classical
  have each (k) : rms (fun i ↦ w k i * v k i) ≤ A * B :=
    (rms_dominate _ (v k) ha (fun i ↦
        by rw [abs_mul]; exact mul_le_mul_of_nonneg_right (hw k i) (abs_nonneg _))).trans
      (mul_le_mul_of_nonneg_left (hv k) ha)
  have tri (P : Finset κ) : rms (∑ k ∈ P, fun i ↦ w k i * v k i) ≤ ∑ _k ∈ P, A * B := by
    induction P using Finset.induction_on with
    | empty => simp [rms, meanSquare, average]
    | @insert k P hk ih =>
      simp only [sum_insert hk]; exact (rms_add _ _).trans (add_le_add (each k) ih)
  simpa [mul_assoc] using tri univ


/-- Bounds the change in the mixture of values, accounting separately for
the movement of the values and for redistribution between visible keys. -/
private theorem mix_change (sl : Fin s.heads → ℝ) (t : Fin T) (q Q : Channel s → ℝ)
    (key K value V : Stream s T)
    {η C D Kmax : ℝ} (hr : 0 ≤ η) (hc : 0 ≤ C) (hd : 0 ≤ D)
    (qo : rms q ≤ C) (qd : rms (Q - q) ≤ η * D)
    (kn : ∀ j, rms (K j) ≤ Kmax) (kd : ∀ j, rms (K j - key j) ≤ η * D)
    (vo : ∀ j, rms (value j) ≤ C) (vd : ∀ j, rms (V j - value j) ≤ η * D) :
    let E := (s.heads : ℝ) * D * (Kmax + C)
    rms (headValue sl t Q K V - headValue sl t q key value) ≤ T *
        (η * D + 2 * min (η * E) 1 * C) := by
  let E := (s.heads : ℝ) * D * (Kmax + C)
  let w := fun k (i : Channel s) ↦ causalWeight t (scores sl t q key i.1) k
  let W := fun k (i : Channel s) ↦ causalWeight t (scores sl t Q K i.1) k
  have score (i : Channel s) (j) : |scores sl t Q K i.1 j - scores sl t q key i.1 j| ≤ η * E := by
    apply (score_change ..).trans
    have hp : 0 ≤ (s.heads : ℝ) := by positivity
    have b₁ := mul_le_mul (mul_le_mul_of_nonneg_left qd hp) (kn j) (Real.sqrt_nonneg _)
        (by positivity : 0 ≤ (s.heads : ℝ) * (η * D))
    have b₂ := mul_le_mul (mul_le_mul_of_nonneg_left qo hp) (kd j) (Real.sqrt_nonneg _)
        (by positivity : 0 ≤ (s.heads : ℝ) * C)
    dsimp only [E]; linarith only [b₁, b₂]
  have knn : 0 ≤ Kmax := (Real.sqrt_nonneg _).trans (kn t)
  have ep : 0 ≤ E := by dsimp [E]; positivity
  have dw (j : Fin T) (i : Channel s) : |W j i - w j i| ≤ 2 * min (η * E) 1 := by
    rw [mul_min_of_nonneg _ _ (by norm_num : (0 : ℝ) ≤ 2)]
    exact le_min (causal_weight_change t j _ _ (mul_nonneg hr ep) (fun k _ ↦ score i k))
      ((abs_sub _ _).trans (by
        dsimp only [W, w]
        linarith only [weight_unit t j (scores sl t Q K i.1),
          weight_unit t j (scores sl t q key i.1)]))
  have eq : headValue sl t Q K V - headValue sl t q key value =
      (∑ j, fun i ↦ W j i * (V j - value j) i) + ∑ j, fun i ↦ (W j i - w j i) * value j i := by
    rw [head_mix, head_mix]
    funext i; simp only [Finset.sum_apply, Pi.sub_apply, Pi.add_apply, ← Finset.sum_sub_distrib,
        ← Finset.sum_add_distrib]
    apply sum_congr rfl; intro j _
    change W j i * V j i - w j i * value j i = _
    ring
  rw [eq]; apply (rms_add _ _).trans
  have a := rms_mix _ W zero_le_one (fun j i ↦ weight_unit t j _) vd
  have b := rms_mix value _ (by positivity : 0 ≤ 2 * min (η * E) 1) dw vo
  simp only [Fintype.card_fin] at a b
  change _ ≤ T * (η * D + 2 * min (η * E) 1 * C)
  linarith only [a, b]

/-- Upper bound before division by the depth ratio. At fixed head count it is
O(η). The minimum also bounds it uniformly over all head counts for η ≤ 1. -/
def causalMovementCap (r : Recipe) (s : Shape) (T : ℕ) (η C : ℝ) :=
  let D := 1 + r.baseWidth * (1 + 2 * η) + 2 * C
  let K := C + η * D
  let E := (s.heads : ℝ) * D * (K + C)
  η * (1 + r.baseWidth * T * K) + C * T * (η * D + 2 * min (η * E) 1 * C)

/-- How far one bounded update moves a causal multi-head attention branch at position `t`. If
every weight moves by at most its learning rate in `group`, and the four projection matrices at
initialization have operator norm at most `C`, the RMS change of the raw branch is at most
`causalMovementCap r s T η C`. Queries and keys both move; the softmax part uses
`mix_change`. -/
theorem causal_perturbation_upper (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ)
    (l : Layer s) (x : Stream s T) (t : Fin T) {η C : ℝ} (hr : 0 ≤ η)
    (fixed : initialized θ = θ) (hc : 0 ≤ C) (op : ∀ p, ‖matrixOperator (attnMatrix θ l p)‖ ≤ C)
    (move : ∀ p, |next p - θ p| ≤ (group r η 1 1 0 p).rate) :
    rms (rawBranch r (.attention l) next sl x t - rawBranch r (.attention l) θ sl x t) ≤
      causalMovementCap r s T η C := by
  let D := 1 + r.baseWidth * (1 + 2 * η) + 2 * C
  let Kmax := C + η * D
  let E := (s.heads : ℝ) * D * (Kmax + C)
  have dp : 0 ≤ D := by dsimp [D]; positivity
  let z := fun (w : Weights s) j ↦ normalize r w (.attention l) (x j)
  let v := fun (w : Weights s) p j ↦ project w l p (z w j)
  have caps (j) := attention_update_bounds r θ next l (x j) hr fixed move
  obtain ⟨weights, bias, _, _⟩ := caps t
  have old (p j) : rms (v θ p j) ≤ C := by
    have vb (i) : θ (.attnBias l p i) = 0 := (congrFun fixed (.attnBias l p i)).symm
    have eq : v θ p j = applyMatrix (attnMatrix θ l p) (z θ j) :=
        by ext i; simp [v, project, affine, vb, applyMatrix, attnMatrix]
    rw [eq]; apply (rms_operator _ _).trans
    simpa only [mul_one] using mul_le_mul (op p) (caps j).2.2.1 (Real.sqrt_nonneg _) hc
  have delta (p j) : rms (v next p j - v θ p j) ≤ η * D := by
    obtain ⟨_, _, zc, dz⟩ := caps j
    change rms (z next j - z θ j) ≤ 2 * η at dz
    have zn : rms (z next j) ≤ 1 + 2 * η := (size_after _ _).trans (add_le_add zc dz)
    apply (project_change θ next l p hr (by positivity) (op p) (bias p) (weights p) (z θ j)
      (z next j)).trans
    dsimp only [D]
    linarith only [mul_le_mul_of_nonneg_left zn (by positivity : 0 ≤ η * r.baseWidth),
      mul_le_mul_of_nonneg_left dz hc]
  have new (p j) : rms (v next p j) ≤ Kmax :=
      (size_after _ _).trans (add_le_add (old p j) (delta p j))
  let m := fun w ↦ headValue sl t (v w .query t) (v w .key) (v w .value)
  have mn : rms (m next) ≤ T * Kmax := by
    dsimp only [m]; rw [head_mix]
    simpa only [Fintype.card_fin, mul_one] using rms_mix (v next .value) _ zero_le_one (fun k i ↦
        weight_unit t k _) (new .value)
  have diff := mix_change sl t (v θ .query t) (v next .query t) (v θ .key) (v next .key)
      (v θ .value) (v next .value) hr hc dp
    (old .query t) (delta .query t) (new .key) (delta .key) (old .value) (delta .value)
  change rms (m next - m θ) ≤ T * (η * D + 2 * min (η * E) 1 * C) at diff
  apply (project_change θ next l .out hr (by positivity) (op .out) (bias _) (weights _) (m θ)
    (m next)).trans
  change _ ≤ η * (1 + r.baseWidth * T * Kmax) + C * T * (η * D + 2 * min (η * E) 1 * C)
  linarith only [mul_le_mul_of_nonneg_left mn (by positivity : 0 ≤ η * r.baseWidth),
    mul_le_mul_of_nonneg_left diff hc]


open MeasureTheory ProbabilityTheory
open scoped NNReal

theorem residual_movement_eq (r : Recipe) (g : ResidualGroup s) (θ next : Weights s)
    (sl : Fin s.heads → ℝ)
    (x : Stream s T) (t : Fin T) :
    rms (residualBranch r g next sl x t - residualBranch r g θ sl x t) =
      rms (rawBranch r g next sl x t - rawBranch r g θ sl x t) / depthRatio r s := by
  have dp : 0 < depthRatio r s := depthRatio_pos r s
  let z := rawBranch r g next sl x t - rawBranch r g θ sl x t
  have eq : residualBranch r g next sl x t - residualBranch r g θ sl x t = fun i ↦
      (1 / depthRatio r s) * z i := by
    funext i; simp only [residualBranch, Pi.sub_apply, z]; ring
  rw [eq, rms_scale, abs_of_pos (one_div_pos.mpr dp), one_div_mul_eq_div]

/-- Probability of an initialization violating any of the four spectral
bounds, or the prescribed unit gains and zero biases. -/
theorem attention_exception (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (l : Layer s) :
    let C := 8 * Real.sqrt ((v : ℝ) * r.baseWidth)
    (standardLaw s r v).real {θ | initialized θ ≠ θ ∨ ∃ p, C <
        ‖matrixOperator (attnMatrix θ l p)‖} ≤
      4 * (5 / 8 : ℝ) ^ Fintype.card (Channel s) := by
  let μ := standardLaw s r v
  let bad := fun p ↦ {θ : Weights s | 8 * Real.sqrt ((v : ℝ) * r.baseWidth) <
      ‖matrixOperator (attnMatrix θ l p)‖}
  have tail := (measureReal_iUnion_fintype_le (μ := μ) bad).trans
    (sum_le_sum (s := univ) fun p _ ↦ attn_operator_tail (s := s) r v hv l p)
  have four : Fintype.card Projection = 4 := by decide
  apply (ENNReal.toReal_mono (measure_ne_top μ _) (measure_mono_ae (t := ⋃ p, bad p) ?_)).trans
  · simpa only [sum_const, Finset.card_univ, nsmul_eq_mul, four, Nat.cast_ofNat] using! tail
  filter_upwards [initialized_ae s r v] with θ fixed
  exact fun h ↦ mem_iUnion.mpr (h.resolve_left (not_not.mpr fixed))

end JaxHPLean.Transformer.BranchSignal
