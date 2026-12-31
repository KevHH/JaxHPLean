/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Foundations.SampleMean
public import JaxHPLean.Foundations.GaussianLaws

/-! Uniform fourth-to-second moment control for the two-dimensional space
spanned by a cubed Gaussian ReLU gate and that gate times independent
Gaussian noise. Coefficients may be chosen after every sample is seen. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Set
open MuP (unitLaw)
open scoped NNReal
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- This form of a kurtosis bound also covers the zero vector. -/
def fourthControlled (K : ℝ) (x : ι → ℝ) := average (fun i ↦ x i ^ 4) ≤ K * (meanSquare x) ^ 2

/-- The deterministic core of `gaussian_gate_span`. If `A` and `B` each have mean square at least
`2t`, their mean product is at most `t` in absolute value, and their fourth moments are at most
`M`, then every combination `a A + b B` has fourth moment at most `8M / t²` times its squared
mean square. -/
private theorem span_control (A B : ι → ℝ) {t M : ℝ} (pos : 0 < t) (mp : 0 ≤ M)
    (aa : 2 * t ≤ meanSquare A) (bb : 2 * t ≤ meanSquare B)
    (ab : |average (fun i ↦ A i * B i)| ≤ t)
    (a4 : average (fun i ↦ A i ^ 4) ≤ M) (b4 : average (fun i ↦ B i ^ 4) ≤ M) (a b : ℝ) :
    fourthControlled (8 * M / t ^ 2) (fun i ↦ a * A i + b * B i) := by
  let H := (Fintype.card ι : ℝ)
  have hp : 0 < H := Nat.cast_pos.mpr Fintype.card_pos
  let C := average (fun i ↦ A i * B i)
  have gram : meanSquare (fun i ↦ a * A i + b * B i) = a ^ 2 * meanSquare A + (2 * a * b) * C +
      b ^ 2 * meanSquare B := by
    have sq (i) : (a * A i + b * B i) ^ 2 = a ^ 2 * A i ^ 2 + (2 * a * b) * (A i * B i) + b ^ 2 *
        B i ^ 2 := by ring
    simp only [meanSquare, average, C, sq, Finset.sum_add_distrib, ← Finset.mul_sum,
        add_div, mul_div_assoc]
  have pair : |2 * a * b| ≤ a ^ 2 + b ^ 2 := by
    rw [abs_mul, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
    nlinarith only [sq_nonneg (|a| - |b|), sq_abs a, sq_abs b]
  have cross : -((a ^ 2 + b ^ 2) * t) ≤ (2 * a * b) * C := by
    apply (neg_le_neg (mul_le_mul pair ab (abs_nonneg _) (by positivity))).trans
    rw [← abs_mul]; exact neg_abs_le _
  have low : t * (a ^ 2 + b ^ 2) ≤ meanSquare (fun i ↦ a * A i + b * B i) := by
    rw [gram]; linarith only [mul_le_mul_of_nonneg_left aa (sq_nonneg a),
        mul_le_mul_of_nonneg_left bb (sq_nonneg b), cross]
  have pt (i) : (a * A i + b * B i) ^ 4 ≤ 8 * (a ^ 4 * A i ^ 4 + b ^ 4 * B i ^ 4) := by
    simpa only [mul_pow, show (2 : ℝ) ^ (4 - 1 : ℕ) = 8 by norm_num] using
      (show Even 4 by decide).add_pow_le (a := a * A i) (b := b * B i)
  have sum := Finset.sum_le_sum (s := Finset.univ) (fun i _ ↦ pt i)
  simp only [← Finset.mul_sum, Finset.sum_add_distrib] at sum
  have hi : average (fun i ↦ (a * A i + b * B i) ^ 4) ≤ 8 * M * (a ^ 2 + b ^ 2) ^ 2 := by
    apply (div_le_iff₀ hp).mpr
    have ha := mul_le_mul_of_nonneg_left ((div_le_iff₀ hp).mp a4) (show 0 ≤ a ^ 4 by positivity)
    have hb := mul_le_mul_of_nonneg_left ((div_le_iff₀ hp).mp b4) (show 0 ≤ b ^ 4 by positivity)
    nlinarith only [sum, ha, hb,
        mul_nonneg (mul_nonneg (mul_nonneg mp hp.le) (sq_nonneg a)) (sq_nonneg b)]
  apply hi.trans
  have sq := pow_le_pow_left₀ (by positivity) low 2
  rw [div_mul_eq_mul_div, le_div_iff₀ (sq_pos_of_pos pos)]
  have regroup : 8 * M * (a ^ 2 + b ^ 2) ^ 2 * t ^ 2 = (8 * M) * (t * (a ^ 2 + b ^ 2)) ^ 2 := by
    ring
  apply regroup.le.trans
  exact mul_le_mul_of_nonneg_left sq (by positivity)

private def moment (n m : ℕ) (p : ℝ × ℝ) := relu p.1 ^ n * p.2 ^ m
private def mean (n m : ℕ) := ∫ p, moment n m p ∂unitLaw

private theorem moment_lp (n m : ℕ) : MemLp (moment n m) 2 unitLaw := by
  have normPower (k : ℕ) : Integrable (fun x : ℝ ↦ |x| ^ k) (gaussianReal 0 1) := by
    simpa only [Real.norm_eq_abs, id_eq] using
      (memLp_id_gaussianReal (μ := 0) (v := 1) k).integrable_norm_pow' (p := k)
  have gate (k : ℕ) : Integrable (fun x : ℝ ↦ relu x ^ k) (gaussianReal 0 1) := by
    apply (normPower k).mono' (by unfold relu; fun_prop)
    filter_upwards with x
    rw [Real.norm_eq_abs, abs_pow]
    have small : |relu x| ≤ |x| := by
      rw [relu, abs_of_nonneg (le_max_right _ _)]
      exact max_le (le_abs_self _) (abs_nonneg _)
    exact pow_le_pow_left₀ (abs_nonneg _) small k
  have power (k : ℕ) : Integrable (fun x : ℝ ↦ x ^ k) (gaussianReal 0 1) := by
    apply (normPower k).mono' (by fun_prop); filter_upwards with x; simp
  apply (memLp_two_iff_integrable_sq (by unfold moment relu; fun_prop)).mpr
  simpa only [moment, mul_pow, ← pow_mul] using! (gate (n * 2)).mul_prod (power (m * 2))

private theorem mean_gate_pos : 0 < mean 6 0 := by
  have pos := isOpen_Ioi.measure_pos (μ := volume) (nonempty_Ioi (a := (1 : ℝ)))
  have mass : 0 < gaussianReal 0 1 (Ioi (1 : ℝ)) := pos_iff_ne_zero.mpr fun h ↦
    pos.ne' (gaussianReal_absolutelyContinuous' 0 (by norm_num : (1 : ℝ≥0) ≠ 0) h)
  have lp := (moment_lp 6 0).integrable (by norm_num)
  apply (integral_pos_iff_support_of_nonneg (fun p ↦ by dsimp [moment, relu]; positivity) lp).mpr
  have m : 0 < unitLaw (Ioi (1 : ℝ) ×ˢ (univ : Set ℝ)) := by simpa [unitLaw] using mass
  apply m.trans_le (measure_mono _); intro p hp
  have one : 1 < p.1 := hp.1
  change moment 6 0 p ≠ 0
  simp [moment, relu, max_eq_left (zero_lt_one.trans one).le, (zero_lt_one.trans one).ne']

private theorem moments_known : mean 2 2 = 1 / 2 ∧ mean 4 1 = 0 := by
  constructor
  · have h := integral_prod_mul (μ := gaussianReal 0 1) (ν := gaussianReal 0 1)
      (fun z : ℝ ↦ relu z ^ 2)
      (fun z : ℝ ↦ z ^ 2)
    rw [gaussian_relu_second_moment, gaussian_second_moment] at h
    simpa [mean, moment, unitLaw] using h
  · have h := integral_prod_mul (μ := gaussianReal 0 1) (ν := gaussianReal 0 1)
      (fun z : ℝ ↦ relu z ^ 4)
      (fun z : ℝ ↦ z)
    rw [integral_id_gaussianReal, mul_zero] at h
    simpa [mean, moment, unitLaw] using h

private theorem sample_tail (n m : ℕ) {t : ℝ} (tp : 0 < t) :
    let μ := Measure.pi fun _ : ι ↦ unitLaw
    μ.real {p | t < |average (fun i ↦ moment n m (p i)) - mean n m|} ≤
      variance (moment n m) unitLaw / (t ^ 2 * (Fintype.card ι : ℝ)) := by
  intro μ
  let f := moment n m
  let Y := fun i (p : ι → ℝ × ℝ) ↦ f (p i)
  have lp := moment_lp n m
  have each (i) : MemLp (Y i) 2 μ := lp.comp_measurePreserving (measurePreserving_eval _ i)
  have means (i) : (∫ p, Y i p ∂μ) = mean n m :=
    (measurePreserving_eval (fun _ : ι ↦ unitLaw) i).hasLaw.integral_comp lp.aestronglyMeasurable
  have var : variance (∑ i, Y i) μ = (Fintype.card ι : ℝ) * variance f unitLaw := by
    simpa only [Y, μ, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] using
      variance_sum_pi (ι := ι) (fun _ ↦ lp)
  have ms := empirical_mse (μ := μ) Y each means var
  let F := fun p ↦ (average (fun i ↦ Y i p) - mean n m) ^ 2
  have mark := mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := F)
      (.of_forall fun _ ↦ sq_nonneg _) ms.1 (t ^ 2)
  change _ ≤ ∫ p, (fun p ↦ (average (fun i ↦ Y i p) - mean n m) ^ 2) p ∂μ at mark
  rw [ms.2] at mark
  apply (measureReal_mono (s₂ := {p | t ^ 2 ≤ F p}) _ (measure_ne_top _ _)).trans
  · exact ((le_div_iff₀' (sq_pos_of_pos tp)).mpr mark).trans_eq (by ring)
  intro p hit
  have h := pow_le_pow_left₀ tp.le (le_of_lt hit) 2
  simpa only [sq_abs] using! h

/-- For independent standard Gaussian pairs, one event controls the entire
two-dimensional hidden-adjoint span. The exception is bounded by C/H at
any positive hidden width H. -/
theorem gaussian_gate_span :
    ∃ K > (0 : ℝ), ∃ C : ℝ, ∀ (ι : Type) [Fintype ι] [Nonempty ι],
      (Measure.pi fun _ : ι ↦ unitLaw).real {p | ∃ a b : ℝ, ¬ fourthControlled K
        (fun i ↦ a * relu ((p i).1) ^ 3 + b * (relu ((p i).1) * (p i).2))} ≤
          C / Fintype.card ι := by
  let t := min (mean 6 0) (1 / 2) / 4
  let M := 1 + |mean 12 0| + |mean 4 4| + t
  let key : Fin 5 → ℕ × ℕ := ![(6, 0), (2, 2), (4, 1), (12, 0), (4, 4)]
  have tp : 0 < t := div_pos (lt_min mean_gate_pos (by norm_num)) (by norm_num)
  have mp : 0 < M := by dsimp only [M]; positivity
  let C := ∑ k, variance (moment (key k).1 (key k).2) unitLaw / t ^ 2
  refine ⟨8 * M / t ^ 2, by positivity, C, ?_⟩
  intro ι _ _
  let μ := Measure.pi fun _ : ι ↦ unitLaw
  let avg := fun (p : ι → ℝ × ℝ) n m ↦ average (fun i ↦ moment n m (p i))
  let bad := fun k ↦ {p | t < |avg p (key k).1 (key k).2 - mean (key k).1 (key k).2|}
  have bound : μ.real (⋃ k, bad k) ≤ C / (Fintype.card ι) := by
    apply (measureReal_iUnion_fintype_le _).trans
      ((Finset.sum_le_sum (fun k _ ↦ sample_tail (ι := ι) (key k).1 (key k).2 tp)).trans_eq _)
    simp only [C, Finset.sum_div, div_mul_eq_div_div]
  apply (measureReal_mono (s₂ := ⋃ k, bad k) _ (measure_ne_top _ _)).trans bound
  rintro p ⟨a, b, fail⟩
  by_contra out
  have close (k : Fin 5) : |avg p (key k).1 (key k).2 - mean (key k).1 (key k).2| ≤ t :=
    le_of_not_gt fun hit ↦ out (mem_iUnion.mpr ⟨k, hit⟩)
  have one : |avg p 6 0 - mean 6 0| ≤ t := close 0
  have two : |avg p 2 2 - mean 2 2| ≤ t := close 1
  have cross : |avg p 4 1 - mean 4 1| ≤ t := close 2
  have fourthA : |avg p 12 0 - mean 12 0| ≤ t := close 3
  have fourthB : |avg p 4 4 - mean 4 4| ≤ t := close 4
  have aa : 2 * t ≤ avg p 6 0 := by
    have low := (abs_le.mp one).1; have base := min_le_left (mean 6 0) (1 / 2 : ℝ)
    dsimp only [t] at * ; linarith only [low, base, mean_gate_pos]
  have bb : 2 * t ≤ avg p 2 2 := by
    rw [moments_known.1] at two
    have base := min_le_right (mean 6 0) (1 / 2 : ℝ)
    dsimp only [t] at * ; linarith only [(abs_le.mp two).1, base]
  have fa : avg p 12 0 ≤ M := by
    dsimp only [M]
    linarith only [(abs_le.mp fourthA).2, le_abs_self (mean 12 0), abs_nonneg (mean 4 4)]
  have fb : avg p 4 4 ≤ M := by
    dsimp only [M]
    linarith only [(abs_le.mp fourthB).2, le_abs_self (mean 4 4), abs_nonneg (mean 12 0)]
  rw [moments_known.2, sub_zero] at cross
  apply fail
  apply span_control _ _ tp mp.le _ _ _ _ _ a b
  · simpa only [avg, moment, meanSquare, pow_zero, mul_one, ← pow_mul] using aa
  · simpa only [avg, moment, meanSquare, mul_pow] using bb
  · have eq (i) : relu (p i).1 ^ 3 * (relu (p i).1 * (p i).2) = moment 4 1 (p i) := by
      unfold moment; ring
    simpa only [eq] using cross
  · simpa only [avg, moment, pow_zero, mul_one, ← pow_mul] using fa
  · simpa only [avg, moment, mul_pow] using fb

end JaxHPLean.Transformer.BranchSignal