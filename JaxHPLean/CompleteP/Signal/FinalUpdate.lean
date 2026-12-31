/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.BinaryHead

/-! Convert the mass of large output-bias gradients in a branch into lower bounds
on the first-step loss and logit-margin tangents of the whole branch. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.FinalSignal
open Set
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- Count the scaled absolute bias gradients above a threshold to bound
the total output-bias gradient mass of the selected branch. -/
theorem mass_ge_frequency (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S) (a : ℝ) :
    let G := fun i ↦ depthRatio r S * Fintype.card (Channel S) *
      |gradient (fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ 0)) θ
        (outputBias g i)|
    a * frequency G (Ici a) ≤
        biasMass (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) g := by
  classical
  intro G
  let t := Finset.univ.filter (fun i ↦ a ≤ G i)
  let N := (Fintype.card (Channel S) : ℝ)
  have hn : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have nonneg (i) : 0 ≤ G i := by dsimp [G, depthRatio]; positivity
  have lo := (Finset.sum_le_sum (s := t) (fun i hi ↦ (Finset.mem_filter.mp hi).2)).trans
    (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ t) (fun i _ _ ↦ nonneg i))
  simp only [Finset.sum_const, nsmul_eq_mul] at lo
  have eq : (∑ i, G i) / N = biasMass (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) g := by
    simp only [G, ← Finset.mul_sum, biasMass]
    change depthRatio r S * N * _ / N = _
    field_simp
  rw [← eq]
  change a * ((t.card : ℝ) / N) ≤ _
  rw [← mul_div_assoc, mul_comm a]
  exact div_le_div_of_nonneg_right lo hn.le

theorem ratio_mono {x y b : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) (hb : 0 < b) :
    x / (x + b) ≤ y / (y + b) := by
  rw [div_le_div_iff₀ (by linarith) (by linarith)]
  nlinarith [mul_nonneg (sub_nonneg.mpr hxy) hb.le]

theorem batch_loss_of_mass {B T : ℕ+} (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ)
    (inputs targets : Batch S B T) (g : ResidualGroup S)
    {η ε finalε β₁ β₂ m : ℝ} (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) (hm : 0 ≤ m)
    (leM : m ≤ biasMass (B := B) (T := T) r θ sl inputs targets g) :
    η * m ^ 2 / (m + ε * r.baseWidth) ≤ depthRatio r S *
        (-groupLossSlope (B := B) (T := T) r θ sl inputs targets g η ε finalε β₁ β₂) := by
  let b := ε * (r.baseWidth : ℝ)
  let M := biasMass (B := B) (T := T) r θ sl inputs targets g
  have hb : 0 < b := by dsimp [b]; positivity
  have mono : η * m ^ 2 / (m + b) ≤ η * M ^ 2 / (M + b) := by
    have h := mul_le_mul leM (ratio_mono hm leM hb) (div_nonneg hm (by linarith)) (hm.trans leM)
    simpa only [sq, mul_div_assoc, mul_assoc] using mul_le_mul_of_nonneg_left h hr.le
  have raw := bias_mass_descent (B := B) (T := T) r θ sl inputs targets g hr he hf h₁ h₂
  exact mono.trans raw

theorem loss_of_mass (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S)
    {η ε finalε β₁ β₂ m : ℝ} (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) (hm : 0 ≤ m)
    (leM : m ≤ biasMass (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) g) :
    η * m ^ 2 / (m + ε * r.baseWidth) ≤ depthRatio r S *
        (-groupLossSlope (B := 1) (T := 1) r θ sl (fun _ _ ↦ u)
            (fun _ _ ↦ 0) g η ε finalε β₁ β₂) :=
  batch_loss_of_mass (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) g hr he hf h₁ h₂ hm leM

/-- Any positive mass among a branch's output-bias gradients gives a lower
bound on the target-margin tangent of its whole AdamW update. -/
theorem margin_of_mass (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S)
    {η ε finalε β₁ β₂ m : ℝ} (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) (hm : 0 ≤ m)
    (leM : m ≤ biasMass (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) g) :
    η * m ^ 2 / (m + ε * r.baseWidth) ≤
        depthRatio r S * marginSlope r θ sl u g η ε finalε β₁ β₂ := by
  let D := depthRatio r S
  let b := ε * (r.baseWidth : ℝ)
  have hb : 0 < b := by dsimp [b]; positivity
  have descend := loss_of_mass r θ sl u g hr he hf h₁ h₂ hm leM
  rw [group_loss_margin_slope, neg_mul, neg_neg] at descend
  let m₀ := binaryMargin r θ sl u
  let q := Real.exp (-m₀) / (1 + Real.exp (-m₀))
  let tangent := marginSlope r θ sl u g η ε finalε β₁ β₂
  change η * m ^ 2 / (m + b) ≤ D * (q * tangent) at descend
  have dp : 0 < D := depthRatio_pos r S
  have qp : 0 < q := by dsimp [q]; positivity
  have qu : q ≤ 1 := (div_le_one (by positivity)).mpr (by linarith)
  have nonneg : 0 ≤ tangent := by
    have pos : 0 ≤ η * m ^ 2 / (m + b) := by positivity
    exact nonneg_of_mul_nonneg_right (nonneg_of_mul_nonneg_right (pos.trans descend) dp) qp
  exact descend.trans (mul_le_mul_of_nonneg_left
    ((mul_le_mul_of_nonneg_right qu nonneg).trans_eq (one_mul _)) dp.le)

end JaxHPLean.Transformer.FinalSignal
