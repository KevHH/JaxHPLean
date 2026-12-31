/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.InitializationLaw

/-! First-step coordinate caps valid for every parameter group: one zero-decay AdamW step moves
each coordinate by at most its group rate, and learned LayerNorm gains and shifts then move a
normalized input by at most twice that cap in RMS. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal

theorem group_rate_factor {s : Shape} (r : Recipe) (η ε finalε decay : ℝ) (p : Parameter s) :
    (group r η ε finalε decay p).rate = η * (group r 1 1 1 0 p).rate := by
  cases p <;> (try cases ‹NormSite s›) <;> simp [group]

theorem first_move {s : Shape} {B T : ℕ+} (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (inputs targets : Batch s B T) {η ε finalε β₁ β₂ : ℝ}
    (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) (p : Parameter s) :
    |(train r θ sl (fun _ ↦ inputs) (fun _ ↦ targets) (fun _ ↦ η) ε finalε 0 β₁ β₂ 1 p).weight -
      θ p| ≤ (group r η 1 1 0 p).rate := by
  rw [group_rate_factor, ← group_rate_factor r η ε finalε 0]
  let gp := group r η ε finalε 0 p
  let g := gradient (fun w ↦ loss r w sl inputs targets) θ p
  have dec : gp.decay = 0 := by cases p <;> (try cases ‹NormSite s›) <;> simp [gp, group]
  have rate : 0 < gp.rate := by
    cases p <;> (try cases ‹NormSite s›) <;> simp [gp, group, CompleteP.multiplier, widthRatio] <;>
      positivity
  have eps : 0 < gp.epsilon := group_epsilon_pos r η 0 he hf p
  simp only [train, AdamW.train, one_mul, AdamW.first_step h₁ h₂]
  change |(1 - gp.rate * gp.decay) * θ p - gp.rate * (g / (|g| + gp.epsilon)) - θ p| ≤ gp.rate
  rw [dec]; simp only [mul_zero, sub_zero, one_mul, sub_sub_cancel_left, abs_neg, abs_mul, abs_div,
      abs_of_pos rate,
    abs_of_pos (add_pos_of_nonneg_of_pos (abs_nonneg _) eps)]
  exact (mul_le_mul_of_nonneg_left ((div_le_one (by positivity)).mpr
    (le_add_of_nonneg_right eps.le)) rate.le).trans_eq (mul_one _)

/-- At a fixed incoming stream, learned gains and shifts move a normalized
input by at most twice their coordinate displacement cap in RMS. -/
theorem normalization_update_bounds {s : Shape} (r : Recipe) (θ next : Weights s)
    (site : NormSite s)
    (x : Channel s → ℝ) {η : ℝ} (hr : 0 ≤ η) (fixed : initialized θ = θ)
    (moveGain : ∀ i, |next (.gain site i) - θ (.gain site i)| ≤ η)
    (moveShift : ∀ i, |next (.shift site i) - θ (.shift site i)| ≤ η) :
    let z := normalize r θ site x
    rms z ≤ 1 ∧ rms (normalize r next site x - z) ≤ 2 * η := by
  let n := (Fintype.card (Channel s) : ℝ)
  let z := normalize r θ site x
  let dz := normalize r next site x - z
  have gain (i) : θ (.gain site i) = 1 := (congrFun fixed (.gain site i)).symm
  have shift (i) : θ (.shift site i) = 0 := (congrFun fixed (.shift site i)).symm
  have zcap : rms z ≤ 1 := by
    apply (Real.sqrt_le_iff).mpr ⟨by norm_num, ?_⟩
    change (∑ i, z i ^ 2) / n ≤ 1 ^ 2
    rw [one_pow, div_le_one (Nat.cast_pos.mpr Fintype.card_pos)]
    exact normalize_sum_sq_le r θ site gain shift x
  have dzcap : rms dz ≤ 2 * η := by
    let g := fun i ↦ next (.gain site i) - θ (.gain site i)
    let s := fun i ↦ next (.shift site i) - θ (.shift site i)
    have eq : dz = (fun i ↦ g i * z i) + s := by
      funext i; simp only [dz, Pi.sub_apply, Pi.add_apply, g, s, z, normalize, gain, shift,
          one_mul, add_zero]; ring
    have bg (i) : |g i| ≤ η := by
      simpa only [g] using moveGain i
    have bs (i) : |s i| ≤ η := by
      simpa only [s] using moveShift i
    have prod := rms_dominate (fun i ↦ g i * z i) z hr (fun i ↦
        by rw [abs_mul]; gcongr; exact bg i)
    rw [eq]
    exact (rms_add _ _).trans
      (by linarith only [prod, rms_sup s hr bs, mul_le_mul_of_nonneg_left zcap hr])
  exact ⟨zcap, dzcap⟩

end JaxHPLean.Transformer.BranchSignal
