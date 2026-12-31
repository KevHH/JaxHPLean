/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.TransformerCalculus

/-! A structural zero gradient. Translating the keys of a softmax head by a
token-independent vector adds one constant to each visible score for a query.
Consequently the training loss has zero derivative in every key bias, even
when other attention and MLP parameter groups receive nonzero gradients. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer

theorem attend_add_const {T : ℕ} (t : Fin T) (score value : Fin T → ℝ) (c : ℝ) :
    attend t (fun k ↦ score k + c) value = attend t score value := by
  unfold attend
  simp_rw [Real.exp_add, mul_right_comm (Real.exp _) (Real.exp c), ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_ne_zero c)

/-- The weights with the key bias of each layer `l` shifted by `δ l`, and every other weight
kept. The shift adds to all scores of a query the same constant, which softmax ignores. -/
def translateKeys {s : Shape} (θ : Weights s) (δ : Layer s → Channel s → ℝ) : Weights s
  | .attnBias l .key i => θ (.attnBias l .key i) + δ l i
  | p => θ p

private theorem head_translate {s : Shape} {T : ℕ} (sl : Fin s.heads → ℝ) (t : Fin T)
    (q : Channel s → ℝ) (key value : Stream s T) (δ : Channel s → ℝ) :
    headValue sl t q (fun k i ↦ key k i + δ i) value = headValue sl t q key value := by
  funext i
  unfold headValue
  simp_rw [mul_add, Finset.sum_add_distrib, add_div, add_right_comm _ _ (sl _ * _)]
  exact attend_add_const _ _ _ _

theorem attention_translate {s : Shape} {T : ℕ} (θ : Weights s) (δ : Layer s → Channel s → ℝ)
    (l : Layer s) (sl : Fin s.heads → ℝ) (x : Stream s T) (t : Fin T) :
    attention (translateKeys θ δ) l sl x t = attention θ l sl x t := by
  have key (k) : project (translateKeys θ δ) l .key (x k) = fun i ↦ project θ l .key (x k) i +
      δ l i := by
    funext i
    simp [project, affine, translateKeys]
    ring
  unfold attention
  simp_rw [key]
  change project θ l .out (headValue sl t _ _ _) = project θ l .out (headValue sl t _ _ _)
  rw [head_translate]
  rfl

theorem logits_translate {s : Shape} {T : ℕ} (r : Recipe) (θ : Weights s)
    (δ : Layer s → Channel s → ℝ) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s) :
    logits r (translateKeys θ δ) sl tokens = logits r θ sl tokens := by
  have block_eq (l : Layer s) (x : Stream s T) :
      block r (translateKeys θ δ) sl l x = block r θ sl l x := by
    unfold block
    simp only [show ∀ site y, normalize r (translateKeys θ δ) site y = normalize r θ site y
      from fun _ _ ↦ rfl, attention_translate]
    rfl
  unfold logits features
  simp only [block_eq]
  rfl

theorem keyBias_gradient {s : Shape} {B T : ℕ+} (r : Recipe) (θ : Weights s)
    (sl : Fin s.heads → ℝ) (inputs targets : Batch s B T) (l : Layer s) (i : Channel s) :
    gradient (fun w ↦ loss r w sl inputs targets) θ (.attnBias l .key i) = 0 := by
  let p := Parameter.attnBias l .key i
  have same (z : ℝ) : loss r (Function.update θ p z) sl inputs targets =
      loss r θ sl inputs targets := by
    let δ := fun l' i' ↦ if l' = l ∧ i' = i then z - θ p else 0
    have weights : Function.update θ p z = translateKeys θ δ := by
      funext j
      cases j <;> simp [Function.update, p, translateKeys, δ]
      rename_i l' proj i'
      cases proj <;> simp
      split_ifs <;> grind
    rw [weights]
    simp only [loss, logits_translate]
  change deriv (fun z ↦ loss r (Function.update θ p z) sl inputs targets) (θ p) = 0
  rw [funext same, deriv_const]

/-- The actual AdamW trajectory leaves every key bias and both of its moments
at their initial values. Biases are outside the weight-decay group. -/
theorem keyBias_train {s : Shape} {B T : ℕ+} (r : Recipe) (initial : Weights s)
    (sl : Fin s.heads → ℝ)
    (inputs targets : ℕ → Batch s B T) (rate : ℕ → ℝ) (ε finalε decay β₁ β₂ : ℝ)
    (l : Layer s) (i : Channel s) (t : ℕ) :
    train r initial sl inputs targets rate ε finalε decay β₁ β₂ t (.attnBias l .key i) =
      ⟨initial (.attnBias l .key i), 0, 0⟩ := by
  unfold train
  induction t with
  | zero => rfl
  | succ t ih => simp only [AdamW.train, ih, one_mul, keyBias_gradient]
                 simp [AdamW.step, group]

end JaxHPLean.Transformer
