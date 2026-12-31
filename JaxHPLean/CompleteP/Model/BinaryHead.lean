/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.LayerNorm
public import JaxHPLean.CompleteP.Model.GroupDescent
public import JaxHPLean.CompleteP.Model.RepeatedTraining
public import Mathlib.Data.List.FinRange

/-! A single labeled token gives a supervised tangent in the full final MLP.
The backbone may be arbitrary. The only nondegeneracy assumption on the binary
head is that the difference of its rows varies across channels. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

theorem layers_ne_nil (s : Shape) : List.finRange (s.layers : ℕ) ≠ [] := by
  intro eq
  have len := congrArg List.length eq
  simp at len

/-- The last layer `L - 1`, taken as the last entry of the layer list that `features` folds
over. -/
def finalLayer (s : Shape) : Layer s := (List.finRange (s.layers : ℕ)).getLast (layers_ne_nil _)

/-- The line through `θ` that moves the down-projection bias of the final layer by
`a * depthRatio * w` and keeps every other weight. The residual multiplier `1 / depthRatio`
turns this into a shift of the final stream by exactly `a * w`. -/
def biasPath (r : Recipe) (θ : Weights S) (w : Channel S → ℝ) (a : ℝ) : Weights S
  | .downBias l i =>
    if l = finalLayer S then θ (.downBias l i) + a * (depthRatio r S * w i)
    else θ (.downBias l i)
  | p => θ p

/-- Along `biasPath` only the down-projection bias of the final layer moves. So the earlier
layers compute the same stream, and the stream after the last layer moves by exactly `a * w` at
every position, whatever the backbone weights. -/
private theorem terminal_stream {T : ℕ} (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ)
    (tok : Fin T → Token S)
    (w : Channel S → ℝ) (a : ℝ) :
    let stream := fun (z : Weights S) ↦ (List.finRange (L : ℕ)).foldl (fun x k ↦ block r z sl k x)
      (fun t i ↦ z (.embed (tok t) i))
    stream (biasPath r θ w a) = fun t i ↦ stream θ t i + a * w i := by
  let ls := List.finRange (L : ℕ)
  let l := finalLayer S
  have parts : ls.dropLast ++ [l] = ls := List.dropLast_append_getLast (layers_ne_nil S)
  have fresh : l ∉ ls.dropLast := by
    have nd := List.nodup_finRange (L : ℕ)
    change ls.Nodup at nd
    rw [← parts, List.nodup_append] at nd
    exact fun mem ↦ nd.2.2 l mem l (by simp) rfl
  let z := biasPath r θ w a
  have normal (k : Layer S) (x : Stream S T) (hk : k ≠ l) :
      block r z sl k x = block r θ sl k x := by
    funext t i
    simp [block, mlp, affine, z, biasPath, hk, l]
    rfl
  have walk (ks : List (Layer S)) (hk : l ∉ ks) (x : Stream S T) :
      ks.foldl (fun y k ↦ block r z sl k y) x = ks.foldl (fun y k ↦ block r θ sl k y) x := by
    induction ks generalizing x with
    | nil => rfl
    | cons k ks ih => simp only [List.foldl_cons, ih (by grind) _, normal k x (by grind)]
  have terminal (x : Stream S T) (t i) : block r z sl l x t i = block r θ sl l x t i + a * w i := by
    have depth : depthRatio r S ≠ 0 := (depthRatio_pos r S).ne'
    have alg (mid b tail : ℝ) : mid + (1 / depthRatio r S) *
        (b + a * (depthRatio r S * w i) + tail) =
        mid + (1 / depthRatio r S) * (b + tail) + a * w i := by field_simp [depth]; ring
    simp only [block, mlp, affine, z, l, biasPath, ↓reduceIte]
    exact alg _ _ _
  let e : Stream S T := fun t i ↦ θ (.embed (tok t) i)
  change ls.foldl (fun y k ↦ block r z sl k y) e = fun t i ↦
      ls.foldl (fun y k ↦ block r θ sl k y) e t i + a * w i
  rw [← parts]
  simp only [List.foldl_append, List.foldl_cons, List.foldl_nil]
  change block r z sl l (ls.dropLast.foldl _ _) = _
  rw [walk _ fresh]
  exact funext fun t ↦ funext fun i ↦ terminal _ t i

/-- The readout row of token 0 minus that of token 1, channel by channel: the direction of
feature space that the binary margin reads. -/
def classDifference (θ : Weights S) (i : Channel S) := θ (.readout 0 i) - θ (.readout 1 i)

/-- The logit of token 0 minus the logit of token 1 on the one-token sequence `u`. Token 0 is the
target in the singleton theorems, so a positive margin is a correct prediction. -/
def binaryMargin (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S) :=
  let f := logits r θ sl (fun _ : Fin 1 ↦ u) 0
  f 0 - f 1

theorem position_margin_path {T : ℕ} (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ)
    (tok : Fin T → Token S) (t : Fin T)
    (gain : ∀ i, θ (.gain .final i) = 1) (shift : ∀ i, θ (.shift .final i) = 0)
    (direction : Channel S → ℝ) (a : ℝ) :
    let x := (List.finRange (L : ℕ)).foldl (fun y k ↦ block r θ sl k y)
        (fun k i ↦ θ (.embed (tok k) i))
    let f := logits r (biasPath r θ direction a) sl tok t
    f 0 - f 1 = (r.baseWidth : ℝ) * LayerNorm.score r.normEps (classDifference θ)
        (fun i ↦ x t i + a * direction i) := by
  let w := classDifference θ
  let z := biasPath r θ direction a
  let x := (List.finRange (L : ℕ)).foldl (fun y k ↦ block r θ sl k y)
      (fun k i ↦ θ (.embed (tok k) i))
  let y := fun i ↦ x t i + a * direction i
  have feat (i) : features r z sl tok t i =
      LayerNorm.center y i / Real.sqrt (LayerNorm.cov y y + r.normEps) := by
    unfold features
    have same := congrFun (terminal_stream r θ sl tok direction a) t
    change normalize r z .final _ i = _
    rw [show (List.finRange (L : ℕ)).foldl (fun v k ↦ block r z sl k v)
      (fun k j ↦ z (.embed (tok k) j)) t = y from same]
    simp only [normalize, z, biasPath, gain, shift, one_mul, add_zero]
    simp only [LayerNorm.cov, LayerNorm.center, ← sq]
  change logits r z sl tok t 0 - logits r z sl tok t 1 = _ * LayerNorm.score r.normEps w y
  unfold logits
  simp only [feat]
  rw [← mul_sub, ← Finset.sum_sub_distrib, LayerNorm.score_eq]
  simp only [z, biasPath, w, classDifference, sub_mul]
  simp only [average, CompleteP.multiplier, widthRatio, Channel, binaryShape, Fintype.card_prod,
      Fintype.card_fin, Nat.cast_mul]
  field_simp

/-- The logistic loss `log (1 + exp (-m))` of a binary margin `m`. The two-class cross-entropy
is this loss at the difference of the two logits (`binary_ce_eq`). Its derivative is the
negative of the factor `Real.sigmoid (-m)`. -/
def logisticLoss (m : ℝ) := Real.log (1 + Real.exp (-m))

theorem binary_ce_eq (f : Fin 2 → ℝ) :
    Real.log (∑ v, Real.exp (f v)) - f 0 = logisticLoss (f 0 - f 1) := by
  have factor :
      Real.exp (f 0) + Real.exp (f 1) = (1 + Real.exp (-(f 0 - f 1))) * Real.exp (f 0) := by
    rw [neg_sub, Real.exp_sub]
    field_simp
  rw [Fin.sum_univ_two, factor, Real.log_mul (by positivity) (Real.exp_pos _).ne', Real.log_exp]
  simp [logisticLoss]

private theorem logisticLoss_eq (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S) :
    loss (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) =
        logisticLoss (binaryMargin r θ sl u) := by
  change average (fun _ : Fin 1 ↦ average (fun t : Fin 1 ↦
    Real.log (∑ v, Real.exp (logits r θ sl (fun _ ↦ u) t v)) - logits r θ sl (fun _ ↦ u) t 0)) = _
  simpa only [average, Fin.sum_univ_one, Fintype.card_fin, Nat.cast_one, div_one] using!
    binary_ce_eq (logits r θ sl (fun _ : Fin 1 ↦ u) 0)

theorem logisticLoss_deriv (m : ℝ) :
    HasDerivAt logisticLoss (-(Real.exp (-m) / (1 + Real.exp (-m)))) m := by
  have d := (((hasDerivAt_id m).neg.exp.const_add 1).log (by dsimp; positivity))
  convert! d using 1
  simp
  ring

/-- On a single binary example the loss gradient is a strictly negative
multiple of the target-minus-competitor margin gradient at every coordinate. -/
theorem singleton_loss_gradient (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ)
    (u : Token S) (p : Parameter S) :
    let m := binaryMargin r θ sl u
    gradient (fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ 0)) θ p =
      -(Real.exp (-m) / (1 + Real.exp (-m))) * gradient (fun w ↦ binaryMargin r w sl u) θ p := by
  let f := fun w : Weights S ↦ binaryMargin r w sl u
  have score := logits_differentiable (θ := id) (z := θ) r (fun _ ↦ by fun_prop) sl
    (fun _ : Fin 1 ↦ u) 0
  have diff : DifferentiableAt ℝ f θ := (score 0).sub (score 1)
  have d : HasDerivAt (fun z ↦ f (Function.update θ p z)) (gradient f θ p) (θ p) :=
    ((show DifferentiableAt ℝ f (Function.update θ p (θ p)) by simpa using diff).comp (θ p)
      (hasDerivAt_update θ p (θ p)).differentiableAt).hasDerivAt
  have hd := ((logisticLoss_deriv (f (Function.update θ p (θ p)))).comp (θ p) d).deriv
  unfold gradient
  simp_rw [logisticLoss_eq]
  simpa only [Function.comp_def, Function.update_eq_self] using! hd

/-- Residual vector immediately before the final normalization on one token. -/
def terminalInput (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S) :=
  (List.finRange (L : ℕ)).foldl (fun y k ↦ block r θ sl k y)
      (fun (_ : Fin 1) i ↦ θ (.embed u i)) 0

theorem binary_margin_score (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (gain : ∀ i, θ (.gain .final i) = 1) (shift : ∀ i, θ (.shift .final i) = 0) :
    binaryMargin r θ sl u = r.baseWidth * LayerNorm.score r.normEps (classDifference θ)
        (terminalInput r θ sl u) := by
  have zero : biasPath r θ 0 0 = θ := by funext p; cases p <;> simp [biasPath]
  simpa only [zero, zero_mul, add_zero, terminalInput, binaryMargin] using
    position_margin_path r θ sl (fun _ : Fin 1 ↦ u) 0 gain shift 0 0

/-- The last output bias enters the final stream additively. This formula
retains the common margin factor and both centering terms of LayerNorm. -/
theorem final_bias_gradient (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (gain : ∀ i, θ (.gain .final i) = 1) (shift : ∀ i, θ (.shift .final i) = 0) (i : Channel S) :
    let x := terminalInput r θ sl u
    let D := Real.sqrt (LayerNorm.cov x x + r.normEps)
    let m := binaryMargin r θ sl u
    let g := gradient (fun z ↦ loss (B := 1) (T := 1) r z sl (fun _ _ ↦ u) (fun _ _ ↦ 0)) θ
    (-(depthRatio r S * Fintype.card (Channel S))) * g (.downBias (finalLayer S) i) =
      (Real.exp (-m) / (1 + Real.exp (-m))) *
        ((r.baseWidth : ℝ) * LayerNorm.center (classDifference θ) i / D - m *
            LayerNorm.center x i / D ^ 2) := by
  let x := terminalInput r θ sl u
  let w := classDifference θ
  let e : Channel S → ℝ := Pi.single i 1
  let p := Parameter.downBias (finalLayer S) i
  let path := biasPath r θ e
  let f := fun z ↦ loss (B := 1) (T := 1) r z sl (fun _ _ ↦ u) (fun _ _ ↦ 0)
  let m := binaryMargin r θ sl u
  let D := Real.sqrt (LayerNorm.cov x x + r.normEps)
  have dp : 0 < D :=
      Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (LayerNorm.cov_self_nonneg _) r.normEps_pos)
  have zero : path 0 = θ := by funext q; cases q <;> simp [path, biasPath]
  have line (a : ℝ) : binaryMargin r (biasPath r θ e a) sl u = _ :=
    position_margin_path r θ sl (fun _ : Fin 1 ↦ u) 0 gain shift e a
  have md := (LayerNorm.score_directional r.normEps_pos w x e).const_mul (r.baseWidth : ℝ)
  have slope := (funext line).symm ▸ md
  have m0 : binaryMargin r (path 0) sl u = m := by rw [zero]
  have ld := ((m0.symm ▸ logisticLoss_deriv m).comp 0 slope).deriv
  have loss_eq (a : ℝ) : f (path a) = logisticLoss (binaryMargin r (path a) sl u) :=
    logisticLoss_eq ..
  change deriv (fun a ↦ logisticLoss (binaryMargin r (path a) sl u)) 0 = _ at ld
  simp_rw [← loss_eq] at ld
  have one (a : ℝ) : path a = Function.update θ p (θ p + a * depthRatio r S) := by
    funext q
    cases q <;> simp [path, biasPath, p, Function.update, e, Pi.single_apply]
    split_ifs <;> grind
  have d := gradient_hasDerivAt (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) p
  have along := (show HasDerivAt (fun z ↦ f (Function.update θ p z)) (gradient f θ p)
    (θ p + (0 : ℝ) * depthRatio r S) by simpa using! d).comp 0
      (((hasDerivAt_id (0 : ℝ)).mul_const (depthRatio r S)).const_add (θ p))
  have eq : deriv (fun a ↦ f (path a)) 0 = gradient f θ p * depthRatio r S := by
    simp_rw [one]
    simpa using! along.deriv
  have at0 := line 0
  change binaryMargin r (path 0) sl u = _ at at0
  simp only [zero, zero_mul, add_zero] at at0
  change m = (r.baseWidth : ℝ) * (LayerNorm.cov w x / D) at at0
  rw [eq] at ld
  simp only [e, LayerNorm.cov_single, m0] at ld
  change gradient f θ p * depthRatio r S = -(Real.exp (-m) / (1 + Real.exp (-m))) *
    (r.baseWidth * ((LayerNorm.center w i / Fintype.card (Channel S) *
        (LayerNorm.cov x x + r.normEps) -
      LayerNorm.cov w x * (LayerNorm.center x i / Fintype.card (Channel S))) / D ^ 3)) at ld
  change -(depthRatio r S * Fintype.card (Channel S)) * gradient f θ p = _
  rw [show LayerNorm.cov x x + r.normEps = D ^ 2 from
    (Real.sq_sqrt (add_nonneg (LayerNorm.cov_self_nonneg _) r.normEps_pos.le)).symm] at ld
  change -(depthRatio r S * Fintype.card (Channel S)) * gradient f θ p =
      (Real.exp (-m) / (1 + Real.exp (-m))) *
    ((r.baseWidth : ℝ) * LayerNorm.center w i / D - m * LayerNorm.center x i / D ^ 2)
  let q := Real.exp (-m) / (1 + Real.exp (-m))
  change gradient f θ p * depthRatio r S = -q * _ at ld
  change _ = q * _
  conv_rhs => rw [at0]
  field_simp [dp.ne'] at ld ⊢
  linear_combination -ld

/-- All weights after one supervised update on input u, target zero and zero decay. -/
def singletonStep (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (η ε finalε β₁ β₂ : ℝ) : Weights S := fun p ↦
  (train (B := 1) (T := 1) r θ sl (fun _ _ _ ↦ u) (fun _ _ _ ↦ 0)
    (fun _ ↦ η) ε finalε 0 β₁ β₂ 1 p).weight

/-- The first-order change of the binary margin on `u` when only group `g` moves, along the
segment from `θ` to the weights after one supervised AdamW step on `u` with target 0. -/
def marginSlope (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S) (η ε finalε β₁ β₂ : ℝ) :=
  let next := singletonStep r θ sl u η ε finalε β₁ β₂
  deriv (fun a ↦ binaryMargin r (groupPath g θ next a) sl u) 0

theorem loss_margin_path_deriv (r : Recipe) (θ next : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S) :
    let m := binaryMargin r θ sl u
    deriv (fun a ↦ loss (B := 1) (T := 1) r (groupPath g θ next a) sl (fun _ _ ↦ u)
        (fun _ _ ↦ 0)) 0 =
      -(Real.exp (-m) / (1 + Real.exp (-m))) *
        deriv (fun a ↦ binaryMargin r (groupPath g θ next a) sl u) 0 := by
  let m := fun a ↦ binaryMargin r (groupPath g θ next a) sl u
  have smooth : DifferentiableAt ℝ (fun w : Weights S ↦ binaryMargin r w sl u) θ := by
    have logitsAt := logits_differentiable (θ := id)
        (z := θ) r (fun _ ↦ by fun_prop) sl (fun _ : Fin 1 ↦ u) 0
    exact (logitsAt 0).sub (logitsAt 1)
  have dm : HasDerivAt m (deriv m 0) 0 := (group_deriv g θ next smooth).differentiableAt.hasDerivAt
  have along (a) := logisticLoss_eq r (groupPath g θ next a) sl u
  change deriv (fun a ↦ loss (B := 1) (T := 1) r (groupPath g θ next a) sl (fun _ _ ↦ u)
      (fun _ _ ↦ 0)) 0 = _
  simp_rw [along]
  have zero : groupPath g θ next 0 = θ := by funext p; simp [groupPath]
  have initial : m 0 = binaryMargin r θ sl u := by dsimp only [m]; rw [zero]
  simpa only [initial] using! ((logisticLoss_deriv (m 0)).comp 0 dm).deriv

theorem group_loss_margin_slope (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S) (η ε finalε β₁ β₂ : ℝ) :
    let m := binaryMargin r θ sl u
    groupLossSlope (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) g η ε finalε β₁ β₂ =
      -(Real.exp (-m) / (1 + Real.exp (-m))) * marginSlope r θ sl u g η ε finalε β₁ β₂ :=
  loss_margin_path_deriv r θ _ sl u g

/-- The signed binary margin slope is positive exactly when the isolated
update descends to first order on this one-example loss. -/
theorem margin_slope_pos_iff (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S) (η ε finalε β₁ β₂ : ℝ) :
    let next := singletonStep r θ sl u η ε finalε β₁ β₂
    0 < deriv (fun a ↦ binaryMargin r (groupPath g θ next a) sl u) 0 ↔
      groupLossSlope (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0)
        g η ε finalε β₁ β₂ < 0 := by
  rw [group_loss_margin_slope, neg_mul, neg_lt_zero, mul_pos_iff_of_pos_left (by positivity)]
  rfl

end JaxHPLean.Transformer
