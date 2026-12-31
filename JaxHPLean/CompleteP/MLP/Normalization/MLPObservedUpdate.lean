/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.MLP.Normalization.MLPForwardObservation
public import JaxHPLean.CompleteP.MLP.Normalization.MLPNormMovement
public import JaxHPLean.CompleteP.Model.RepeatedTraining
public import JaxHPLean.Foundations.GaussianObservation

/-! An exact finite Gaussian coupling for the trained input normalization.
Fix all weights outside the selected up matrix. Three independent matrices
give a new up matrix with its original iid law, while the actual learned
gain and shift updates can be evaluated using only the first two draws. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open GaussianMatrix MeasureTheory ProbabilityTheory
open scoped NNReal
variable {s : Shape}

/-- An up matrix of one MLP, indexed by hidden unit and channel. -/
abbrev UMat (s : Shape) := Hidden s × Channel s → ℝ
/-- A down matrix of one MLP, indexed by channel and hidden unit. -/
abbrev DMat (s : Shape) := Channel s × Hidden s → ℝ

/-- The weights `θ` with the up matrix of the MLP at layer `l` replaced by `U`. -/
def installUp (θ : Weights s) (l : Layer s) (U : Hidden s × Channel s → ℝ) : Weights s
  | .up k j i => if k = l then U (j, i) else θ (.up k j i)
  | p => θ p

/-- The backward vector at the hidden gates, given their forward matrix
product. Holding the other weights fixed allows this map to be used as
the second, adaptively selected Gaussian observation. -/
def hiddenObservation (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) (obs : Hidden s → ℝ) (j : Hidden s) :=
  let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
  let y := fun k ↦ θ (.upBias l k) + obs k
  let held := holdPreactivation θ l y
  2 * relu (y j) * downPull held l (fun i ↦ gradient f held (.downBias l i)) j

private theorem measurable_hiddenObservation (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) : Measurable (hiddenObservation r θ sl u target l) := by
  let y := fun (obs : Hidden s → ℝ) k ↦ θ (.upBias l k) + obs k
  let held := fun o ↦ holdPreactivation θ l (y o)
  have mh : Measurable held := by
    apply Measurable.of_eval; intro p
    cases p <;> dsimp only [held, holdPreactivation, y] <;>
      first | exact measurable_const | split <;> fun_prop
  let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
  have mg (i) : Measurable (fun o ↦ gradient f (held o) (.downBias l i)) :=
    (gradient_continuous (loss_contDiff (B := 1) (T := 1) r sl _ _) _).measurable.comp mh
  apply Measurable.of_eval; intro j
  change Measurable (fun o ↦ 2 * relu (y o j) * ∑ i, gradient f (held o) (.downBias l i) *
      θ (.down l i j))
  unfold relu y; fun_prop

private theorem installed_gradients (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) (U : UMat s) (i : Channel s) :
    let w := installUp θ l U
    let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
    let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
    let z := normalize r θ (.mlp l) x
    let obs := fun j ↦ ∑ k, z k * U (j, k)
    let q := hiddenObservation r θ sl u target l obs
    let pull := ∑ j, q j * U (j, i)
    gradient f w (.shift (.mlp l) i) = pull ∧ gradient f w (.gain (.mlp l) i) =
        standardizedInput r x i * pull := by
  intro w f x z obs q pull
  have past := incoming_congr r w θ sl (fun _ : Fin 1 ↦ u) (.mlp l) (by
    intro p h; cases p <;> simp_all [w, installUp, owner])
  have y (j) : mlpPreactivation r w l x j = θ (.upBias l j) + obs j := by
    simp only [mlpPreactivation, w, affine, installUp, ite_true, obs, z, normalize, mul_comm]
  have held : holdPreactivation w l (mlpPreactivation r w l x) =
      holdPreactivation θ l (fun j ↦ θ (.upBias l j) + obs j) := by
    ext p; cases p <;> simp (config := { contextual := true }) [w, holdPreactivation, installUp, y]
  have h := mlp_norm_gradients_of_forward_observation r w sl u target l i
  dsimp only at h
  rw [past] at h
  let y₀ := mlpPreactivation r w l x
  let h₀ := holdPreactivation w l y₀
  let v := ∑ j, w (.up l j i) * (2 * relu (y₀ j) *
      downPull h₀ l (fun k ↦ gradient f h₀ (.downBias l k)) j)
  change gradient f w _ = v ∧ gradient f w _ = standardizedInput r x i * v at h
  have eq : v = pull := by
    dsimp only [v, y₀, h₀, pull, q, hiddenObservation]
    rw [held]; simp_rw [y]
    apply Finset.sum_congr rfl; intro j _
    rw [mul_comm]; simp only [w, installUp, ite_true]; rfl
  rwa [← eq]

/-- Reconstruct the selected up matrix at its correct Gaussian variance,
conditional on fixing all other coordinates. The learned pre-LayerNorm
weights after one real supervised AdamW step agree for the two matrices
on every triple, at every rate, for every admissible beta pair. -/
theorem gaussian_observed_norm_step (r : Recipe) (v : ℝ≥0) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) (η ε finalε : ℝ) {β₁ β₂ : ℝ} (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    let μ := iidEntries (Hidden s) (Channel s) (hiddenVariance r s v)
    let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
    let z := normalize r θ (.mlp l) x
    let Q := hiddenObservation r θ sl u target l
    let weight := fun U ↦ firstWeights (B := 1) (T := 1) r (installUp θ l U) sl (fun _ _ ↦ u)
      (fun _ _ ↦ target) η ε finalε β₁ β₂
    MeasurePreserving (fun w ↦ refreshObserved z Q w.1 w.2.1 w.2.2) (μ.prod (μ.prod μ)) μ ∧
      ∀ a b c i, let U := refreshObserved z Q a b c
                 let M := refreshRows z a b
                 weight U (.gain (.mlp l) i) = weight M (.gain (.mlp l) i) ∧
                   weight U (.shift (.mlp l) i) = weight M (.shift (.mlp l) i) := by
  intro μ x z Q weight
  refine ⟨refreshObserved_preserves _ z Q (measurable_hiddenObservation ..), ?_⟩
  intro a b c i U M
  let y := fun j ↦ ∑ k, z k * a (j, k)
  have ⟨forward, back⟩ := refreshObserved_products z Q a b c
  have base (j) : ∑ k, z k * M (j, k) = y j :=
    refreshRow_observation z (fun k ↦ a (j, k)) (fun k ↦ b (j, k))
  have obsU : (fun j ↦ ∑ k, z k * U (j, k)) = y := funext forward
  have obsM : (fun j ↦ ∑ k, z k * M (j, k)) = y := funext base
  let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
  have grad (V : UMat s) (hV : (fun j ↦ ∑ k, z k * V (j, k)) = y) :
      gradient f (installUp θ l V) (.shift (.mlp l) i) = ∑ j, Q y j * V (j, i) ∧
      gradient f (installUp θ l V) (.gain (.mlp l) i) = standardizedInput r x i *
          (∑ j, Q y j * V (j, i)) := by
    rw [← hV]; exact installed_gradients r θ sl u target l V i
  have shift := (grad U obsU).1.trans ((back i).trans (grad M obsM).1.symm)
  have gain := (grad U obsU).2.trans ((congrArg (standardizedInput r x i *
      ·) (back i)).trans (grad M obsM).2.symm)
  simp only [weight, firstWeights, RepeatedTraining.first_weight _ _ _ _ _ _ _ _ h₁ h₂,
      RepeatedTraining.unitDirection]
  exact ⟨by rw [show gradient _ _ _ = _ from gain]; rfl,
    by rw [show gradient _ _ _ = _ from shift]; rfl⟩

/-- One normalized-input direction works on the entire conditional Gaussian
fiber. Its sum of squares is bounded by four times the stream width. -/
theorem observed_normalization_direction (r : Recipe) (θ : Weights s)
    (fixed : initialized θ = θ) (sl : Fin s.heads → ℝ) (u target : Token s) (l : Layer s)
    {ε finalε : ℝ} (he : 0 < ε) (hf : 0 < finalε) (a b : Hidden s × Channel s → ℝ) :
    let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
    let z := normalize r θ (.mlp l) x
    let Q := hiddenObservation r θ sl u target l
    let w := fun c ↦ installUp θ l (refreshObserved z Q a b c)
    let next := fun c ↦ firstWeights (B := 1) (T := 1) r (w c) sl (fun _ _ ↦ u)
      (fun _ _ ↦ target) 1 ε finalε 0 0
    let image := fun c ↦ normInputImage r (w c) (next c) l x
    ∃ d : Channel s → ℝ, (∑ i, d i ^ 2) ≤ 4 * (Fintype.card (Channel s) : ℝ) ∧
      ∀ c j, image c j = ∑ i, d i * refreshObserved z Q a b c (j, i) := by
  intro x z Q w next image
  let M := installUp θ l (refreshRows z a b)
  let unit := firstWeights (B := 1) (T := 1) r M sl (fun _ _ ↦ u) (fun _ _ ↦ target) 1 ε finalε
    0 0
  let d := normalize r unit (.mlp l) x - normalize r M (.mlp l) x
  have law :=
      (gaussian_observed_norm_step r 0 θ sl u target l 1 ε finalε (by norm_num : (0 : ℝ) < 1)
        (by norm_num : (0 : ℝ) < 1)).2 a b
  have eq (c j) : image c j = ∑ i, d i * refreshObserved z Q a b c (j, i) := by
    apply Finset.sum_congr rfl; intro i _
    have h := law c i
    change next c (.gain (.mlp l) i) = unit (.gain (.mlp l) i) ∧ next c (.shift (.mlp l) i) =
        unit (.shift (.mlp l) i) at h
    simp only [normalize, h.1, h.2, d, Pi.sub_apply, w, M, installUp, ite_true, mul_comm]
  have fixedM : initialized M = M := by
    ext p; have h := congrFun fixed p
    cases p <;> first | rfl | exact h
  have move := first_move (B := 1) (T := 1) r M sl (fun _ _ ↦ u) (fun _ _ ↦ target) one_pos he hf
    (by norm_num : (0 : ℝ) < 1) (by norm_num : (0 : ℝ) < 1)
  have norm := (normalization_update_bounds r M unit (.mlp l) x zero_le_one fixedM
    (fun i ↦ by simpa only [group, CompleteP.multiplier, mul_one] using! move (.gain (.mlp l) i))
    (fun i ↦ by
      simpa only [group, CompleteP.multiplier, mul_one] using! move (.shift (.mlp l) i))).2
  have size : ∑ i, d i ^ 2 ≤ 4 * (Fintype.card (Channel s) : ℝ) := by
    have sq := pow_le_pow_left₀ (Real.sqrt_nonneg _ : 0 ≤ rms d) norm 2
    change rms d ^ 2 ≤ (2 * 1 : ℝ) ^ 2 at sq
    rw [rms_sq] at sq
    apply (div_le_iff₀ (Nat.cast_pos.mpr Fintype.card_pos)).mp
    change meanSquare d ≤ 4
    norm_num at sq
    exact sq
  exact ⟨d, size, eq⟩

end JaxHPLean.Transformer.BranchSignal
