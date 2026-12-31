/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Probability.GaussianGateTransfer
public import JaxHPLean.CompleteP.MLP.Normalization.MLPObservedUpdate
public import JaxHPLean.CompleteP.MLP.Normalization.MLPMatrixLaw

/-! Conditional on every weight outside the two MLP matrices, the actual
hidden backward signal of a singleton has a shape-independent relative
fourth-moment bound. The loss and every subsequent transformer layer may
depend on both projections through their observed forward activations. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory GaussianMatrix
open scoped NNReal
variable {s : Shape}

/-- The loss gradient at the hidden units of the MLP at layer `l` for one training token: the
squared-ReLU slope `2 relu(y)` times the output-bias gradient pulled back through the down
matrix. -/
def hiddenAdjoint (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ) (u target : Token s)
    (l : Layer s) (j : Hidden s) :=
  let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
  let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
  2 * relu (mlpPreactivation r θ l x j) * downPull θ l (fun i ↦ gradient f θ (.downBias l i)) j

theorem installed_up_prefix (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ) (u : Token s)
    (l : Layer s) (U : UMat s) :
    incoming r (installUp θ l U) sl (fun _ : Fin 1 ↦ u) (.mlp l) =
        incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) := by
  apply incoming_congr; intro p hp; cases p <;> simp_all [installUp, owner]

/-- The hidden vector observed by the Gaussian coupling is exactly the
loss adjoint of the model with the chosen up matrix installed. -/
theorem hiddenObservation_at_up (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) (U : UMat s) :
    let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
    let z := normalize r θ (.mlp l) x
    hiddenObservation r θ sl u target l (fun j ↦ ∑ i, z i * U (j, i)) =
        hiddenAdjoint r (installUp θ l U) sl u target l := by
  intro x z
  let w := installUp θ l U
  let f := fun ζ ↦ loss (B := 1) (T := 1) r ζ sl (fun _ _ ↦ u) (fun _ _ ↦ target)
  let y := fun j ↦ θ (.upBias l j) + ∑ i, z i * U (j, i)
  let held := holdPreactivation θ l y
  have pre (j) : mlpPreactivation r w l x j = y j :=
      by simp only [w, mlpPreactivation, affine, installUp, ite_true, y, z, normalize, mul_comm]
  have fixed : holdPreactivation w l (mlpPreactivation r w l x) = held := by
    ext p
    cases p <;> simp (config := {contextual := true}) [held, w, holdPreactivation, installUp, pre]
  have bias (i) : gradient f w (.downBias l i) = gradient f held (.downBias l i) := by
    have hb := holdPreactivation_bias_gradient r w sl u target l i
    dsimp only at hb; rw [installed_up_prefix r θ sl u l U] at hb
    change gradient f w _ = gradient f (holdPreactivation w l (mlpPreactivation r w l x)) _ at hb
    rwa [fixed] at hb
  ext j
  unfold hiddenAdjoint
  rw [installed_up_prefix]
  change 2 * relu (y j) * downPull held l (fun i ↦ gradient f held (.downBias l i)) j =
    2 * relu (mlpPreactivation r w l x j) * downPull w l (fun i ↦ gradient f w (.downBias l i)) j
  simp_rw [pre, bias]; rfl

theorem measurable_hiddenAdjoint (r : Recipe) (sl : Fin s.heads → ℝ) (u target : Token s)
    (l : Layer s) :
    Measurable (fun θ ↦ hiddenAdjoint r θ sl u target l) := by
  let x := fun θ ↦ incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
  have mx : Measurable x :=
      (measurable_pi_apply 0).comp (streamAt_measurable r sl (fun _ : Fin 1 ↦ u) _)
  let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
  have mg i : Measurable (fun θ ↦ gradient f θ (.downBias l i)) :=
    (gradient_continuous (loss_contDiff (B := 1) (T := 1) r sl _ _) _).measurable
  apply Measurable.of_eval; intro j
  change Measurable (fun θ ↦ 2 * relu (mlpPreactivation r θ l (x θ) j) *
      downPull θ l (fun i ↦ gradient f θ (.downBias l i)) j)
  dsimp only [relu, mlpPreactivation, normalize, affine, average, downPull]; fun_prop

/-- With any fixed remaining parameters and zero up biases, replacing the
two selected matrices by their independent Gaussian initializations makes
the hidden adjoint satisfy a uniform relative fourth-moment bound with
failure O(1 / hidden width). Either Gaussian variance may vanish. -/
theorem gaussian_hidden_adjoint_fixed (r : Recipe) (v : ℝ≥0) :
    ∃ K > (0 : ℝ), ∃ C : ℝ, ∀ (s : Shape) (θ : Weights s) (sl : Fin s.heads → ℝ)
        (u target : Token s)
      (l : Layer s), (∀ j, θ (.upBias l j) = 0) →
      let w := hiddenVariance r s v
      let μ := (iidEntries (Hidden s) (Channel s) w).prod (iidEntries (Channel s) (Hidden s) w)
      μ.real {p | ¬fourthControlled K
          (hiddenAdjoint r (installDown (installUp θ l p.1) l p.2) sl u target l)} ≤
        C / Fintype.card (Hidden s) := by
  obtain ⟨K, kp, C, unif⟩ := gaussian_gate_span
  refine ⟨K, kp, C, ?_⟩
  intro s θ sl u target l bias w μ
  let X := UMat s × DMat s
  let ν := iidEntries (Channel s) (Hidden s) w
  let μU := iidEntries (Hidden s) (Channel s) w
  let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
  let z := normalize r θ (.mlp l) x
  let y := fun (U : UMat s) j ↦ ∑ i, z i * U (j, i)
  let h := fun U j ↦ relu (y U j) ^ 2
  let model := fun (p : X) ↦ installDown (installUp θ l p.1) l p.2
  let swapD := fun (p : X × DMat s) ↦ (p.1.1, refreshRows (h p.1.1) p.1.2 p.2)
  let f := fun ζ ↦ loss (B := 1) (T := 1) r ζ sl (fun _ _ ↦ u) (fun _ _ ↦ target)
  let b := fun p i ↦ gradient f (model p) (.downBias l i)
  let Z := fun (p : X) (D : DMat s) j ↦ ∑ i, b p i * D (i, j)
  let g := fun p ↦ hiddenAdjoint r (model (swapD p)) sl u target l
  have my : Measurable y := by unfold y; fun_prop
  have mh : Measurable h := by unfold h relu; fun_prop
  have lawD : MeasurePreserving swapD (μ.prod ν) μ := refreshDown_preserves w h mh
  have myLaw := (probe_law μU id w (MeasurePreserving.id μU).hasLaw z).measurePreserving my
  have mg : Measurable (fun p ↦ hiddenAdjoint r (model p) sl u target l) :=
    (measurable_hiddenAdjoint r sl u target l).comp (measurable_installMatrices θ l)
  have bad : MeasurableSet {p | ¬fourthControlled K (hiddenAdjoint r (model p) sl u target l)} :=
    (measurable_fourthControlled_bad K).preimage mg
  have pre (U : UMat s) (j) : mlpPreactivation r (installUp θ l U) l x j = y U j := by
    simp only [y, z, mlpPreactivation, affine, normalize, installUp, ite_true, bias, zero_add,
        mul_comm]
  rw [← lawD.hasLaw.measureReal_eq (p := fun p ↦
      ¬fourthControlled K (hiddenAdjoint r (model p) sl u target l)) bad]
  apply gaussian_gate_transfer (unif (Hidden s)) μ ν (fun p : X ↦ y p.1) (my.comp measurable_fst) _
    (myLaw.comp (measurePreserving_fst (μ := μU) (ν := ν))).hasLaw Z _ g (mg.comp lawD.measurable)
  swap
  · intro p
    exact ⟨_, (gaussian_hidden_adjoint_span r v (installUp θ l p.1) sl u target l p.2).1⟩
  · intro p c
    have sp := (gaussian_hidden_adjoint_span r v (installUp θ l p.1) sl u target l p.2).2 c
    dsimp only at sp
    rw [installed_up_prefix] at sp
    have pre' (j) : mlpPreactivation r (installUp θ l p.1) l
        (incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0) j = y p.1 j := pre p.1 j
    simp_rw [pre'] at sp
    obtain ⟨k, shape⟩ := sp
    refine ⟨k, 2, ?_⟩
    intro j
    have past := incoming_congr r (model (swapD (p, c))) θ sl (fun _ : Fin 1 ↦ u) (.mlp l) (by
      intro a ha; cases a <;> simp_all [model, swapD, installDown, installUp, owner])
    dsimp only [g, hiddenAdjoint]; rw [past]
    change 2 * relu (mlpPreactivation r (installUp θ l p.1) l x j) * _ = _
    rw [pre]
    change _ = k * relu (y p.1 j) ^ 3 + 2 * (relu (y p.1 j) * Z p c j)
    rw [← mul_assoc (2 : ℝ) (relu (y p.1 j)) (Z p c j)]
    exact shape j

/-- The actual hidden adjoint at any selected MLP has bounded relative
fourth moment with failure O(1/N) under the full transformer initialization
law. This statement is uniform over shapes, layers and singleton labels. -/
theorem gaussian_hidden_adjoint (r : Recipe) (v : ℝ≥0) :
    ∃ K > (0 : ℝ), ∃ C : ℝ, ∀ (s : Shape) (sl : Fin s.heads → ℝ) (u target : Token s) (l : Layer s),
      (standardLaw s r v).real {θ | ¬fourthControlled K (hiddenAdjoint r θ sl u target l)} ≤ C /
          Fintype.card (Hidden s) := by
  obtain ⟨K, hK, C, bound⟩ := gaussian_hidden_adjoint_fixed r v
  refine ⟨K, hK, C, ?_⟩; intro s sl u target l
  apply mlp_matrix_bound r v l _
    ((measurable_fourthControlled_bad K).preimage (measurable_hiddenAdjoint r sl u target l))
  intro θ fixed
  exact bound s θ sl u target l (fun j ↦ (congrFun fixed (.upBias l j)).symm)

end JaxHPLean.Transformer.BranchSignal
