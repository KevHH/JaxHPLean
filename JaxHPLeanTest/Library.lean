/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean

/-! Worked examples for the core library. `scripts/verify.py` replays this file, and
then audits the axioms of every declaration with `Audit/Axioms.lean`. -/

namespace JaxHPLean.Tests
open Examples

-- This is a failure of a sufficient template, not a refutation of stability.
example : expectedPairing (MeasureTheory.Measure.dirac ()) input
    (fun ω ↦ branches "reflect" ω (input ω)) ≠ 0 := reflection_not_orthogonal

-- Conditional replay: missing branch facts remain quantified proof arguments.
example {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    (B : Branches Ω 2) (h : Ω → Vec 2)
    (C : ContractsHold μ B [orthogonalClaim, alignedClaim] h) :
    expectedMeanSquare μ (denote B [orthogonalClaim, alignedClaim] h) ≤
      (factor [orthogonalClaim, alignedClaim] : ℝ) * expectedMeanSquare μ h :=
  checker_sound B _ h (by decide +kernel) C

open MeasureTheory GaussianNetwork

-- Rectangular 3→2→3 then 3→5→3, non-unit variances and non-unit input.
example : HasMean (runLaw 2 3 (1/2) [2, 5] (Measure.dirac (fun _ : Fin 3 ↦ (2 : ℝ))))
    meanSquare (49/4) := by
  have inputMoment : HasMean (Measure.dirac (fun _ : Fin 3 ↦ (2 : ℝ))) meanSquare 4 :=
    ⟨integrable_dirac (by simp), by norm_num [meanSquare, average]⟩
  convert network_meanSquare 2 3 (1/2) [2, 5] _ inputMoment using 1
  norm_num

example : CompleteP.remainderRatio (1/7) 1 1 (9/10) (19/20) = 1/4 := by
  convert! Desiderata.CompleteP.bilinear_at_one (ε := 1) (β₁ := 9/10) (β₂ := 19/20)
    (by norm_num) (by norm_num) (by norm_num) 7 using 1
  norm_num

example : CompleteP.multiplier 4 3 .residualEpsilon = 1/12 ∧
    CompleteP.multiplier 4 3 .embeddingUnembeddingEpsilon = 1/4 ∧
    CompleteP.multiplier 4 3 .hiddenDecay = 4 := by norm_num [CompleteP.multiplier]

-- Causal masking and the log-partition are exercised on a two-class language model.
private def shape : Transformer.Shape := ⟨1, 2, 2, 2⟩
private def recipe : Transformer.Recipe := ⟨1, 1, 1, one_pos⟩

example : Transformer.loss (s := shape) (B := 1) (T := 1) recipe (fun _ ↦ 0)
    (fun _ ↦ 1) (fun _ _ ↦ 0) (fun _ _ ↦ 1) = Real.log 2 := by
  set_option backward.isDefEq.respectTransparency false in
  simp [Transformer.loss, Transformer.logits, average, Transformer.Token, shape]

-- With base width two, base variance 3, and four stream coordinates, the
-- full-model logit bound is 3 × 2² / 4 = 3. The sequence has two positions.
example (tokens : Fin 2 → Transformer.Token ⟨2, 2, 3, 2⟩) :
    let s : Transformer.Shape := ⟨2, 2, 3, 2⟩
    let r : Transformer.Recipe := ⟨2, 1, 1, one_pos⟩
    Transformer.MeanBounds (Transformer.standardLaw s r 3)
      (fun θ ↦ Transformer.logits r θ (fun _ ↦ 1) tokens 1 0 ^ 2) 0 3 := by
  dsimp only
  convert Transformer.initial_logit_bound ⟨2, 1, 1, one_pos⟩ 3 (fun _ ↦ 1) tokens 1 0 using 1
  norm_num [Transformer.Channel]

-- With N=512, L=1024, T=2, V=2 and unit base parameters, the joint
-- initialization failure probability is at most 21/128 at logit tolerance 1.
example (tokens : Fin 2 → Transformer.Token ⟨256, 2, 1024, 2⟩) :
    let s : Transformer.Shape := ⟨256, 2, 1024, 2⟩
    (Transformer.standardLaw s recipe 1).real (Transformer.initializationFailure recipe 1 1
      (fun _ ↦ 1) tokens) ≤ 21/128 := by
  dsimp only
  convert! Transformer.full_initialization_bound recipe 1 (by norm_num) 1 one_pos (fun _ ↦ 1) tokens using 1
  norm_num [Transformer.Channel, recipe]

-- Two distinct tokens in a causal context, three vocabulary entries, and an
-- interior attention output bias. The observable is the class-2 vs class-0
-- margin at the second position.
example : let s : Transformer.Shape := ⟨1, 2, 3, 3⟩
    ∀ᵐ θ ∂Transformer.standardLaw s recipe 1,
      Transformer.gradient (fun w ↦ Transformer.logits (s := s) recipe w (fun _ ↦ 1) (fun t : Fin 2 ↦ (t.castSucc : Fin 3)) 1 2 -
        Transformer.logits (s := s) recipe w (fun _ ↦ 1) (fun t : Fin 2 ↦ (t.castSucc : Fin 3)) 1 0)
        θ (.attnBias 1 .out (0,1)) ≠ 0 := by
  dsimp only
  exact Transformer.BranchSignal.gaussian_margin_gradient recipe 1 (by norm_num) _ _ _ (.attention 1)
    (i := (0,1)) (j := (0,0)) (by decide) (first := 2) (second := 0) (by decide)

-- One-token attention and squared-ReLU MLP have different derivative costs.
example : let s : Transformer.Shape := ⟨2, 3, 4, 2⟩
    Transformer.BranchSignal.tangentCost recipe 2 (.attention (s := s) 1) = 4 ∧
    Transformer.BranchSignal.tangentCost recipe 2 (.mlp (s := s) 1) = 384 := by
  norm_num [Transformer.BranchSignal.tangentCost, recipe]

-- The width-normalized supervised comparison works for an interior attention
-- branch and has an explicit finite-depth bound with no width factor.
example : let s := Transformer.binaryShape 2 3 9600
    (∫ θ, (Transformer.BranchSignal.scaledBiasGrad recipe (fun _ ↦ 1) (0 : Fin 2)
      (.attention (s := s) 3) (1, 2) θ -
      Transformer.BranchSignal.scaledBiasGrad recipe (fun _ ↦ 1) 0
        (.mlp (Transformer.finalLayer s)) (1, 2) θ) ^ 2
      ∂Transformer.standardLaw s recipe 1) ≤ 4*(Real.exp (1/100) - 1) := by
  dsimp only
  apply (Transformer.BranchSignal.gradient_drift recipe 1 (fun _ ↦ 1) 0 _ _).upper.trans_eq
  norm_num [recipe, Transformer.BranchSignal.maxCost]

-- A 6-channel Gaussian outgoing matrix. Even when the input signs are
-- chosen after seeing its weights, the chance that any has MS ≥ 16 is ≤ 1/64.
example : let s := Transformer.binaryShape 2 3 4
    (Transformer.standardLaw s recipe 1).real {θ | ∃ σ,
      16 ≤ meanSquare (GaussianMatrix.signImage (Transformer.BranchSignal.attnMatrix θ 2 .out) σ)} ≤
        1 / 64 := by
  dsimp only
  convert Transformer.BranchSignal.attention_sign_tail (s := Transformer.binaryShape 2 3 4)
    recipe 1 (by norm_num) 2 .out (Equiv.refl _) using 1 <;> norm_num [recipe,Transformer.Channel,Transformer.binaryShape]

-- For base width one and spectral caps two the finite upper coefficient is
-- 27. Test the actual five-layer residual prefactor and a non-unit base rate.
example (θ : Transformer.Weights (Transformer.binaryShape 2 3 5)) (fixed : Transformer.initialized θ = θ)
    (hv : ‖GaussianMatrix.matrixOperator (Transformer.BranchSignal.attnMatrix θ 2 .value)‖ ≤ 2)
    (ho : ‖GaussianMatrix.matrixOperator (Transformer.BranchSignal.attnMatrix θ 2 .out)‖ ≤ 2) :
    5*Transformer.BranchSignal.localMovement recipe θ (fun _ ↦ 0) 1 (.attention 2) (1/8) 1 1 (1/2) (3/4) ≤ 27/8 := by
  have bound := Transformer.BranchSignal.attention_movement_upper (η := 1/8) (ε := 1) (finalε := 1)
    (β₁ := 1/2) (β₂ := 3/4) recipe θ (fun _ ↦ 0) 1 2 (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) fixed (by norm_num) hv ho
  norm_num [recipe,Transformer.depthRatio,Transformer.binaryShape] at bound ⊢
  exact bound

open Transformer.BranchSignal

-- One moving channel out of four. Both endpoints of the frequency band count.
example : frequency (fun i : Fin 4 ↦ |if i = 3 then (-2 : ℝ) else 0|) (Set.Icc 1 2) = 1 / 4 := by
  classical
  simp only [frequency, Finset.card_filter, Fin.sum_univ_four, Fintype.card_fin, Set.mem_Icc]
  norm_num [Fin.ext_iff]

-- At the second position two keys compete. A score difference of log 3
-- assigns 3/4 to the earlier key. The first position masks the future key.
example : causalWeight (1 : Fin 2) (fun j ↦ if j = 0 then Real.log 3 else 0) 0 = 3/4 ∧
    causalWeight (0 : Fin 2) (fun _ ↦ 0) 1 = 0 := by
  norm_num [causalWeight,Finset.sum_filter,Fin.sum_univ_two,Fin.le_def,Real.exp_log (by norm_num : (0:ℝ) < 3)]

-- Two distinct rates, including a sign change. With beta1=0 and beta2=3/4
-- the cumulative coordinate displacement budget is twice their absolute sum.
example : trainingBudget 0 (3/4) (fun k ↦ if k = 0 then 1/8 else -1/4) 2 = 3/4 := by
  have four : Real.sqrt 4 = 2 := (Real.sqrt_eq_iff_mul_self_eq_of_pos (by norm_num)).mpr (by norm_num)
  norm_num [trainingBudget,AdamW.momentCap,Finset.sum_range_succ,Real.sqrt_div,four]

-- Cross the squared-ReLU gate in both directions. Its linearization misses
-- unit movement in the first case and overestimates the drop in the second.
example : (relu ((-1:ℝ)+2)^2-relu (-1)^2-2*relu (-1)*2 = 1) ∧
    (relu ((1:ℝ)-2)^2-relu 1^2-2*relu 1*(-2) = 3) := by norm_num [relu]

-- All four slices see unit preactivation movement when only the up biases
-- are increased by one. Width six also exercises non-square hidden weights.
example (b : Fin 4) : let s := Transformer.binaryShape 2 3 5
    let next : Transformer.Weights s := fun p ↦ match p with | .upBias .. => 1 | _ => 0
    mlpFourthMomentRoot recipe 0 next 2 0 b = 1 := by
  dsimp only
  rw [mlpFourthMomentRoot_eq]
  set_option backward.isDefEq.respectTransparency false in
  simp [mlpPreactivation, Transformer.affine, rms, meanSquare, average, 
    Transformer.Channel,Transformer.binaryShape]

-- A single selected unit can align perfectly at width one.
example : GaussianMatrix.sparseReadout (fun (_ _ : Fin 1) ↦ (1:ℝ)) (fun _ ↦ 1) 1 (1/2) := by
  refine ⟨{0},by simp,fun _ ↦ 1,?_⟩
  norm_num

-- An empty support never violates even a zero alignment tolerance.
example {ι κ : Type*} [Fintype ι] (D : κ → ι → ℝ) (w : ι → ℝ) :
    ¬ GaussianMatrix.sparseReadout D w 0 0 := by
  rintro ⟨P,size,a,large⟩
  have empty : P = ∅ := Finset.card_eq_zero.mp (Nat.le_zero.mp size)
  simp [empty] at large

-- A rectangular 4N-by-N MLP sends a stream covector back to 4N hidden
-- units. With all entries one, each hidden unit receives N contributions.
example (j : Transformer.Hidden (Transformer.binaryShape 2 3 1)) :
    Transformer.BranchSignal.downPull (s := Transformer.binaryShape 2 3 1) (fun _ ↦ 1) 0 (fun _ ↦ 1) j = 6 := by
  norm_num [Transformer.BranchSignal.downPull,Transformer.Channel,Transformer.binaryShape]

open Transformer

-- The learned score has genuine curvature. For centered channels ±3/4
-- the signed finite change is 3/5 and the tangent predicts 3/4.
example :
    let w : Fin 2 → ℝ := ![1,-1]
    let y : Fin 2 → ℝ := ![3/4,-3/4]
    LayerNorm.score 1 w y-LayerNorm.score 1 w 0-fderiv ℝ (LayerNorm.score 1 w) 0 y = -3/20 := by
  dsimp only
  rw [LayerNorm.score_fderiv one_pos]
  have scale : Real.sqrt (25/16:ℝ) = 5/4 :=
    (Real.sqrt_eq_iff_mul_self_eq_of_pos (by norm_num)).mpr (by norm_num)
  norm_num [LayerNorm.score, LayerNorm.cov, LayerNorm.center, average, Fin.sum_univ_two, scale]

-- One active hidden unit contributes 3 * (2 * 2) * (-5 * 2).
-- Negative preactivations in the remaining units contribute zero.
example :
    let s := binaryShape 1 2 1
    let θ : Weights s := fun p ↦ match p with
      | .up .. => 3
      | .down _ k _ => if k.2=0 then -5 else 0
      | _ => 0
    BranchSignal.mlpInputAdjoint θ 0 (fun j ↦ if j=0 then 2 else -1) (fun _ ↦ 2) (0,0) = -120 := by
  dsimp only [BranchSignal.mlpInputAdjoint,BranchSignal.downPull]
  have gate (j : Hidden (binaryShape 1 2 1)) :
      relu (if j=0 then (2:ℝ) else -1) = if j=0 then 2 else 0 := by
    by_cases h : j=0 <;> norm_num [h,relu]
  simp [gate,mul_ite,ite_mul,Fintype.sum_prod_type]
  set_option backward.isDefEq.respectTransparency false in
  norm_num [binaryShape,Fin.sum_univ_one,Fin.sum_univ_two]

-- Retain the first column and the second row. The remaining corner is
-- the (0,1) coordinate of the independent third matrix.
example (a b c : Fin 2 × Fin 2 → ℝ) :
    let U := GaussianMatrix.refreshObserved (Pi.single (0 : Fin 2) 1)
      (fun _ ↦ Pi.single (1 : Fin 2) 1) a b c
    U (0,0) = a (0,0) ∧ U (1,1) = b (1,1) ∧ U (0,1) = c (0,1) := by
  norm_num [GaussianMatrix.refreshObserved,GaussianMatrix.refreshRows,GaussianMatrix.refreshColumns,
    GaussianMatrix.refreshRow_single]

-- If the input update is parallel to the observed input, the extra
-- Gaussian draw contributes exactly zero at each hidden coordinate.
example (x : Fin 2 → ℝ) (a b c : Fin 3 × Fin 2 → ℝ) (Q : (Fin 3 → ℝ) → Fin 3 → ℝ) (j : Fin 3) :
    (∑ i, x i*GaussianMatrix.refreshObserved x Q a b c (j,i)) -
      (∑ i, x i*GaussianMatrix.refreshObserved x Q a b 0 (j,i)) = 0 := by
  rw [(GaussianMatrix.refreshObserved_products x Q a b c).1 j,
    (GaussianMatrix.refreshObserved_products x Q a b 0).1 j,sub_self]

-- Equal-magnitude entries attain the minimal relative fourth moment.
-- Concentrating the same signal on one of two entries violates that cap.
example : Transformer.BranchSignal.fourthControlled 1 ![(1:ℝ),-1] ∧
    ¬Transformer.BranchSignal.fourthControlled 1 ![(1:ℝ),0] := by
  norm_num [Transformer.BranchSignal.fourthControlled, meanSquare, 
    average, Fin.sum_univ_two]

-- Finite nonlinearity concerns the whole line, even when the remainder
-- at a particular step is small. An affine logit cannot pass this test.
example : ¬Transformer.BranchSignal.nonlinearLogitPath (fun a _ ↦ a) := by
  simp [Transformer.BranchSignal.nonlinearLogitPath,Transformer.tangent]

example : Transformer.BranchSignal.nonlinearLogitPath (fun a _ ↦ a^2) := by
  refine ⟨1,0,?_⟩
  simp [Transformer.tangent]

-- At the second token, unequal scores give the self key one quarter of the mass.
example : Transformer.attend 1 (![Real.log 3, 0] : Fin 2 → ℝ) ![0, 4] = 1 := by
  have both : Finset.univ.filter (· ≤ (1 : Fin 2)) = Finset.univ := by decide
  unfold Transformer.attend
  rw [both]
  norm_num [Fin.sum_univ_two, Real.exp_log]

-- Keep a strictly positive gap even when the predicted count is an integer.
example : Transformer.lowerCount 10 (1/2) = 4 ∧ Transformer.lowerCount 11 (1/2) = 4 := by
  norm_num [Transformer.lowerCount]
  exact (Nat.floor_eq_iff (by norm_num)).mpr (by norm_num)

example : Transformer.classOneShare (Transformer.countedLabels 10 4) = 2/5 := by
  rw [Transformer.counted_share 10 (by decide)]; norm_num

section
open Filter Transformer Transformer.FinalSignal Transformer.RepeatedTraining
open scoped NNReal Topology

-- The five variance rows recover the original laws, including arbitrary gain draws.
example (s : Shape) (r : Recipe) (v : ℝ≥0) (g : Measure ℝ) (p : Parameter s) :
    marginal r v g p = match p with
      | .embed .. | .readout .. => ProbabilityTheory.gaussianReal 0 v
      | .attn .. | .up .. | .down .. =>
        ProbabilityTheory.gaussianReal 0 (v / (widthRatio r s).toNNReal)
      | .gain .. => g
      | _ => Measure.dirac 0 := by
  have hidden : hiddenVariance r s v = v / (widthRatio r s).toNNReal := by
    apply NNReal.eq
    have w := widthRatio_pos r s
    rw [hiddenVariance, CompleteP.multiplier, NNReal.coe_mul, NNReal.coe_div,
      Real.coe_toNNReal _ (by positivity), Real.coe_toNNReal _ w.le, ← mul_div_assoc, mul_one]
  cases p with
  | gain site i => cases site <;> simp [marginal, CompleteP.multiplier, Measure.map_id']
  | _ => simp [marginal, hidden, CompleteP.multiplier]

example (x : ℝ) : FC.Activation.eval .relu x = max 0 x := max_comm _ _

end

-- Audit the whole branch on the same shape: the output includes the final
-- normalization and readout, and the first trained step includes pre-LN.
example (r : Recipe) : ∀ᵐ a : ℝ ∂volume, 0 < a →
    ∀ᵐ θ ∂standardLaw (binaryShape 2 1 3) r 1,
      let f := BranchSignal.copyStepLogits (B := 1) r θ (fun _ ↦ 1/2) 1 (fun _ ↦ 0)
        (.mlp 1) a 1 1 (1/2) (3/4)
      0 < rms (tangent f) ∧ 0 < rms (remainder f) / rms (tangent f) := by
  filter_upwards [BranchSignal.fixed_rate_group_remainders (h := 2) (d := 1) (L := 3) r 1 one_pos
    (fun _ ↦ 1/2) (i := (0,0)) (j := (1,0)) (by decide) (ε := 1) (finalε := 1)
    (β₁ := 1/2) (β₂ := 3/4) one_pos one_pos (by norm_num) (by norm_num)] with a valid
  exact fun ha ↦ (valid ha).mono fun θ all ↦ all 1 (.mlp 1)

-- One SGD step at width two, computed by hand. Units (1, 3) and (2, 4) give output 11 on
-- input 1. With target 0 and both rates 1/10 the weights become (-2.3, 1.9) and (-2.4, 1.8),
-- so the new output is -8.69. A wrong sign or a missing factor in `step` changes this number.
example : MuP.out ⟨1, 1, 1/10, 1/10⟩
    (MuP.step ⟨1, 1, 1/10, 1/10⟩ (1, 0) ![(1, 3), (2, 4)]) 1 = -869/100 := by
  simp [MuP.out, MuP.step_eq, Fin.sum_univ_two]
  norm_num

-- The maximal update table at width two with η = 1/2: output weights are halved at
-- initialization, the input rate is 1 and the output rate is 1/4. From the draw
-- (1, 2), (1, -2) the output is 0, and one step on the sample (1, 1) gives 5/2.
example : MuP.out (MuP.mup (1/2) 2) (MuP.train (MuP.mup (1/2) 2) (fun _ ↦ (1, 1)) 1
    (MuP.init (MuP.mup (1/2) 2) ![(1, 2), (1, -2)])) 1 = 5/2 := by
  simp [MuP.out, MuP.train, MuP.step_eq, MuP.init, MuP.mup, Fin.sum_univ_two]
  norm_num

-- The headline statement at η = 1 and target 1: the second step is not lazy.
example : ∃ c > (0 : ℝ), Filter.Tendsto (fun n ↦ (MuP.drawLaw n).real {z |
    |MuP.remainder (MuP.mup 1 n) (MuP.train (MuP.mup 1 n) (fun _ ↦ (1, 1)) 1 (MuP.init (MuP.mup 1 n) z))
        (MuP.train (MuP.mup 1 n) (fun _ ↦ (1, 1)) 2 (MuP.init (MuP.mup 1 n) z)) 1| <
      c * |MuP.tangent (MuP.mup 1 n) (MuP.train (MuP.mup 1 n) (fun _ ↦ (1, 1)) 1 (MuP.init (MuP.mup 1 n) z))
        (MuP.train (MuP.mup 1 n) (fun _ ↦ (1, 1)) 2 (MuP.init (MuP.mup 1 n) z)) 1|})
    Filter.atTop (nhds 0) :=
  MuP.mup_second_step_not_lazy 1 1 one_ne_zero one_ne_zero (by norm_num)

end JaxHPLean.Tests

