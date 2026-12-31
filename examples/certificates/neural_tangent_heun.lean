module

public import JaxHPLean.Jax

-- Certificate of a declared setup. Written by scaling-certify from a JSON manifest.
-- Real-arithmetic model. JAX lowering and PRNG realization are trusted boundaries.
@[expose] public noncomputable section
namespace Generated
open JaxHPLean JaxHPLean.FC JaxHPLean.RungeKutta JaxHPLean.Desiderata

def network : Network := [⟨(.fixed 1), .width, .identity, (0), (0), (0)⟩,
  ⟨.width, (.fixed 1), .identity, (-1), (0), (0)⟩]
def method : Tableau := ⟨[[], [1]], [1/2, 1/2]⟩
def rate : ℚ := 7/5
theorem shape_checked : valid network = true := by decide +kernel
theorem initialization_checked : ∀ (n : Nat), n ≠ 0 → ∀ x : Nat → ℝ,
    HasMean (runLaw n network (MeasureTheory.Measure.dirac x))
      (vectorMeanSquare ((outputDim (Dim.fixed 1) network).size n))
      (meanSquareConstant network * scale (totalMeanSquareExponent network) n *
        vectorMeanSquare ((Dim.fixed 1).size n) x) :=
  fun n hn ↦ chain_initialization_fixed network _ (valid_chain shape_checked rfl).1 n hn
    ((valid_chain shape_checked rfl).2 n hn)
/-- The running mean-square exponents at initialization. -/
theorem mean_square_checked : initMeanSquareExponents network = [0, 0] :=
  by decide +kernel
theorem exponent_checked : totalMeanSquareExponent network = (0) :=
  by decide +kernel
def input : ℚ := 9/10
def target : ℚ := 7/10
def sample : ℝ × ℝ := (input, target)
theorem follows_checked : Dense.Follows network .neuralTangent := by decide +kernel
def spec : ScalarSpec := ⟨(-1), (0), (0), (0)⟩
theorem scalar_checked : Dense.IsScalar network spec :=
  follows_checked.isScalar_of_network (by decide +kernel)
def residualFactor : ℚ := 162989/125000
theorem residualFactor_checked :
    method.stability (-(((spec.limitCoef rate).k₂ + (spec.limitCoef rate).k₁) *
      sample.1 ^ 2)) = residualFactor :=
  residualFactor_cast spec method rate input residualFactor (by decide +kernel)
theorem standard_fails :
    equivalentRecipe network .standard = false :=
  by decide +kernel
theorem maximal_update_fails :
    equivalentRecipe network .maximalUpdate = false :=
  by decide +kernel
theorem neural_tangent_holds :
    matchesRecipe network .neuralTangent = true :=
  by decide +kernel
theorem stable_initialization_holds :
    Dense.StableInit network :=
  (Dense.stable_init_iff shape_checked).mpr (by decide +kernel)
theorem explosion_fails :
    Dense.StaysBounded network method rate sample ∧
      ¬ Dense.Explodes network method rate sample :=
  ⟨Dense.bounded_stays_bounded scalar_checked (by decide +kernel) _ _ _,
    (Dense.bounded_stays_bounded scalar_checked (by decide +kernel) _ _ _).not_explodes⟩
theorem feature_learning_fails :
    Dense.FeaturesFrozen network method rate sample ∧
      ¬ Dense.FeaturesMove network method rate sample :=
  ⟨Dense.bounded_features_frozen scalar_checked (by decide +kernel) (by decide +kernel) _ _ _,
    (Dense.bounded_features_frozen scalar_checked (by decide +kernel) (by decide +kernel) _ _ _).not_move⟩
theorem residual_factor_holds :
    Dense.ResidualFactor network method rate sample residualFactor :=
  by rw [← residualFactor_checked]
     exact Dense.bounded_residual_factor scalar_checked (by decide +kernel) (by decide +kernel)
       method rate sample
theorem step_size_stability_fails :
    ¬ Dense.StepSizeStable network method rate sample :=
  by rw [Dense.bounded_step_size_stable_iff scalar_checked (by decide +kernel) (by decide +kernel)
       method rate sample, residualFactor_checked, not_lt]
     · exact_mod_cast (show 1 ≤ |residualFactor| by decide +kernel)
     · change (target : ℝ) ≠ 0 ∨ spec.outputExponent = 0 ∧ (input : ℝ) ≠ 0
       simp only [ne_eq, Rat.cast_eq_zero]
       decide +kernel
end Generated

#print axioms Generated.network
#print axioms Generated.method
#print axioms Generated.rate
#print axioms Generated.shape_checked
#print axioms Generated.initialization_checked
#print axioms Generated.mean_square_checked
#print axioms Generated.exponent_checked
#print axioms Generated.input
#print axioms Generated.target
#print axioms Generated.sample
#print axioms Generated.follows_checked
#print axioms Generated.spec
#print axioms Generated.scalar_checked
#print axioms Generated.residualFactor
#print axioms Generated.residualFactor_checked
#print axioms Generated.standard_fails
#print axioms Generated.maximal_update_fails
#print axioms Generated.neural_tangent_holds
#print axioms Generated.stable_initialization_holds
#print axioms Generated.explosion_fails
#print axioms Generated.feature_learning_fails
#print axioms Generated.residual_factor_holds
#print axioms Generated.step_size_stability_fails
