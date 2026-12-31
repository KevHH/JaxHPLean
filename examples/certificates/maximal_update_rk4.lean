module

public import JaxHPLean.Jax

-- Certificate of a declared setup. Written by scaling-certify from a JSON manifest.
-- Real-arithmetic model. JAX lowering and PRNG realization are trusted boundaries.
@[expose] public noncomputable section
namespace Generated
open JaxHPLean JaxHPLean.FC JaxHPLean.RungeKutta JaxHPLean.Desiderata

def network : Network := [⟨(.fixed 1), .width, .identity, (0), (0), (2)⟩,
  ⟨.width, (.fixed 1), .identity, (0), (-2), (-2)⟩]
def method : Tableau := ⟨[[], [1/2], [0, 1/2], [0, 0, 1]], [1/6, 1/3, 1/3, 1/6]⟩
def rate : ℚ := 1/10
theorem shape_checked : valid network = true := by decide +kernel
theorem initialization_checked : ∀ (n : Nat), n ≠ 0 → ∀ x : Nat → ℝ,
    HasMean (runLaw n network (MeasureTheory.Measure.dirac x))
      (vectorMeanSquare ((outputDim (Dim.fixed 1) network).size n))
      (meanSquareConstant network * scale (totalMeanSquareExponent network) n *
        vectorMeanSquare ((Dim.fixed 1).size n) x) :=
  fun n hn ↦ chain_initialization_fixed network _ (valid_chain shape_checked rfl).1 n hn
    ((valid_chain shape_checked rfl).2 n hn)
/-- The running mean-square exponents at initialization. -/
theorem mean_square_checked : initMeanSquareExponents network = [0, -2] :=
  by decide +kernel
theorem exponent_checked : totalMeanSquareExponent network = (-2) :=
  by decide +kernel
def input : ℚ := 9/10
def target : ℚ := 7/10
def sample : ℝ × ℝ := (input, target)
theorem follows_checked : Dense.Follows network .maximalUpdate := by decide +kernel
def spec : ScalarSpec := ⟨(0), (-2), (2), (-2)⟩
theorem scalar_checked : Dense.IsScalar network spec :=
  follows_checked.isScalar_of_network (by decide +kernel)
theorem standard_fails :
    equivalentRecipe network .standard = false :=
  by decide +kernel
theorem maximal_update_holds :
    matchesRecipe network .maximalUpdate = true :=
  by decide +kernel
theorem neural_tangent_fails :
    equivalentRecipe network .neuralTangent = false :=
  by decide +kernel
theorem stable_initialization_holds :
    Dense.StableInit network :=
  (Dense.stable_init_iff shape_checked).mpr (by decide +kernel)
theorem explosion_fails :
    Dense.StaysBounded network method rate sample ∧
      ¬ Dense.Explodes network method rate sample :=
  ⟨Dense.bounded_stays_bounded scalar_checked (by decide +kernel) _ _ _,
    (Dense.bounded_stays_bounded scalar_checked (by decide +kernel) _ _ _).not_explodes⟩
theorem feature_learning_holds :
    Dense.FeaturesMove network method rate sample :=
  (Dense.bounded_features_move_iff scalar_checked (by decide +kernel) (by decide +kernel)
    method rate input target).mpr
    (by decide +kernel)
theorem residual_factor_fails :
    ∀ κ : ℝ, ¬ Dense.ResidualFactor network method rate sample κ :=
  Dense.bounded_not_residual_factor scalar_checked (by decide +kernel) (by decide +kernel) method rate
    input target (by decide +kernel)
theorem step_size_stability_fails :
    ¬ Dense.StepSizeStable network method rate sample :=
  fun h ↦ Exists.elim h fun κ hk ↦ residual_factor_fails κ hk.2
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
#print axioms Generated.standard_fails
#print axioms Generated.maximal_update_holds
#print axioms Generated.neural_tangent_fails
#print axioms Generated.stable_initialization_holds
#print axioms Generated.explosion_fails
#print axioms Generated.feature_learning_holds
#print axioms Generated.residual_factor_fails
#print axioms Generated.step_size_stability_fails
