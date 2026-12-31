module

public import JaxHPLean.Jax

-- Certificate of a declared setup. Written by scaling-certify from a JSON manifest.
-- Real-arithmetic model. JAX lowering and PRNG realization are trusted boundaries.
@[expose] public noncomputable section
namespace Generated
open JaxHPLean JaxHPLean.FC JaxHPLean.RungeKutta JaxHPLean.Desiderata

def network : Network := [⟨(.fixed 3), .width, .relu, (1), (-1), (0)⟩,
  ⟨.width, .width, .relu, (0), (-1), (0)⟩,
  ⟨.width, (.fixed 2), .identity, (-1), (-1), (0)⟩]
def method : Tableau := ⟨[[]], [1]⟩
def rate : ℚ := 1/10
theorem shape_checked : valid network = true := by decide +kernel
theorem initialization_checked : ∀ (n : Nat), n ≠ 0 → ∀ x : Nat → ℝ,
    HasMean (runLaw n network (MeasureTheory.Measure.dirac x))
      (vectorMeanSquare ((outputDim (Dim.fixed 3) network).size n))
      (meanSquareConstant network * scale (totalMeanSquareExponent network) n *
        vectorMeanSquare ((Dim.fixed 3).size n) x) :=
  fun n hn ↦ chain_initialization_fixed network _ (valid_chain shape_checked rfl).1 n hn
    ((valid_chain shape_checked rfl).2 n hn)
/-- The running mean-square exponents at initialization. -/
theorem mean_square_checked : initMeanSquareExponents network = [0, 0, -2] :=
  by decide +kernel
theorem exponent_checked : totalMeanSquareExponent network = (-2) :=
  by decide +kernel
def input : List ℚ := [1, -1/2, 0]
def target : List ℚ := [1, 0]
theorem standard_fails :
    equivalentRecipe network .standard = false :=
  by decide +kernel
theorem maximal_update_holds :
    matchesRecipe (network.map (Recipe.layer .maximalUpdate)) .maximalUpdate = true ∧
      Dense.TrainsAlike network (network.map (Recipe.layer .maximalUpdate)) :=
  ⟨by decide +kernel, Dense.rescaled_trains_alike (by decide +kernel)⟩
theorem neural_tangent_fails :
    equivalentRecipe network .neuralTangent = false :=
  by decide +kernel
theorem stable_initialization_holds :
    Dense.StableInit network :=
  (Dense.stable_init_iff shape_checked).mpr (by decide +kernel)
-- NOT PROVED (diagnostic): explosion
-- NOT PROVED (diagnostic): feature_learning
-- NOT PROVED (diagnostic): residual_factor
-- NOT PROVED (unknown): step_size_stability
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
#print axioms Generated.standard_fails
#print axioms Generated.maximal_update_holds
#print axioms Generated.neural_tangent_fails
#print axioms Generated.stable_initialization_holds
