# Main theorems

The Lean names link to the files that contain the statements and proofs, and all names are in the namespace `JaxHPLean`. The theorems are in these groups:

- [Certificates](#certificates)
- [Dense networks of any depth](#dense-networks-of-any-depth)
- [One hidden identity layer](#one-hidden-identity-layer)
- [One hidden ReLU layer](#one-hidden-relu-layer)
- [Runge–Kutta methods](#rungekutta-methods)
- [Constrained layers](#constrained-layers)
- [The CompleteP transformer](#the-completep-transformer)
- [The residual-chain checker and Gaussian residual networks](#the-residual-chain-checker-and-gaussian-residual-networks)

A *desideratum* is a property that a parametrization should have, such as a stable initialization or feature learning. In Lean, a desideratum is a definition (`def … : Prop`), and a definition makes no claim. The theorems say which networks meet a desideratum and which networks do not. All desiderata are stated in [Desiderata.lean](../JaxHPLean/Desiderata.lean).

The definitions of the standard (SP), neural tangent (NTP) and maximal update (muP) recipes, and of the diagnostic level, follow Yang and Hu [[YH]](#references). The transformer desiderata follow Section 6 of Dey et al. [[D]](#references), and the Runge–Kutta methods follow Hairer, Nørsett and Wanner [[HNW]](#references).

Results marked † are also checked by the comparator. [Challenge.lean](../Audit/comparator/Challenge.lean) restates these results on Mathlib alone, and `lake comparator` checks that the library proves exactly these 19 statements. The open conjectures are listed in [the limitations page](limitations.md#open-conjectures).

## Certificates

`scaling-certify` writes one Lean theorem for each proved verdict about the declared `network`, `method`, `rate` and `sample`. The claim of each theorem is fixed by the constraint and by the polarity of the verdict, i.e. by whether the constraint holds or fails ([Jax/Certify.lean](../JaxHPLean/Jax/Certify.lean)). In the claims, `Dense` is short for `Desiderata.Dense`, and `training` stands for `network method rate sample`.

| Constraint | Claim if the constraint holds or fails | Proved for |
| --- | --- | --- |
| `standard`, `maximal_update`, `neural_tangent` | **Holds:** `matchesRecipe network r = true`, or `matchesRecipe (network.map (Recipe.layer r)) r = true ∧ Dense.TrainsAlike network (network.map (Recipe.layer r))` if the exponents become equal only after rescaling the weights. **Fails:** `equivalentRecipe network r = false`. | Every chain. A width factor `n^p` in the code counts towards one weight, and moving the factor across a hidden layer is not considered. |
| `stable_initialization` | **Holds:** `Dense.StableInit network`. **Fails:** the negation. | Every chain, in both directions. |
| `explosion` | **Holds:** `Dense.Explodes training`. **Fails:** `Dense.StaysBounded training ∧ ¬ Dense.Explodes training`. | The linear network\*. The constraint fails whenever the steps of the network stay bounded (muP, NTP and others). The constraint holds when the initial output grows, and for SP under SGD at a nonzero rate on a nonzero training input. |
| `feature_learning` | **Holds:** `Dense.FeaturesMove training`, or `Dense.ReluFeaturesMove training` for one ReLU layer. **Fails:** the negation, or `Dense.FeaturesFrozen training ∧ ¬ Dense.FeaturesMove training`. | The linear network\* with bounded steps. The features are frozen when two coefficients vanish (as for NTP), and otherwise the verdict is decided exactly from a rational limit (as for muP). Both verdicts (holds and fails) are also proved for one hidden ReLU layer under muP up to rescaling, with SGD, scalar input and output, and training input 1. For the ReLU layer, the features are the preactivations. |
| `residual_factor` | **Holds:** `Dense.ResidualFactor training κ` for the reported factor κ. **Fails:** `∀ κ : ℝ, ¬ Dense.ResidualFactor training κ`. | The constraint holds in the two zero-residual cases listed after this table. The constraint also holds for a linear network\* with bounded steps whose scalar form has `lrIn + lrOut + 2 * forward < 0`, including NTP and `slow_input`. Here `forward` and `lrOut` are the forward and rate exponents of the readout, and `lrIn` is twice the forward exponent of the input layer plus the rate exponent of the input layer (`ScalarSpec.ofChain`). The constraint fails for bounded steps with vanishing initial output when the limiting residuals after 0, 1 and 2 steps satisfy r₀r₂ ≠ r₁², as in the shipped muP examples. |
| `step_size_stability` | **Holds:** `Dense.StepSizeStable training`. **Fails:** the negation. | The constraint holds in the two zero-residual cases listed after this table, and when the computed factor is below one in absolute value. When the factor has absolute value one or more, failure is proved for a nonzero target, or for a nonzero input with initial output exponent zero. A proved failure of `residual_factor` also proves failure of step-size stability. |

\* The linear network is one hidden identity layer with scalar input and output, in any of the forms that rescaling the weights gives. The steps of the linear network stay bounded when neither the initial output nor any of the seven coefficients through which the width enters a step grows with the width. This condition is `ScalarSpec.boundedSteps` in [IR/ScalarModel.lean](../JaxHPLean/IR/ScalarModel.lean), and the theorems are in [MuP/LinearNetwork/BoundedSteps.lean](../JaxHPLean/MuP/LinearNetwork/BoundedSteps.lean).

Unless SGD is named, the results in the table hold for every explicit Runge–Kutta method. The SGD proofs also cover tableaus that reduce to Euler by two rules. Lean applies the two rules until neither rule changes the tableau, and proves that the rules do not change any trained weight. The two rules are:

- A stage is unused if the final weight of the stage is zero and no surviving later stage uses the stage. Lean removes each unused stage.
- A stage repeats an earlier stage if the row of the stage equals the row of the earlier stage followed by zeros. Lean adds the final weights of the two stages, adds their coefficients in each later row, and then drops the repeated stage.

In two cases, both a fixed residual factor and step-size stability are proved, because the factor zero describes the residual:

- On the scalar sample `(0, 0)`, every chain maps the input zero to zero at every width and step, so every factor is a fixed residual factor. The training properties are defined for one hidden layer ([Desiderata.lean](../JaxHPLean/Desiderata.lean), Part I). For a deeper chain, the result on `(0, 0)` holds for any weights and says nothing about the training of the chain.
- Take a linear network\* with bounded steps and vanishing initial output. If the first step fits the sample in the limit, then the limiting residual stays zero. For example, muP under SGD at rate `1/2` fits `(1, 1)` in one limiting step, although the features move.

The order of accuracy of a method on nonlinear problems is not proved. As a diagnostic, a report lists which classical order conditions a tableau meets.

## Dense networks of any depth

These results are about chains of every depth, with identity or ReLU activation.

| Lean name | Content |
| --- | --- |
| [`Desiderata.Dense.stable_init_iff`](../JaxHPLean/Desiderata.lean) † | A valid chain has a stable initialization exactly when the width exponents of the chain pass a finite test. A stable initialization means that, for every nonzero input, the expected mean square of every hidden layer is the same positive number at all widths, and the expected mean square of the output is bounded. |
| [`Desiderata.Dense.rescaled_trains_alike`](../JaxHPLean/Desiderata.lean) † | Two chains whose layers agree up to rescaling the weights compute the same values at every layer, after every number of steps and at every width. The values agree for every draw of the initial weights, and under every Runge–Kutta method, rate and data. The proof is based on [`FC.rescaling_invariance`](../JaxHPLean/Networks/DenseTraining.lean). |
| [`Desiderata.Dense.zero_sample`](../JaxHPLean/Desiderata.lean) | For every chain, method and rate, the output at input `0` stays `0` on the sample `(0, 0)`. Therefore every factor is a fixed residual factor, and the chain is step-size stable. For a chain deeper than one hidden layer, the theorem says nothing about training. |

## One hidden identity layer

These results are about one hidden identity layer with scalar input and output, trained on one repeated sample. Unless SGD is named, the results hold for every explicit Runge–Kutta method. A network "follows a recipe" if the width exponents of the network are those of the recipe up to rescaling the weights. "A scalar model with bounded steps" covers every choice of width exponents whose steps stay bounded, whether or not the exponents are those of a recipe. Whether a network follows a recipe, and whether the steps of a network stay bounded, are both decidable.

**The three recipes**

| Lean name | Content |
| --- | --- |
| [`Desiderata.Dense.mup_stays_bounded`](../JaxHPLean/Desiderata.lean) †, [`nt_stays_bounded`](../JaxHPLean/Desiderata.lean) † | Under maximal update and under neural tangent, the output stays bounded in probability, after any number of steps and at every input. |
| [`Desiderata.Dense.sp_explodes`](../JaxHPLean/Desiderata.lean) † | Under the standard recipe, training by SGD at a fixed nonzero rate, on a sample with nonzero input, explodes after one step. |
| [`Desiderata.Dense.mup_features_move_iff`](../JaxHPLean/Desiderata.lean) † | Under maximal update, at a rational rate η and sample `(x, y)`, the features move at the first step exactly when an explicit number is not zero. For SGD, the number is `(ηxy)²`. |
| [`Desiderata.Dense.nt_features_frozen`](../JaxHPLean/Desiderata.lean) † | Under neural tangent, the features are frozen. |
| [`Desiderata.Dense.nt_residual_factor`](../JaxHPLean/Desiderata.lean) † | Under neural tangent, on every sample, every step multiplies the residual by the stability polynomial of the method at `−2ηx²`. |
| [`Desiderata.Dense.nt_step_size_stable_iff`](../JaxHPLean/Desiderata.lean) † | Under neural tangent, on a sample other than `(0, 0)`, step-size stability holds exactly when the stability polynomial of the method at `−2ηx²` is below one in absolute value. |
| [`Desiderata.Dense.residual_factor_allows_features`](../JaxHPLean/Desiderata.lean) † | Under maximal update, SGD at rate `1/2` on `(1, 1)` has the fixed residual factor `0`, and yet the features move. Therefore a fixed residual factor describes how the residual on one sample evolves, and does not imply that training is lazy. |

**Every parametrization whose steps stay bounded**

| Lean name | Content |
| --- | --- |
| [`Desiderata.Dense.bounded_stays_bounded`](../JaxHPLean/Desiderata.lean) † | If the steps stay bounded, the output stays bounded. |
| [`Desiderata.Dense.bounded_features_frozen`](../JaxHPLean/Desiderata.lean) † | If the steps stay bounded and two of the coefficients do not survive as the width grows, the features are frozen. |
| [`Desiderata.Dense.bounded_features_move_iff`](../JaxHPLean/Desiderata.lean) † | If the initial output vanishes, then, at a rational rate and sample, the features move exactly when the rational limit of the first movement is not zero. |
| [`Desiderata.Dense.bounded_residual_factor`](../JaxHPLean/Desiderata.lean), [`bounded_step_size_stable`](../JaxHPLean/Desiderata.lean), [`bounded_step_size_stable_iff`](../JaxHPLean/Desiderata.lean) | If the two rate exponents plus twice the forward exponent are negative, every method has a fixed residual factor. The factor is the stability polynomial of the method at `−(k₂ + k₁)x²`, where k₁ and k₂ are the limiting coefficients. The network is step-size stable when the factor is below one in absolute value. For a nonzero target, or for a nonzero input with initial output exponent zero, the network is step-size stable only when the factor is below one in absolute value. |
| [`Desiderata.Dense.bounded_not_residual_factor`](../JaxHPLean/Desiderata.lean) † | If the initial output vanishes and the rational limits of the residual after 0, 1 and 2 steps satisfy r₀r₂ ≠ r₁², there is no fixed residual factor. |
| [`Desiderata.Dense.bounded_fit`](../JaxHPLean/Desiderata.lean) | If the initial output vanishes and the first limiting step fits the sample, then the factor `0` is a fixed residual factor and the network is step-size stable. |
| [`Desiderata.Dense.growing_output_explodes`](../JaxHPLean/Desiderata.lean) † | A scalar model whose initial output grows with the width explodes. |
| [`FC.bounded_output_limit`](../JaxHPLean/MuP/LinearNetwork/BoundedSteps.lean), [`FC.bounded_movement_limit`](../JaxHPLean/MuP/LinearNetwork/BoundedSteps.lean) | The output and the feature movement have exact limits, starting from the network's own initial output. |

**Under SGD, from the raw weights**

The model is the linear network `mult · x · ∑ uᵢ vᵢ` of width n, which is the motivating example of [YH]. The network is trained by SGD on the squared loss from a Gaussian draw, with the real derivative of the loss. Training closes exactly in three statistics of the weights ([`MuP.stats_step`](../JaxHPLean/MuP/LinearNetwork/Model.lean)). In other words, at every width, each step computes the three statistics from their previous values, without other information about the weights. As a result, every limit is proved in probability, as n grows at a fixed rate η.

| Lean name | Content |
| --- | --- |
| [`MuP.mup_stable_init`](../JaxHPLean/MuP/LinearNetwork/Theory.lean) | Under maximal update, the output tends to zero at initialization. |
| [`MuP.mup_training_limit`](../JaxHPLean/MuP/LinearNetwork/Theory.lean) | Under maximal update, the output after any number of steps converges to a deterministic limit. |
| [`MuP.mup_feature_movement`](../JaxHPLean/MuP/LinearNetwork/Theory.lean), [`MuP.mupMovement_zero`](../JaxHPLean/MuP/LinearNetwork/Theory.lean) | Under maximal update, the hidden features move by a fixed amount, which is `(ηxy)²` at the first step. |
| [`MuP.mup_not_lazy`](../JaxHPLean/MuP/LinearNetwork/Theory.lean), [`MuP.mup_second_step_not_lazy`](../JaxHPLean/MuP/LinearNetwork/Theory.lean) | Maximal update is not lazy. More precisely, at each step whose limiting Taylor remainder is not zero, the remainder stays above a fixed fraction of the linear part of that step. On the repeated sample `(1, y)` with `y ≠ 0`, the second step is not lazy, for every rate other than 0 and 1/2. The first step is linear in the limit, because the input and output weights are independent at initialization ([`MuP.mupRemainder_zero`](../JaxHPLean/MuP/LinearNetwork/Theory.lean)). |
| [`MuP.ntp_kernel_regime`](../JaxHPLean/MuP/LinearNetwork/Theory.lean) | Under neural tangent, the output follows kernel gradient descent with a fixed kernel. |
| [`MuP.ntp_features_frozen`](../JaxHPLean/MuP/LinearNetwork/Theory.lean), [`MuP.ntp_lazy`](../JaxHPLean/MuP/LinearNetwork/Theory.lean) | Under neural tangent, the hidden features do not move, and training is lazy at every step. |
| [`MuP.sp_unstable`](../JaxHPLean/MuP/LinearNetwork/Theory.lean) | Under the standard recipe, with a nonzero rate that does not depend on the width and a nonzero training input, the output at every nonzero input diverges after one step. |

The linear network is a toy model with one hidden layer, identity activation, and scalar input and output. The theorems about the linear network say nothing about the transformer.

## One hidden ReLU layer

These results are about a network that equals the ReLU network of one hidden layer under maximal update, up to rescaling the weights. The network is trained by SGD on the sample `(1, y)`.

| Lean name | Content |
| --- | --- |
| [`Desiderata.Dense.relu_pre_movement_limit`](../JaxHPLean/Desiderata.lean) | In the first step, the mean squared movement of the preactivations of the first layer converges in probability to `η²y²/2`. |
| [`Desiderata.Dense.relu_features_move_iff`](../JaxHPLean/Desiderata.lean) † | As a result, the preactivations move exactly when the rate and the target are not zero. |

## Runge–Kutta methods

| Lean name | Content |
| --- | --- |
| [`RungeKutta.step_map`](../JaxHPLean/Optimizers/RungeKutta.lean), [`RungeKutta.run_map`](../JaxHPLean/Optimizers/RungeKutta.lean) | A linear map that carries one field to another carries every step, and every iterate, of every explicit method. |
| [`RungeKutta.step_eigen`](../JaxHPLean/Optimizers/RungeKutta.lean), [`euler_stability`](../JaxHPLean/Optimizers/RungeKutta.lean), [`heun_stability`](../JaxHPLean/Optimizers/RungeKutta.lean), [`rk4_stability`](../JaxHPLean/Optimizers/RungeKutta.lean) | On a linear field, a step multiplies the error by a polynomial in the step size, which is called the stability polynomial of the method. |
| [`RungeKutta.euler_stable_iff`](../JaxHPLean/Optimizers/RungeKutta.lean) †, [`heun_stable_iff`](../JaxHPLean/Optimizers/RungeKutta.lean) †, [`rk4_stable_iff`](../JaxHPLean/Optimizers/RungeKutta.lean) † | Let x be the rate times the curvature. The exact stable range is `0 < x < 2` for SGD and for Heun, and `0 < x < 2.785…` for RK4, where 2.785… is the real root of `x³ − 4x² + 12x = 24`. |
| [`MuP.stats_rkTrain`](../JaxHPLean/MuP/LinearNetwork/RungeKutta.lean) | Training the linear network with any explicit method closes in three statistics, at every width. |
| [`MuP.mup_rk_training_limit`](../JaxHPLean/MuP/LinearNetwork/RungeKutta.lean) | Under maximal update, the output after any number of steps has a deterministic limit. |
| [`MuP.ntp_rk_kernel_regime`](../JaxHPLean/MuP/LinearNetwork/RungeKutta.lean), [`MuP.ntp_rk_residual`](../JaxHPLean/MuP/LinearNetwork/RungeKutta.lean) | Under neural tangent, each step multiplies the residual by the stability polynomial at `−2ηx²`, in probability. |
| [`MuP.mup_rk_feature_movement`](../JaxHPLean/MuP/LinearNetwork/RungeKutta.lean), [`MuP.ntp_rk_features_frozen`](../JaxHPLean/MuP/LinearNetwork/RungeKutta.lean) | Feature movement has a deterministic limit at every step under maximal update, and is zero under neural tangent. |

## Constrained layers

Many symmetric and equivariant layers write their weights as `w = A θ`, i.e. as a fixed linear map `A` applied to fewer free parameters `θ`. For example, tied, projected, steerable and irrep layers have the form `w = A θ`. Below, `M` is the matrix of learning rates of `θ`, and `B` is the transpose of `A`. These results hold for every explicit Runge–Kutta method, and none of them is about a limit in width.

| Lean name | Content |
| --- | --- |
| [`Desiderata.Constrained.linear_map_carries_training`](../JaxHPLean/Desiderata.lean) | If a linear map carries each field to another field, the linear map carries every iterate. The results on constrained, gradient and tied training below are proved from `linear_map_carries_training`. |
| [`Desiderata.Constrained.constrained_training`](../JaxHPLean/Desiderata.lean) | Training `θ` with the field `−M B g(Aθ)` moves the weights exactly as training free weights with `−A M B g(w)`, for any backward pass `g`. The theorem assumes neither smoothness nor symmetry of the loss. |
| [`Desiderata.Constrained.constrained_training_factors`](../JaxHPLean/Desiderata.lean) | The same correspondence between constrained and free training holds for any field that depends on `θ` only through `Aθ`, such as sign descent. |
| [`Desiderata.Constrained.gradient_constrained`](../JaxHPLean/Desiderata.lean) | If the loss is differentiable at every `Aθ`, then with the true gradient the weights move as in preconditioned training with `A diag(η) Aᵀ`. |
| [`Desiderata.Constrained.implementations_same_law`](../JaxHPLean/Desiderata.lean) | If the maps are measurable, two implementations with the same preconditioner and the same initial law give the same law of the weights after every step. |
| [`Desiderata.Constrained.preconditioner_necessary`](../JaxHPLean/Desiderata.lean), [`preconditioner_necessary_of`](../JaxHPLean/Desiderata.lean) | Take SGD, or any method with one final weight per stage whose final weights do not sum to zero. If two implementations start from the same weights and agree after one step for every constant backward pass, then their preconditioners are equal. Whether equal laws alone force equal preconditioners is not proved. |
| [`Desiderata.Constrained.tied_trains_as_untied`](../JaxHPLean/Desiderata.lean), [`tied_needs_invariance`](../JaxHPLean/Desiderata.lean) | If the loss is invariant and differentiable at tied weights, then weights tied along the orbits of a group train as untied weights, with each rate multiplied by the orbit size. Without the invariance of the loss, this statement fails. |
| [`Desiderata.Constrained.parameter_linear_sum_sq`](../JaxHPLean/Desiderata.lean) | For `z = ∑ₐ θₐ Φₐ` with independent centred Gaussian parameters of variance `v/m`, the expected squared norm of `z` is `v/m` times `∑ₐ ‖Φₐ‖²`. |
| [`Desiderata.Constrained.no_common_rate`](../JaxHPLean/Desiderata.lean) | The theorem is a statement of arithmetic. Take two layers, and suppose that the ratio of their numbers of parameters per output tends to infinity. Suppose also that the first Adam step of each layer moves the output of the layer by the rate, times the root of the number of parameters per output of the layer, times a bounded mean feature size. Then no common rate keeps both moves between two fixed positive bounds. Whether tensor-product and linear layers meet these hypotheses is not proved. |

## The CompleteP transformer

The model is a pre-LN causal transformer with squared ReLU and the CompleteP factors of Table 1 of [D] at α = 1. The transformer is trained by AdamW on cross-entropy from one Gaussian draw of all weights, with the true gradient and the true AdamW step. Width and depth grow together. Most training theorems cover the first step on one token, with a binary vocabulary, target class 0 and zero weight decay.

**Proved**

| Lean name | Content |
| --- | --- |
| [`Desiderata.CompleteP.adamw_reparametrization`](../JaxHPLean/Desiderata.lean) | AdamW is invariant under a positive rescaling of each coordinate, so the encoding of Table 1 does not change the weights that the network uses. |
| [`Desiderata.CompleteP.key_bias_never_moves`](../JaxHPLean/Desiderata.lean) | The biases of the key projections never change during training, so a statement that requires every tensor to move cannot be true. |
| [`Desiderata.CompleteP.desideratum1`](../JaxHPLean/Desiderata.lean), [`stable_initialization`](../JaxHPLean/Desiderata.lean), [`stable_initialization_bound`](../JaxHPLean/Desiderata.lean) | Desideratum 1 (stable initialization) holds for the whole transformer. The probability of failure tends to zero as width and depth grow, and there is an explicit bound at finite size. |
| [`Desiderata.CompleteP.desideratum2_upper`](../JaxHPLean/Desiderata.lean), [`attention_update_upper`](../JaxHPLean/Desiderata.lean) | The upper half of Desideratum 2 holds for attention at every training time. Outside an event of probability at most `4 (5/8)^N`, the stream after the attention branch moves by at most an explicit cap divided by the depth ratio. The cap grows with the sum of the absolute rates so far. |
| [`Desiderata.CompleteP.mlp_bias_update_upper`](../JaxHPLean/Desiderata.lean), [`mlp_update_upper`](../JaxHPLean/Desiderata.lean) | Upper bounds for the output biases of an MLP at every step, and for a whole MLP at the first step. |
| [`Desiderata.CompleteP.desideratum2_attention`](../JaxHPLean/Desiderata.lean), [`desideratum2_mlp`](../JaxHPLean/Desiderata.lean) | The two-sided Desideratum 2 holds at the first step on one token. With probability tending to one, a fixed fraction of the channels after one attention branch, or after one MLP, moves by between `η lo/d` and `η hi/d`. |
| [`Desiderata.CompleteP.attention_update_all_layers`](../JaxHPLean/Desiderata.lean), [`mlp_update_all_layers`](../JaxHPLean/Desiderata.lean) | At the first step on one token, with probability tending to one, the two-sided bound on the movement after one attention branch or one MLP holds for almost all layers of one draw. |
| [`Desiderata.CompleteP.bilinear_at_one`](../JaxHPLean/Desiderata.lean), [`bilinear_below_one`](../JaxHPLean/Desiderata.lean) | These theorems are about Desideratum 3 in the bilinear argument that [D] itself uses (Eq. 5 and 6). The scalar block is not lazy at α = 1, and is lazy for α < 1. |
| [`Desiderata.CompleteP.nonlinear_at_finite_size`](../JaxHPLean/Desiderata.lean) | For almost every positive rate fixed before the draw, every whole branch is almost surely nonlinear at the logits at each finite size. However, the ratio of the remainder to the tangent may tend to zero as the shape grows. |
| [`Desiderata.CompleteP.final_mlp_remainder_upper`](../JaxHPLean/Desiderata.lean), [`final_mlp_lazy_at_vanishing_rate`](../JaxHPLean/Desiderata.lean), [`final_mlp_remainder_is_local`](../JaxHPLean/Desiderata.lean) | For the last MLP at the logits, these theorems give an upper bound on the remainder, laziness when the rate tends to zero, and the reduction of the open lower bound to a projected error. |

**Proved under a condition on the draw**

| Lean name | Content |
| --- | --- |
| [`Desiderata.CompleteP.weights_remainder_lower`](../JaxHPLean/Desiderata.lean) | Desideratum 3 for the two matrices and two biases of the last MLP, with the input LayerNorm of the MLP held fixed, at a fixed rate. More precisely, the probability tends to zero that a draw has active hidden units and yet has a remainder below `cη³` or a tangent above `Kη`. Here the remainder and the tangent are measured on the output of the branch before the factor `1/d`, not on the logits. Whether hidden units are active on typical draws is not proved, so if draws with active hidden units become rare, the theorem says nothing. The bound also needs the loss gradient and the branch output to be nearly orthogonal, and [`Transformer.BranchSignal.decoupled_law`](../JaxHPLean/CompleteP/Weights/WeightTypical.lean) proves that this condition is typical. |

**Refuted**

| Lean name | Content |
| --- | --- |
| [`Desiderata.CompleteP.desideratum2_printed_fails`](../JaxHPLean/Desiderata.lean), [`printed_squared_scale_fails`](../JaxHPLean/Desiderata.lean) | The squared scale of Desideratum 2 as printed, of order 1/L, cannot hold for attention. More precisely, at a bounded training budget, L times the mean squared movement tends to zero in probability. The mean squared movement is at most of order 1/L², which agrees with Eq. 6 of [D], where each coordinate moves by order 1/L. |
| [`Desiderata.CompleteP.desideratum3_fails_for_biases`](../JaxHPLean/Desiderata.lean), [`bias_subset_is_lazy`](../JaxHPLean/Desiderata.lean) | Desideratum 3 for "any subset" of the parameters fails, because the output biases of the last MLP are lazy. However, the laziness of the output biases does not refute Desideratum 3 for whole branches. |
| [`Desiderata.CompleteP.matched_labels_are_lazy`](../JaxHPLean/Desiderata.lean) | Labels close to the initial prediction make every branch lazy, so Desideratum 3 needs a hypothesis on the data. |

**Open.** Two statements are open, namely Desideratum 3 for the last whole MLP at the logits, and the claim that hidden units are active on typical draws. Both statements are theorems proved by `sorry` in [Conjectures.lean](../Conjectures.lean) (see [open conjectures](limitations.md#open-conjectures)).

## The residual-chain checker and Gaussian residual networks

| Lean name | Content |
| --- | --- |
| [`checker_sound`](../JaxHPLean/Checker/Soundness.lean) | If `scaling-check` accepts a chain of residual nodes and the caller proves the moment contract of each node on the stream that reaches the node, the expected mean square grows by at most the reported factor. Acceptance alone proves nothing about a branch. |
| [`GaussianNetwork.network_meanSquare`](../JaxHPLean/Networks/GaussianNetwork.lean) | For a Gaussian residual network of any stream and bottleneck widths, the expected mean square after L blocks of branch scale `a` is `q₀ (1 + a² u v / 2)^L`. |
| [`GaussianNetwork.network_meanSquare_limit`](../JaxHPLean/Networks/Depth.lean), [`GaussianNetwork.skip_limit`](../JaxHPLean/Networks/Depth.lean) | If `L a²` tends to `s`, the expected mean square tends to `exp(s u v / 2)` times the expected mean square of the input. At the CompleteP scale `a = 1/L`, the network tends to its skip connections in mean square. |

## References

- [YH] G. Yang, E. J. Hu, *Tensor Programs IV: Feature Learning in Infinite-Width Neural Networks*, Proceedings of the 38th International Conference on Machine Learning, PMLR 139 (2021), 11727–11737, [arXiv:2011.14522](https://arxiv.org/abs/2011.14522).
- [D] N. Dey, B. C. Zhang, L. Noci, M. Li, B. Bordelon, S. Bergsma, C. Pehlevan, B. Hanin, J. Hestness, *Don't be lazy: CompleteP enables compute-efficient deep transformers*, [arXiv:2505.01618](https://arxiv.org/abs/2505.01618).
- [HNW] E. Hairer, S. P. Nørsett, G. Wanner, *Solving Ordinary Differential Equations I: Nonstiff Problems*, 2nd edition, Springer Series in Computational Mathematics 8, Springer, 1993.

Section, table and equation numbers are those of arXiv:2011.14522v3 and arXiv:2505.01618v4.
