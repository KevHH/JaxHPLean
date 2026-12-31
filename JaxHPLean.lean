/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

-- The core library, grouped by folder. After the entry points, the folders are listed
-- bottom-up: a folder uses only folders listed before it. Namespaces do not follow the
-- folders: a declaration keeps the short name it had before the files were sorted.

-- Entry points. Desiderata: every desideratum as a definition, the assumptions, and what is
-- proved, refuted or open. Start here. DesiderataExamples meets the premises of the
-- constrained-layer desiderata on concrete layers. Blueprint holds the blueprint tags, and Jax
-- is what the generated certificates import.
public import JaxHPLean.Desiderata
public import JaxHPLean.DesiderataExamples
public import JaxHPLean.Blueprint
public import JaxHPLean.Jax

-- IR: core Lean only (no mathlib, no LeanArchitect). The network and optimizer descriptions
-- that scaling-certify and the certificates evaluate. Imports only Lean and IR/.
public import JaxHPLean.IR.DenseSyntax
public import JaxHPLean.IR.RungeKuttaSyntax
public import JaxHPLean.IR.DenseExponents
public import JaxHPLean.IR.Setup
public import JaxHPLean.IR.FirstMovement
public import JaxHPLean.IR.ScalarModel

-- Foundations: mathematics about no particular network: vectors, averages, moments, Gaussian
-- facts and laws, the sampling error of an empirical mean, resampling a Gaussian matrix given an
-- observation, events too rare to cover a sample space. Imports only mathlib and Foundations/.
public import JaxHPLean.Foundations.Vectors
public import JaxHPLean.Foundations.Averages
public import JaxHPLean.Foundations.Moments
public import JaxHPLean.Foundations.Gaussian
public import JaxHPLean.Foundations.GaussianSums
public import JaxHPLean.Foundations.AnalyticRates
public import JaxHPLean.Foundations.GaussianLaws
public import JaxHPLean.Foundations.SampleMean
public import JaxHPLean.Foundations.GaussianObservation
public import JaxHPLean.Foundations.Events

-- Optimizers: optimizer steps on an abstract parameter space, and training through a linear
-- constraint on the parameters; no network.
public import JaxHPLean.Optimizers.AdamW
public import JaxHPLean.Optimizers.AdamBounds
public import JaxHPLean.Optimizers.RungeKutta
public import JaxHPLean.Optimizers.Constrained

-- Networks: network families other than the transformer, with their theorems: dense chains,
-- the Gaussian residual network and its depth limits, layers linear in their parameters.
public import JaxHPLean.Networks.Dense
public import JaxHPLean.Networks.DenseInitialization
public import JaxHPLean.Networks.DenseStability
public import JaxHPLean.Networks.DenseTraining
public import JaxHPLean.Networks.GaussianNetwork
public import JaxHPLean.Networks.Depth
public import JaxHPLean.Networks.ConstrainedTraining

-- Checker: the residual-chain moment checker. Syntax and Fixtures are core Lean; its closed
-- examples are in Checker/Examples.
public import JaxHPLean.Checker.Syntax
public import JaxHPLean.Checker.Soundness
public import JaxHPLean.Checker.Fixtures
public import JaxHPLean.Checker.Examples.ResidualChains
public import JaxHPLean.Checker.Examples.GaussianBlock

-- Jax: core Lean only. The JSON manifest of a declared setup, the verdicts on it and their
-- certificate. Imports only Lean, IR/ and Jax/.
public import JaxHPLean.Jax.Manifest
public import JaxHPLean.Jax.Verdict
public import JaxHPLean.Jax.Certificate

-- MuP/LinearNetwork: maximal update parametrization on the one-hidden-layer linear network
-- (SP, NTP and muP; SGD and Runge-Kutta), and its bridge to the dense IR. Start with
-- MuP/LinearNetwork/Theory.lean.
public import JaxHPLean.MuP.LinearNetwork.Model
public import JaxHPLean.MuP.LinearNetwork.Limit
public import JaxHPLean.MuP.LinearNetwork.Theory
public import JaxHPLean.MuP.LinearNetwork.RungeKutta
public import JaxHPLean.MuP.LinearNetwork.Irreps
public import JaxHPLean.MuP.LinearNetwork.DenseBridge
public import JaxHPLean.MuP.LinearNetwork.Constraints
public import JaxHPLean.MuP.LinearNetwork.BoundedSteps

-- MuP/ScalarReLU: one hidden ReLU layer at the first step. May also use MuP/LinearNetwork/.
public import JaxHPLean.MuP.ScalarReLU.Moments
public import JaxHPLean.MuP.ScalarReLU.FirstStep

-- CompleteP: the transformer under AdamW. Part II of Desiderata.lean states its headline
-- results. The CompleteP folders below use Foundations/ and Optimizers/, but not Networks/,
-- Checker/ or MuP/.

-- CompleteP/Model: the recipe, the transformer, its loss, AdamW step and initialization law,
-- and the binary task, with exact deterministic facts about them.
public import JaxHPLean.CompleteP.Model.Recipe
public import JaxHPLean.CompleteP.Model.Transformer
public import JaxHPLean.CompleteP.Model.TransformerCalculus
public import JaxHPLean.CompleteP.Model.GroupResponse
public import JaxHPLean.CompleteP.Model.LayerNorm
public import JaxHPLean.CompleteP.Model.TrainingLaw
public import JaxHPLean.CompleteP.Model.InitializationLaw
public import JaxHPLean.CompleteP.Model.GroupDescent
public import JaxHPLean.CompleteP.Model.RepeatedTraining
public import JaxHPLean.CompleteP.Model.AttentionInvariance
public import JaxHPLean.CompleteP.Model.BinaryHead

-- CompleteP/Examples: the scalar bilinear block of the paper's own argument.
public import JaxHPLean.CompleteP.Examples.BilinearBlock

-- CompleteP/Initialization: the transformer at its initialization law: branch moments, the
-- stream stack, and Desideratum 1, stable initialization.
public import JaxHPLean.CompleteP.Initialization.EmbeddingMeanSquare
public import JaxHPLean.CompleteP.Initialization.TransformerInit
public import JaxHPLean.CompleteP.Initialization.TransformerStack
public import JaxHPLean.CompleteP.Initialization.TransformerStability

-- CompleteP/Probability: Gaussian-matrix, operator-norm and sampling estimates for the first-step
-- arguments, in Model's vocabulary.
public import JaxHPLean.CompleteP.Probability.GaussianMatrix
public import JaxHPLean.CompleteP.Probability.MatrixBounds
public import JaxHPLean.CompleteP.Probability.GaussianOperator
public import JaxHPLean.CompleteP.Probability.GaussianSubspaces
public import JaxHPLean.CompleteP.Probability.GaussianGateSpan
public import JaxHPLean.CompleteP.Probability.GaussianGateTransfer
public import JaxHPLean.CompleteP.Probability.GroupCoverage
public import JaxHPLean.CompleteP.Probability.ReadoutFrequency
public import JaxHPLean.CompleteP.Probability.CoordinateMass

-- CompleteP/Signal: the branch-generic first step: how a change in any one branch reaches the
-- stream, features, logits and loss; the final-layer reference signal; one-step bounds.
public import JaxHPLean.CompleteP.Signal.StepBounds
public import JaxHPLean.CompleteP.Signal.BranchSignal
public import JaxHPLean.CompleteP.Signal.BranchTangent
public import JaxHPLean.CompleteP.Signal.TangentStack
public import JaxHPLean.CompleteP.Signal.InteriorJacobian
public import JaxHPLean.CompleteP.Signal.Incoming
public import JaxHPLean.CompleteP.Signal.LocalSensitivity
public import JaxHPLean.CompleteP.Signal.BranchReadout
public import JaxHPLean.CompleteP.Signal.FeatureJacobian
public import JaxHPLean.CompleteP.Signal.ReadoutProjection
public import JaxHPLean.CompleteP.Signal.BiasGradient
public import JaxHPLean.CompleteP.Signal.FinalSignal
public import JaxHPLean.CompleteP.Signal.FinalUpdate
public import JaxHPLean.CompleteP.Signal.InteriorTraining
public import JaxHPLean.CompleteP.Signal.DirectionalGradient
public import JaxHPLean.CompleteP.Signal.FinalResponse
public import JaxHPLean.CompleteP.Signal.LocalTraining
public import JaxHPLean.CompleteP.Signal.GradientApproximation
public import JaxHPLean.CompleteP.Signal.SparseGradient

-- CompleteP/Attention: Desideratum 2 for attention branches. Never uses MLP/.
public import JaxHPLean.CompleteP.Attention.AttentionRemainder
public import JaxHPLean.CompleteP.Attention.AttentionBound
public import JaxHPLean.CompleteP.Attention.AttentionMovement
public import JaxHPLean.CompleteP.Attention.AttentionScale
public import JaxHPLean.CompleteP.Attention.AttentionCoordinates
public import JaxHPLean.CompleteP.Attention.CausalMovement
public import JaxHPLean.CompleteP.Attention.CausalTraining

-- CompleteP/MLP: Desideratum 2 for MLP branches: coordinates and Taylor remainder, moments at
-- initialization, the first-step lower bound, the down-bias update. Never uses Attention/.
public import JaxHPLean.CompleteP.MLP.MLPRemainder
public import JaxHPLean.CompleteP.MLP.MLPMovement
public import JaxHPLean.CompleteP.MLP.MLPInitialization
public import JaxHPLean.CompleteP.MLP.MLPGradientMoments
public import JaxHPLean.CompleteP.MLP.MLPGradientDrift
public import JaxHPLean.CompleteP.MLP.MLPAlignment
public import JaxHPLean.CompleteP.MLP.MLPGates
public import JaxHPLean.CompleteP.MLP.FinalMLPMovement
public import JaxHPLean.CompleteP.MLP.DownBiasUpdate

-- CompleteP/MLP/Normalization: the MLP upper bound through the learned input normalization, its
-- Gaussian coupling, and the two-sided band. May also use MLP/.
public import JaxHPLean.CompleteP.MLP.Normalization.MLPNormMovement
public import JaxHPLean.CompleteP.MLP.Normalization.MLPNormGradient
public import JaxHPLean.CompleteP.MLP.Normalization.MLPNormTraining
public import JaxHPLean.CompleteP.MLP.Normalization.MLPForwardObservation
public import JaxHPLean.CompleteP.MLP.Normalization.MLPDownObservation
public import JaxHPLean.CompleteP.MLP.Normalization.MLPObservedTail
public import JaxHPLean.CompleteP.MLP.Normalization.MLPObservedCenter
public import JaxHPLean.CompleteP.MLP.Normalization.MLPObservedUpdate
public import JaxHPLean.CompleteP.MLP.Normalization.MLPMatrixLaw
public import JaxHPLean.CompleteP.MLP.Normalization.HiddenAdjointLaw
public import JaxHPLean.CompleteP.MLP.Normalization.MLPNormTypical

-- CompleteP/Remainder: Desideratum 3 at the logits: the Taylor remainder of any whole branch and
-- of the last MLP, and the counterexamples (output bias, matched labels).
public import JaxHPLean.CompleteP.Remainder.LogitRemainder
public import JaxHPLean.CompleteP.Remainder.GroupAnalytic
public import JaxHPLean.CompleteP.Remainder.FirstStepRemainder
public import JaxHPLean.CompleteP.Remainder.WholeGroupAnalytic
public import JaxHPLean.CompleteP.Remainder.LabelFrequency
public import JaxHPLean.CompleteP.Remainder.WholeGroupLaziness
public import JaxHPLean.CompleteP.Remainder.WholeGroupBatchLimit
public import JaxHPLean.CompleteP.Remainder.FinalLogitBounds
public import JaxHPLean.CompleteP.Remainder.FinalLogitTraining
public import JaxHPLean.CompleteP.Remainder.FinalBiasLaziness

-- CompleteP/Weights: Desideratum 3 for the four weight tensors of the last MLP: a lower bound
-- for their first step.
public import JaxHPLean.CompleteP.Weights.UnitResponse
public import JaxHPLean.CompleteP.Weights.UnitLaw
public import JaxHPLean.CompleteP.Weights.WeightPath
public import JaxHPLean.CompleteP.Weights.WeightRemainder
public import JaxHPLean.CompleteP.Weights.WeightLaw
public import JaxHPLean.CompleteP.Weights.WeightStats
public import JaxHPLean.CompleteP.Weights.WeightFeatureLearning
public import JaxHPLean.CompleteP.Weights.WeightTypical

@[expose] public section
