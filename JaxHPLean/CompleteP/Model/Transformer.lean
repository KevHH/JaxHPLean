/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Optimizers.AdamW
public import JaxHPLean.CompleteP.Model.Recipe
public import JaxHPLean.Foundations.Averages
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Tactic.DeriveFintype

/-! Finite ideal-real transformer used to state the training problem. The sequence
is causal, embeddings are untied, each MLP has 4N hidden units, and both pre-normalized residual
branches use the depth multiplier.
The loss averages the cross-entropy with given target tokens over batch and position.
The number of heads, the head dimension and the ALiBi slopes can change with the shape. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer
open CompleteP

/-- The size of the transformer: `heads` attention heads of dimension `headDim`, so that the
residual stream has `N = heads * headDim` channels; `layers` transformer layers, the depth `L`;
and a vocabulary of `vocab` tokens. -/
structure Shape where
  /-- The number of attention heads. -/
  heads : ℕ+
  /-- The dimension of each head. -/
  headDim : ℕ+
  /-- The number `L` of transformer layers. -/
  layers : ℕ+
  /-- The number of tokens in the vocabulary. -/
  vocab : ℕ+

/-- The `N` channels of the residual stream, as pairs (head, coordinate within the head). After
the query, key and value projections, head `h` works on the channels `(h, ·)`. -/
abbrev Channel (s : Shape) := Fin s.heads × Fin s.headDim
/-- The `4N` hidden units of each MLP. -/
abbrev Hidden (s : Shape) := Fin (4 * (s.heads : ℕ) * s.headDim)
/-- The token ids `0, …, vocab - 1`. They serve both as inputs and as next-token targets. -/
abbrev Token (s : Shape) := Fin s.vocab
/-- The transformer layers `0, …, L - 1`, applied in this order. -/
abbrev Layer (s : Shape) := Fin s.layers
/-- An activation of the residual stream on a sequence of `T` positions: one vector of `N`
channels at each position. -/
abbrev Stream (s : Shape) (T : ℕ) := Fin T → Channel s → ℝ

set_option backward.isDefEq.respectTransparency false in
/-- The four weight matrices of an attention layer: the query, key, value and output
projections. -/
inductive Projection | query | key | value | out
  deriving DecidableEq, Fintype
/-- The places of the LayerNorms: before the attention branch of layer `l`, before the MLP
branch of layer `l`, and the final one before the readout. Each has its own gain and shift. -/
inductive NormSite (s : Shape) | attention (l : Layer s) | mlp (l : Layer s) | final
  deriving DecidableEq, Fintype

/-- Every trainable scalar has one address. The constructors keep untied weights
and distinct layers disjoint, including weights of equal shape. -/
inductive Parameter (s : Shape)
  | embed (v : Token s) (i : Channel s)
  | readout (v : Token s) (i : Channel s)
  | attn (l : Layer s) (p : Projection) (i j : Channel s)
  | attnBias (l : Layer s) (p : Projection) (i : Channel s)
  | up (l : Layer s) (i : Hidden s) (j : Channel s)
  | upBias (l : Layer s) (i : Hidden s)
  | down (l : Layer s) (i : Channel s) (j : Hidden s)
  | downBias (l : Layer s) (i : Channel s)
  | gain (site : NormSite s) (i : Channel s)
  | shift (site : NormSite s) (i : Channel s)
  deriving DecidableEq, Fintype

/-- A full parameter vector: one real value at every address of `Parameter s`. Training and
the initialization law both act on this space. -/
abbrev Weights (s : Shape) := Parameter s → ℝ

/-- Width and depth ratios are computed from the actual shape and base shape. -/
structure Recipe where
  /-- The base width `N₀`. -/
  baseWidth : ℕ+
  /-- The base depth `L₀`. -/
  baseDepth : ℕ+
  /-- The `ε` that every LayerNorm adds to the variance. -/
  normEps : ℝ
  normEps_pos : 0 < normEps

/-- The width multiplier `N / N₀` of Table 1: the stream width `heads * headDim` over the base
width. -/
def widthRatio (r : Recipe) (s : Shape) : ℝ :=
  (s.heads : ℝ) * s.headDim / r.baseWidth

/-- The depth multiplier `L / L₀` of Table 1: the number of layers over the base depth. -/
def depthRatio (r : Recipe) (s : Shape) : ℝ := (s.layers : ℝ) / r.baseDepth

/-- The width ratio `N / N₀` is positive. -/
theorem widthRatio_pos (r : Recipe) (s : Shape) : 0 < widthRatio r s := by
  unfold widthRatio
  positivity

/-- The depth ratio `L / L₀` is positive. -/
theorem depthRatio_pos (r : Recipe) (s : Shape) : 0 < depthRatio r s := by
  unfold depthRatio
  positivity

/-- Each MLP has four hidden units per channel. -/
theorem hidden_card (s : Shape) : (Fintype.card (Hidden s) : ℝ) = 4 *
    (Fintype.card (Channel s) : ℝ) := by
  simp [Hidden, Channel]
  ring

open Filter Topology in
/-- Along shapes whose channel count `N` grows without bound, `c ^ N → 0` for every
`0 ≤ c < 1`. -/
theorem pow_channels_tendsto_zero {s : ℕ → Shape}
    (wide : Tendsto (fun k ↦ (Fintype.card (Channel (s k)) : ℝ)) atTop atTop) {c : ℝ}
    (c0 : 0 ≤ c) (c1 : c < 1) : Tendsto (fun k ↦ c ^ Fintype.card (Channel (s k))) atTop (𝓝 0) :=
  (tendsto_pow_atTop_nhds_zero_of_lt_one c0 c1).comp (tendsto_natCast_atTop_iff.mp wide)

/-- The affine map `x ↦ w x + b`: output coordinate `i` is `b i + ∑ⱼ w i j * x j`. Every
attention projection and both MLP matrices are of this form. -/
def affine {ι ο : Type*} [Fintype ι] (w : ο → ι → ℝ) (b : ο → ℝ) (x : ι → ℝ) (i : ο) :=
  b i + ∑ j, w i j * x j

/-- LayerNorm at `site`: subtract from `x` its mean over channels, divide by the square root of
its variance plus `r.normEps`, then apply the gain and the shift of that site, channel by
channel. -/
def normalize {s : Shape} (r : Recipe) (θ : Weights s) (site : NormSite s)
    (x : Channel s → ℝ) (i : Channel s) : ℝ :=
  let centered := fun j ↦ x j - average x
  θ (.gain site i) * centered i / Real.sqrt (average (fun j ↦ centered j ^ 2) + r.normEps)
    + θ (.shift site i)

/-- Unit gains and zero shifts bound the sum of squared normalized features by width. -/
theorem normalize_sum_sq_le {s : Shape} (r : Recipe) (θ : Weights s) (site : NormSite s)
    (gain : ∀ i, θ (.gain site i) = 1) (shift : ∀ i, θ (.shift site i) = 0)
    (x : Channel s → ℝ) :
    ∑ i, normalize r θ site x i ^ 2 ≤ Fintype.card (Channel s) := by
  let c := fun i ↦ x i - average x
  let v := average fun i ↦ c i ^ 2
  have hv : 0 ≤ v := by dsimp [v, average]; positivity
  have pos := add_pos_of_nonneg_of_pos hv r.normEps_pos
  have z (i) : normalize r θ site x i = c i / Real.sqrt (v + r.normEps) := by
    simp [normalize, gain, shift, c, v]
  have width : (0 : ℝ) < Fintype.card (Channel s) := Nat.cast_pos.mpr Fintype.card_pos
  apply (div_le_one width).1
  simp only [z, div_pow, Real.sq_sqrt pos.le, ← Finset.sum_div]
  rw [div_right_comm]
  exact (div_le_one pos).2 (le_add_of_nonneg_right r.normEps_pos.le : v ≤ _)

/-- Causal softmax attention at query position `t`: the average of `value k` over the visible
keys `k ≤ t`, with weights proportional to `exp (score k)`. The visible keys include `t` itself,
so the partition sum is strictly positive (`partition_pos`). -/
def attend {T : ℕ} (t : Fin T) (score value : Fin T → ℝ) : ℝ :=
  let past := Finset.univ.filter (· ≤ t)
  (∑ k ∈ past, Real.exp (score k) * value k) / ∑ k ∈ past, Real.exp (score k)

/-- The softmax partition sum over the visible keys is positive. -/
theorem partition_pos {T : ℕ} (t : Fin T) (score : Fin T → ℝ) :
    0 < ∑ k ∈ Finset.univ.filter (· ≤ t), Real.exp (score k) :=
  Finset.sum_pos' (fun _ _ ↦ (Real.exp_pos _).le) ⟨t, by simp, Real.exp_pos _⟩

/-- The affine projection `p` (query, key, value or output) of the attention layer `l`, with
its matrix and bias read from `θ`. -/
def project {s : Shape} (θ : Weights s) (l : Layer s) (p : Projection) :=
  affine (fun i j ↦ θ (.attn l p i j)) (fun i ↦ θ (.attnBias l p i))

/-- Coordinate `i` of the attention output at query position `t`, before the output
projection. Head `i.1` scores key `k` by the dot product of query and key over the head's
coordinates, divided by `headDim` (not by its square root), plus the ALiBi bias
`slope i.1 * (k - t)`. It then averages value coordinate `i` with `attend`. The ALiBi slopes are
given and not trained. -/
def headValue {s : Shape} {T : ℕ} (slope : Fin s.heads → ℝ) (t : Fin T)
    (q : Channel s → ℝ) (key value : Stream s T) (i : Channel s) : ℝ :=
  attend t (fun k ↦ (∑ d : Fin s.headDim, q (i.1, d) * key k (i.1, d)) / (s.headDim : ℝ)
    + slope i.1 * ((k.val : ℝ) - t.val)) (fun k ↦ value k i)

/-- Multi-head causal attention of layer `l` at position `t`: project the stream `x` at every
position to queries, keys and values, run each head through `headValue`, and apply the output
projection. -/
def attention {s : Shape} {T : ℕ} (θ : Weights s) (l : Layer s)
    (slope : Fin s.heads → ℝ) (x : Stream s T) (t : Fin T) : Channel s → ℝ :=
  project θ l .out (headValue slope t (project θ l .query (x t))
    (fun k ↦ project θ l .key (x k)) (fun k ↦ project θ l .value (x k)))

/-- The MLP of layer `l`: an affine map up to the `4N` hidden units, the squared ReLU
`relu (y j) ^ 2` on each of them, and an affine map back down to the `N` channels. -/
def mlp {s : Shape} (θ : Weights s) (l : Layer s) (x : Channel s → ℝ) : Channel s → ℝ :=
  let y := affine (fun i j ↦ θ (.up l i j)) (fun i ↦ θ (.upBias l i)) x
  affine (fun i j ↦ θ (.down l i j)) (fun i ↦ θ (.downBias l i)) (fun j ↦ relu (y j) ^ 2)

/-- One pre-LN transformer layer. Each branch reads a LayerNorm of the stream, and its output
is added back with the residual multiplier `1 / depthRatio` of Table 1: first
`h = x + attention (LN x) / depthRatio`, then `h + mlp (LN h) / depthRatio`. -/
def block {s : Shape} {T : ℕ} (r : Recipe) (θ : Weights s) (slope : Fin s.heads → ℝ)
    (l : Layer s) (x : Stream s T) : Stream s T :=
  let a := multiplier (widthRatio r s) (depthRatio r s)
  let attn := attention θ l slope (fun t ↦ normalize r θ (.attention l) (x t))
  let h := fun t i ↦ x t i + a .attentionResidual * attn t i
  fun t i ↦ h t i + a .mlpResidual * mlp θ l (normalize r θ (.mlp l) (h t)) i

/-- The final features at position `t`: embed each token by its `.embed` row, apply the `L`
blocks in order, and apply the final LayerNorm. -/
def features {s : Shape} {T : ℕ} (r : Recipe) (θ : Weights s) (slope : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (t : Fin T) : Channel s → ℝ :=
  let input := fun k i ↦ θ (.embed (tokens k) i)
  let h := (List.finRange (s.layers : ℕ)).foldl (fun x l ↦ block r θ slope l x) input
  normalize r θ .final (h t)

/-- The logit of token `v` at position `t`: the dot product of the readout row of `v` with the
final features, times the unembedding multiplier `1 / widthRatio` of Table 1. -/
def logits {s : Shape} {T : ℕ} (r : Recipe) (θ : Weights s) (slope : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (t : Fin T) (v : Token s) : ℝ :=
  multiplier (widthRatio r s) (depthRatio r s) .unembeddingForward *
    ∑ i, θ (.readout v i) * features r θ slope tokens t i

/-- `B` sequences of `T` tokens: a minibatch of inputs, or the next-token targets for one. -/
abbrev Batch (s : Shape) (B T : ℕ) := Fin B → Fin T → Token s

/-- The training objective: the cross-entropy `log ∑ᵥ exp (logit v) - logit (target)` of the
logits against the target token, averaged over the `T` positions and the `B` sequences. -/
def loss {s : Shape} {B T : ℕ+} (r : Recipe) (θ : Weights s) (slope : Fin s.heads → ℝ)
    (inputs targets : Batch s B T) : ℝ :=
  average fun b ↦ average fun t ↦
    let score := logits r θ slope (inputs b) t
    Real.log (∑ v, Real.exp (score v)) - score (targets b t)

/-- Table 1 specifies separate epsilon rows for residual blocks and embeddings.
The final normalization epsilon is an explicit optimizer hyperparameter. Decay
here applies only to hidden matrices. Other groups have zero decay. -/
def group {s : Shape} (r : Recipe) (rate epsilon finalNormEpsilon decay : ℝ)
    (p : Parameter s) : AdamW.Group :=
  let f := multiplier (widthRatio r s) (depthRatio r s)
  let hidden : AdamW.Group :=
    ⟨rate * f .hiddenLR, epsilon * f .residualEpsilon, decay * f .hiddenDecay⟩
  let bias : AdamW.Group := ⟨rate * f .hiddenBiasLR, epsilon * f .residualEpsilon, 0⟩
  match p with
  | .embed .. => ⟨rate * f .embeddingLR, epsilon * f .embeddingUnembeddingEpsilon, 0⟩
  | .readout .. => ⟨rate * f .unembeddingLR, epsilon * f .embeddingUnembeddingEpsilon, 0⟩
  | .gain .final _ | .shift .final _ => ⟨rate * f .finalLNLR, finalNormEpsilon, 0⟩
  | .gain .. | .shift .. => ⟨rate * f .preLNLR, epsilon * f .residualEpsilon, 0⟩
  | .attn .. | .up .. | .down .. => hidden
  | .attnBias .. | .upBias .. | .downBias .. => bias

/-- The partial derivative of `objective` at `θ` in the single coordinate `p`: the derivative of
`z ↦ objective (θ with p set to z)` at `z = θ p`. These are the gradients AdamW receives. -/
def gradient {s : Shape} (objective : Weights s → ℝ) (θ : Weights s) (p : Parameter s) :=
  deriv (fun z ↦ objective (Function.update θ p z)) (θ p)

/-- Train all parameters using the same forward weights for both activations and
loss derivatives. The caller supplies the actual minibatch at each time step. -/
def train {s : Shape} {B T : ℕ+} (r : Recipe) (initial : Weights s) (slope : Fin s.heads → ℝ)
    (inputs targets : ℕ → Batch s B T) (rate : ℕ → ℝ) (ε finalε decay β₁ β₂ : ℝ) :=
  AdamW.train β₁ β₂ (fun t ↦ group r (rate t) ε finalε decay) (fun _ ↦ 1)
    (fun t ↦ gradient (fun θ ↦ loss r θ slope (inputs t) (targets t)))
    (fun p ↦ ⟨initial p, 0, 0⟩)

/-- At the first causal position softmax has a single visible key at any sequence length. -/
theorem BranchSignal.attend_first {T : ℕ} [NeZero T] (score value : Fin T → ℝ) :
    attend 0 score value = value 0 := by
  have first : Finset.univ.filter (· ≤ (0 : Fin T)) = {0} := by ext i; simp
  simp only [attend, first, Finset.sum_singleton]
  field_simp

/-- The two-class shape used by the training theorems. -/
abbrev binaryShape (h d L : ℕ+) : Shape := ⟨h, d, L, 2⟩

/-- Replace all readout rows, one per token, and keep every other weight. -/
def withReadout {s : Shape} (θ : Weights s) (rows : Token s → Channel s → ℝ) : Weights s
  | .readout v i => rows v i
  | p => θ p

/-- The features do not read the readout rows, so replacing them leaves the features
unchanged. -/
theorem features_withReadout {s : Shape} {T : ℕ} (r : Recipe) (θ : Weights s) (rows)
    (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s) (t) :
    features r (withReadout θ rows) sl tokens t = features r θ sl tokens t := by
  have block_eq (l : Layer s) (x : Stream s T) :
      block r (withReadout θ rows) sl l x = block r θ sl l x := rfl
  unfold features
  simp only [block_eq]
  rfl

end JaxHPLean.Transformer
