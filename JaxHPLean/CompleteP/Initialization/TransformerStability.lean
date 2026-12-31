/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Initialization.TransformerStack
public import JaxHPLean.CompleteP.Initialization.EmbeddingMeanSquare
public import JaxHPLean.CompleteP.Model.TrainingLaw

/-! Quantitative typical-initialization bounds for a token in the full model. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer
open MeasureTheory ProbabilityTheory
open scoped NNReal

theorem square_comparison {ι : Type*} [Fintype ι] (x y : ι → ℝ) :
    meanSquare x ≤ 2 * meanSquare y + 2 * meanSquare (fun i ↦ x i - y i) ∧
    meanSquare y ≤ 2 * meanSquare x + 2 * meanSquare (fun i ↦ x i - y i) := by
  have compare (a b : ι → ℝ) :
      meanSquare a ≤ 2 * meanSquare b + 2 * meanSquare (fun i ↦ a i - b i) := by
    have bound := Finset.sum_le_sum (s := Finset.univ) fun i _ ↦
      show a i ^ 2 ≤ 2 * b i ^ 2 + 2 * (a i - b i) ^ 2 by nlinarith [sq_nonneg (a i - 2 * b i)]
    unfold meanSquare average
    have h := div_le_div_of_nonneg_right bound (Nat.cast_nonneg (α := ℝ) (Fintype.card ι))
    simpa only [Finset.sum_add_distrib, ← Finset.mul_sum, add_div, mul_div_assoc] using h
  exact ⟨compare x y, by simpa only [meanSquare, sub_sq_comm (y _) (x _)] using compare y x⟩

/-- A stopped fold can finish inside its allowed region only if the ordinary
fold visited that region at every earlier prefix. -/
private theorem active_at_prefix {X G : Type*} (step : X → G → X) (check : X → Bool)
    (x : X) (before after : List G)
    (good : check ((before ++ after).foldl (fun y g ↦ if check y then step y g else y) x) = true) :
    check (before.foldl step x) = true := by
  let gated := fun y g ↦ if check y then step y g else y
  have frozen (gs : List G) (y : X) (off : check y ≠ true) : gs.foldl gated y = y := by
    induction gs with
    | nil => rfl
    | cons g gs ih => simpa only [List.foldl_cons, gated, ite_eq_right off] using ih
  induction before generalizing x with
  | nil =>
    by_contra off
    change check (after.foldl gated x) = true at good
    rw [frozen after x off] at good
    exact off good
  | cons g rest ih =>
    by_cases ok : check x = true
    · exact ih (step x g)
        (by simpa only [List.cons_append, List.foldl_cons, ite_eq_left ok] using good)
    · refine (ok ?_).elim
      change check (((g :: rest) ++ after).foldl gated x) = true at good
      rwa [frozen _ x ok] at good

/-- One draw of all parameters controls every residual prefix simultaneously,
including the intermediate attention stream inside each transformer layer. -/
theorem hidden_meanSquare_max_tail {s : Shape} {T : ℕ} (r : Recipe) (v : ℝ≥0) (hv : 0 < (v : ℝ))
    (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s) (ls : List (Layer s)) (nd : ls.Nodup)
        (t : Fin T) :
    let μ := standardLaw s r v
    let K := (v : ℝ) * r.baseWidth
    let layerMS := fun θ k ↦ meanSquare (streamAt r θ sl tokens ((layerGroups ls).take k) t)
    μ.real {θ | ∃ k, layerMS θ k < (v : ℝ) / 8 ∨ 13 * (v : ℝ) / 4 < layerMS θ k} ≤
      8 / (Fintype.card (Channel s) : ℝ) + 8 * r.baseDepth ^ 2 * (T * K ^ 2 + 6 * K ^ 3) /
          (s.layers * (v : ℝ)) := by
  let μ := standardLaw s r v
  let K := (v : ℝ) * r.baseWidth
  let C := (T : ℝ) * K ^ 2 + 6 * K ^ 3
  let N := (Fintype.card (Channel s) : ℝ)
  let e := fun (θ : Weights s) i ↦ θ (.embed (tokens t) i)
  let G := layerGroups ls
  let active := fun (embed x : Stream s T) ↦ decide (meanSquare (fun i ↦ x t i - embed t i) <
      (v : ℝ) / 8)
  have check : Measurable (Function.uncurry active) := by
    have m : MeasurableSet {p : Stream s T × Stream s T |
        meanSquare (fun i ↦ p.2 t i - p.1 t i) < (v : ℝ) / 8} :=
      measurableSet_lt (by unfold meanSquare average; fun_prop) measurable_const
    simpa using! Measurable.ite m (measurable_const (a := true)) (measurable_const (a := false))
  let h := fun θ ↦ streamUntil active r θ sl tokens G t
  let D := fun θ ↦ meanSquare (fun i ↦ h θ i - e θ i)
  let E := fun θ ↦ (meanSquare (e θ) - (v : ℝ)) ^ 2
  let badE := {θ | ((v : ℝ) / 2) ^ 2 ≤ E θ}
  let badD := {θ | (v : ℝ) / 8 ≤ D θ}
  have inclusion : {θ | ∃ k, let H := meanSquare (streamAt r θ sl tokens (G.take k) t)
      H < (v : ℝ) / 8 ∨ 13 * (v : ℝ) / 4 < H} ⊆ badE ∪ badD := by
    rintro θ ⟨k, outside⟩
    by_contra failure
    obtain ⟨gE, gD⟩ := not_or.mp failure
    have small : (meanSquare (e θ) - (v : ℝ)) ^ 2 < ((v : ℝ) / 2) ^ 2 := lt_of_not_ge gE
    have drift : D θ < (v : ℝ) / 8 := lt_of_not_ge gD
    have alive : active (inputStream θ tokens) (streamUntil active r θ sl tokens G) = true :=
        decide_eq_true drift
    have prior := active_at_prefix (fun x g ↦ residualBranch r g θ sl x)
        (active (inputStream θ tokens))
      (inputStream θ tokens) (G.take k) (G.drop k)
          (by simpa only [List.take_append_drop] using! alive)
    have close : meanSquare (fun i ↦ streamAt r θ sl tokens (G.take k) t i - e θ i) < (v : ℝ) /
        8 :=
      of_decide_eq_true prior
    obtain ⟨up, down⟩ := square_comparison (streamAt r θ sl tokens (G.take k) t) (e θ)
    have both := abs_lt.mp ((sq_lt_sq).1 small)
    rw [abs_of_nonneg (by positivity : 0 ≤ (v : ℝ) / 2)] at both
    rcases outside with low | high <;> linarith [both.1, both.2]
  have input := embedding_meanSquare_mse r v (tokens t)
  have inputTail := mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := E)
    (.of_forall fun _ ↦ sq_nonneg _) input.1 (((v : ℝ) / 2) ^ 2)
  have eprob : μ.real badE ≤ 8 / N := by
    rw [show (∫ θ, E θ ∂μ) = 2 * (v : ℝ) ^ 2 / N from input.2] at inputTail
    apply (le_div_iff₀ (by dsimp [N]; positivity)).2
    have h := (le_div_iff₀ (show 0 < N by dsimp [N]; positivity)).mp inputTail
    dsimp only [badE]
    nlinarith [mul_pos (sq_pos_of_pos hv) (show (0 : ℝ) < 1 by norm_num)]
  have stack := stopped_init_bounds active check r v sl tokens ls nd t 1
  have iD : Integrable D μ := by simpa [D, h, e, G] using stack.integrable
  have dmean : (∫ θ, D θ ∂μ) ≤ ls.length * (1 / depthRatio r s) ^ 2 * C := by
    simpa [D, h, e, C, K, G] using stack.upper
  have dTail := (mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := D)
    (.of_forall fun θ ↦
        by dsimp [D, meanSquare, average]; positivity) iD ((v : ℝ) / 8)).trans dmean
  have hd : (0 : ℝ) < s.layers := by positivity
  have len : (ls.length : ℝ) ≤ s.layers := by
    exact_mod_cast (show ls.length ≤ (s.layers : ℕ) by simpa using nd.length_le_card)
  have nonneg : 0 ≤ C := by dsimp [C, K]; positivity
  have lengthBound : ls.length * (1 / depthRatio r s) ^ 2 * C ≤
      s.layers * (1 / depthRatio r s) ^ 2 * C :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right len (sq_nonneg _)) nonneg
  have dprob : μ.real badD ≤ 8 * (r.baseDepth : ℝ) ^ 2 * C / (s.layers * (v : ℝ)) := by
    have m := dTail.trans lengthBound
    have depth : (s.layers : ℝ) * (1 / depthRatio r s) ^ 2 * C = (r.baseDepth : ℝ) ^ 2 * C /
        s.layers := by
      dsimp only [depthRatio]
      field_simp
    rw [depth, le_div_iff₀ hd] at m
    change (v : ℝ) / 8 * μ.real badD * (s.layers : ℝ) ≤ _ at m
    apply (le_div_iff₀ (mul_pos hd hv)).2
    linarith only [m]
  exact (measureReal_mono inclusion).trans
    ((measureReal_union_le badE badD).trans (add_le_add eprob dprob))

/-- The Gaussian unembedding is independent of the entire backbone at initialization.
This bound integrates over both, at arbitrary base width and vocabulary size. -/
theorem initial_logit_bound {s : Shape} {T : ℕ} (r : Recipe) (v : ℝ≥0) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (t : Fin T) (word : Token s) :
    MeanBounds (standardLaw s r v) (fun θ ↦ logits r θ sl tokens t word ^ 2)
      0 ((v : ℝ) * (r.baseWidth : ℝ) ^ 2 / Fintype.card (Channel s)) := by
  let μ := standardLaw s r v
  let q := 1 / widthRatio r s
  let N := (Fintype.card (Channel s) : ℝ)
  let B := (v : ℝ) * (r.baseWidth : ℝ) ^ 2 / N
  let z := fun θ ↦ features r (initialized θ) sl tokens t
  let f := fun θ ↦ logits r (initialized θ) sl tokens t word ^ 2
  let isReadout : Parameter s → Bool := fun | .readout .. => true | _ => false
  have formula : q ^ 2 * ((v : ℝ) * N) = B := by
    simp [q, N, B, widthRatio, Channel]
    field_simp
  have meas : Measurable (fun θ ↦ logits r θ sl tokens t word) :=
    logits_measurable r sl tokens t word
  have bound := refresh_bounds (marginal (s := s) r v (Measure.dirac 1)) isReadout f (fun _ ↦ 0)
      (fun _ ↦ B)
    ((meas.comp measurable_initialized).pow_const 2) (fun _ ↦ sq_nonneg _) (integrable_const _)
        (integrable_const _) (by
      intro θ
      have freeze (ζ : Weights s) : z (refresh isReadout θ ζ) = z θ := by
        have eq : initialized (refresh isReadout θ ζ) = withReadout (initialized θ)
            (fun w i ↦ ζ (.readout w i)) := by
          funext p
          cases p <;> rfl
        exact (congrArg (fun w ↦ features r w sl tokens t) eq).trans (features_withReadout ..)
      have obs (ζ : Weights s) : f (refresh isReadout θ ζ) =
          (q * ∑ i, z θ i * ζ (.readout word i)) ^ 2 := by
        change (q * ∑ i, ζ (.readout word i) * z (refresh isReadout θ ζ) i) ^ 2 = _
        rw [freeze]
        simp only [mul_comm]
      simp only [obs]
      have law := init_dot_law r v v (Parameter.readout word)
          (fun _ _ h ↦ by simpa using h)
          (fun _ ↦ by simp [marginal, CompleteP.multiplier]) (z θ)
      have h := mean_comp law (mean_affine_sq 0 q _)
      simp only [Function.comp_def, zero_add, zero_pow (by decide : 2 ≠ 0), NNReal.coe_mul,
        Real.coe_toNNReal _ (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _)] at h
      have size : ∑ i, z θ i ^ 2 ≤ N := normalize_sum_sq_le r (initialized θ) .final
        (fun _ ↦ rfl) (fun _ ↦ rfl) _
      exact ⟨h.1, integral_nonneg fun _ ↦ sq_nonneg _, h.2.le.trans (formula ▸
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left size v.2) (sq_nonneg q))⟩)
  have eq : f =ᵐ[μ] (fun θ ↦ logits r θ sl tokens t word ^ 2) := by
    filter_upwards [initialized_ae s r v] with θ h
    simp [f, h]
  exact ⟨bound.integrable.congr eq, integral_nonneg fun _ ↦ sq_nonneg _,
    (integral_congr_ae eq).ge.trans (show (∫ θ, f θ ∂μ) ≤ B by simpa using bound.upper)⟩

/-- Failure anywhere in a forward pass, from the embedding to the final
residual stream and over every output logit. -/
def initializationFailure {s : Shape} {T : ℕ} (r : Recipe) (v δ : ℝ) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) : Set (Weights s) :=
  (⋃ t : Fin T,
      {θ | ∃ k, let E := meanSquare (streamAt r θ sl tokens
          ((layerGroups (List.finRange _)).take k) t)
    E < v / 8 ∨ 13 * v / 4 < E}) ∪
  (⋃ p : Fin T × Token s, {θ | δ ≤ |logits r θ sl tokens p.1 p.2|})

/-- A finite-sample bound on the joint failure probability. Width is N, depth
is L, and sequence length and vocabulary appear explicitly. -/
theorem full_initialization_bound {s : Shape} {T : ℕ} (r : Recipe) (v : ℝ≥0) (hv : 0 < (v : ℝ))
    (δ : ℝ) (pos : 0 < δ) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s) :
    let N := (Fintype.card (Channel s) : ℝ)
    let K := (v : ℝ) * r.baseWidth
    (standardLaw s r v).real (initializationFailure r v δ sl tokens) ≤
      T * (8 / N + 8 * r.baseDepth ^ 2 * (T * K ^ 2 + 6 * K ^ 3) / (s.layers * (v : ℝ))) +
      (T * (s.vocab : ℝ)) * ((v : ℝ) * r.baseWidth ^ 2 / (N * δ ^ 2)) := by
  let μ := standardLaw s r v
  let N := (Fintype.card (Channel s) : ℝ)
  have hn : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  let hidden := fun t : Fin T ↦
      {θ | ∃ k, let E := meanSquare (streamAt r θ sl tokens
          ((layerGroups (List.finRange _)).take k) t)
    E < (v : ℝ) / 8 ∨ 13 * (v : ℝ) / 4 < E}
  let head := fun p : Fin T × Token s ↦ {θ | δ ≤ |logits r θ sl tokens p.1 p.2|}
  have tail (p : Fin T × Token s) : μ.real (head p) ≤ (v : ℝ) * r.baseWidth ^ 2 / (N * δ ^ 2) := by
    let f := fun θ ↦ logits r θ sl tokens p.1 p.2
    have e := initial_logit_bound r v sl tokens p.1 p.2
    have h := (mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := fun θ ↦ f θ ^ 2)
      (.of_forall fun _ ↦ sq_nonneg _) e.integrable (δ ^ 2)).trans e.upper
    have same : head p = {θ | δ ^ 2 ≤ f θ ^ 2} := by
      ext θ
      exact (sq_le_sq₀ pos.le (abs_nonneg _)).symm.trans (by rw [sq_abs]; rfl)
    apply (le_div_iff₀ (mul_pos hn (sq_pos_of_pos pos))).2
    rw [same]
    linarith only [(le_div_iff₀ hn).mp h]
  have hiddenSum := (measureReal_iUnion_fintype_le (μ := μ) hidden).trans
    (Finset.sum_le_sum (s := Finset.univ) fun t _ ↦
      hidden_meanSquare_max_tail r v hv sl tokens (List.finRange _) (List.nodup_finRange _) t)
  have headSum := (measureReal_iUnion_fintype_le (μ := μ) head).trans
    (Finset.sum_le_sum (s := Finset.univ) fun p _ ↦ tail p)
  refine (measureReal_union_le (μ := μ) (⋃ t, hidden t) (⋃ p, head p)).trans ?_
  simpa only [N, Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_fin, Token,
    Nat.cast_mul, nsmul_eq_mul] using add_le_add hiddenSum headSum

open Filter
open scoped Topology

/-- Stable initialization of the full causal transformer along every joint
width/depth path at fixed sequence length, vocabulary, base recipe and variance. -/
theorem full_initialization_limit {T : ℕ} (shape : ℕ → Shape) (vocab : ℕ+)
    (fixed : ∀ k, (shape k).vocab = vocab)
    (wide : Tendsto (fun k ↦ (Fintype.card (Channel (shape k)) : ℝ)) atTop atTop)
    (deep : Tendsto (fun k ↦ ((shape k).layers : ℝ)) atTop atTop) (r : Recipe)
    (v : ℝ≥0) (hv : 0 < (v : ℝ)) (δ : ℝ) (pos : 0 < δ)
    (sl : (k : ℕ) → Fin (shape k).heads → ℝ) (tokens : (k : ℕ) → Fin T → Token (shape k)) :
    Tendsto (fun k ↦
        (standardLaw (shape k) r v).real (initializationFailure r v δ (sl k) (tokens k)))
      atTop (𝓝 0) := by
  let N := fun k ↦ (Fintype.card (Channel (shape k)) : ℝ)
  let K := (v : ℝ) * r.baseWidth
  let A := 8 * (r.baseDepth : ℝ) ^ 2 * (T * K ^ 2 + 6 * K ^ 3) / v
  let B := (v : ℝ) * r.baseWidth ^ 2 / δ ^ 2
  have hn : Tendsto (fun k ↦ 8 / N k) atTop (𝓝 0) := tendsto_const_nhds.div_atTop wide
  have hl : Tendsto (fun k ↦ A / (shape k).layers) atTop (𝓝 0) := tendsto_const_nhds.div_atTop deep
  have hb : Tendsto (fun k ↦ B / N k) atTop (𝓝 0) := tendsto_const_nhds.div_atTop wide
  apply squeeze_zero (fun _ ↦ measureReal_nonneg)
    (g := fun k ↦ (T : ℝ) * (8 / N k + A / (shape k).layers) + (T * (vocab : ℝ)) * (B / N k))
  · intro k
    have h := full_initialization_bound r v hv δ pos (sl k) (tokens k)
    simpa only [N, K, A, B, fixed, div_div, mul_comm (v : ℝ) ((shape k).layers : ℝ),
        mul_comm (δ ^ 2)] using h
  · simpa only [add_zero, mul_zero] using
      (tendsto_const_nhds.mul (hn.add hl)).add (tendsto_const_nhds.mul hb)

end JaxHPLean.Transformer
