/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Initialization.TransformerInit
public import Mathlib.Data.List.FinRange

/-! Propagate the fresh-branch estimates through the transformer's single
parameter draw. Prefixes use the same input embedding as the full network. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer
open MeasureTheory ProbabilityTheory
open scoped NNReal

variable {s : Shape} {T : ℕ}
private def selects (g : ResidualGroup s) (p : Parameter s) := decide (owner p = some g)

/-- Each branch reads only the trainable coordinates owned by that branch. -/
theorem raw_congr (r : Recipe) (g : ResidualGroup s) (θ ζ : Weights s)
    (eq : ∀ p, owner p = some g → θ p = ζ p) (sl : Fin s.heads → ℝ) (x : Stream s T) :
    rawBranch r g θ sl x = rawBranch r g ζ sl x := by
  cases g with
  | attention l =>
    have w (p i j) := eq (.attn l p i j) rfl
    have b (p i) := eq (.attnBias l p i) rfl
    have gain (i) := eq (.gain (.attention l) i) rfl
    have shift (i) := eq (.shift (.attention l) i) rfl
    have norm (z) : normalize r θ (.attention l) z = normalize r ζ (.attention l) z := by
      funext j
      simp only [normalize, gain, shift]
    funext t i
    simp only [rawBranch, attention, project, w, b, norm]
  | mlp l =>
    have up (i j) := eq (.up l i j) rfl
    have down (i j) := eq (.down l i j) rfl
    have ub (i) := eq (.upBias l i) rfl
    have db (i) := eq (.downBias l i) rfl
    have gain (i) := eq (.gain (.mlp l) i) rfl
    have shift (i) := eq (.shift (.mlp l) i) rfl
    have norm (z) : normalize r θ (.mlp l) z = normalize r ζ (.mlp l) z := by
      funext j
      simp only [normalize, gain, shift]
    funext t i
    simp only [rawBranch, mlp, up, down, ub, db, norm]

private theorem init_congr {θ ζ : Weights s} {p : Parameter s} (h : θ p = ζ p) :
    initialized θ p = initialized ζ p := by cases p <;> first | rfl | exact h

/-- The input of the residual stack: at each position `k`, the embedding row of the token
`tokens k`. -/
def inputStream (θ : Weights s) (tokens : Fin T → Token s) : Stream s T := fun k i ↦
    θ (.embed (tokens k) i)

/-- Stop updating all tokens once the test on the initial and current streams
first fails. A constant true test gives the ordinary forward pass. -/
def streamUntil (active : Stream s T → Stream s T → Bool) (r : Recipe)
    (θ : Weights s) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s)
    (groups : List (ResidualGroup s)) : Stream s T :=
  let e := inputStream θ tokens
  groups.foldl (fun x g ↦ if active e x then residualBranch r g θ sl x else x) e

/-- Expose the residual stream before the final normalization. The groups are
in the same order as the forward fold in 'features'. -/
def streamAt (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s)
    (groups : List (ResidualGroup s)) : Stream s T :=
  groups.foldl (fun x g ↦ residualBranch r g θ sl x) (fun k i ↦ θ (.embed (tokens k) i))

theorem streamAt_contDiff (r : Recipe) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s)
    (gs : List (ResidualGroup s))
    (t : Fin T) (i : Channel s) : ContDiff ℝ 1 (fun θ ↦ streamAt r θ sl tokens gs t i) := by
  induction gs using List.reverseRecOn generalizing t i with
  | nil => exact contDiff_apply _ _ _
  | append_singleton gs g ih =>
    let x := fun θ ↦ streamAt r θ sl tokens gs
    simp only [streamAt, List.foldl_append, List.foldl_cons, List.foldl_nil]
    change ContDiff ℝ 1 (fun θ ↦ residualBranch r g θ sl (x θ) t i)
    apply (ih t i).add
    apply contDiff_const.mul
    cases g with
    | mlp l =>
      exact contDiff_mlp (θ := id) (fun p ↦ contDiff_apply _ _ p) l
        (contDiff_normalize r (fun p ↦ contDiff_apply _ _ p) _ (ih t)) i
    | attention l =>
      exact contDiff_attention (θ := id) (fun p ↦ contDiff_apply _ _ p) l sl
        (fun k ↦ contDiff_normalize r (fun p ↦ contDiff_apply _ _ p) _ (ih k)) t i

theorem streamAt_continuous (r : Recipe) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s)
    (groups : List (ResidualGroup s)) : Continuous (fun θ ↦ streamAt r θ sl tokens groups) :=
  continuous_pi fun t ↦ continuous_pi fun i ↦
      (streamAt_contDiff r sl tokens groups t i).continuous

/-- The residual branches of the given layers in forward order: the attention branch and then
the MLP branch of each layer. On `List.finRange` these are all branches of the model, in the
order `features` applies them (`fold_blocks`). -/
def layerGroups (layers : List (Layer s)) : List (ResidualGroup s) :=
  layers.flatMap fun l ↦ [.attention l, .mlp l]

theorem fold_blocks (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ) (layers : List (Layer s))
    (x : Stream s T) :
      layers.foldl (fun h l ↦ block r θ sl l h) x =
        (layerGroups layers).foldl (fun h g ↦ residualBranch r g θ sl h) x := by
  induction layers generalizing x with
  | nil => rfl
  | cons l rest ih =>
    simp only [List.foldl_cons, layerGroups, List.flatMap_cons, List.foldl_append] at *
    exact ih _

theorem features_stream (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (t) :
    features r θ sl tokens t =
        normalize r θ .final (streamAt r θ sl tokens (layerGroups (List.finRange _)) t) := by
  exact congrArg (fun h : Stream s T ↦ normalize r θ .final (h t)) (fold_blocks r θ sl _ _)

variable (active : Stream s T → Stream s T → Bool)

private theorem input_frozen (θ ζ : Weights s) (g : ResidualGroup s) (tokens : Fin T → Token s) :
    inputStream (initialized (refresh (selects g) θ ζ)) tokens =
        inputStream (initialized θ) tokens := by
  funext t i
  simp [inputStream, initialized, refresh, selects, owner]

private theorem stream_snoc (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s)
    (gs : List (ResidualGroup s)) (g : ResidualGroup s) :
    streamUntil active r θ sl tokens (gs ++ [g]) =
      if active (inputStream θ tokens) (streamUntil active r θ sl tokens gs) then
        residualBranch r g θ sl (streamUntil active r θ sl tokens gs)
      else streamUntil active r θ sl tokens gs := by
  simp [streamUntil]
  rfl

private theorem stream_frozen (r : Recipe) (θ ζ : Weights s) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s)
    (g : ResidualGroup s) (gs : List (ResidualGroup s)) (fresh : g ∉ gs) :
    streamUntil active r (initialized (refresh (selects g) θ ζ)) sl tokens gs =
        streamUntil active r (initialized θ) sl tokens gs := by
  induction gs using List.reverseRecOn with
  | nil =>
    funext k i
    simp [streamUntil, inputStream, initialized, refresh, selects, owner]
  | append_singleton gs h ih =>
    obtain ⟨past, ne⟩ : g ∉ gs ∧ g ≠ h := by simpa using fresh
    rw [stream_snoc, stream_snoc, ih past, input_frozen]
    split <;> rename_i gate
    rotate_left
    · rfl
    have eq := raw_congr r h (initialized (refresh (selects g) θ ζ)) (initialized θ)
      (fun p hp ↦ @init_congr s (refresh (selects g) θ ζ) θ p
        (by simp [refresh, selects, hp, ne.symm]))
      sl (streamUntil active r (initialized θ) sl tokens gs)
    exact congrArg (fun z : Stream s T ↦ fun t i ↦
        streamUntil active r (initialized θ) sl tokens gs t i +
      (1 / depthRatio r s) * z t i) eq

variable (test_meas : Measurable (Function.uncurry active))

include test_meas in
private theorem stream_measurable (r : Recipe) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s)
    (gs : List (ResidualGroup s)) : Measurable (fun θ ↦ streamUntil active r θ sl tokens gs) := by
  induction gs using List.reverseRecOn with
  | nil =>
    exact Measurable.of_eval fun _ ↦ Measurable.of_eval fun _ ↦ measurable_pi_apply _
  | append_singleton gs g ih =>
    simp only [stream_snoc]
    let h := fun θ ↦ streamUntil active r θ sl tokens gs
    have mh : Measurable h := ih
    have me : Measurable (fun θ ↦ inputStream θ tokens) :=
      Measurable.of_eval fun _ ↦ Measurable.of_eval fun _ ↦ measurable_pi_apply _
    apply Measurable.ite _ _ ih
    · exact (test_meas.comp (me.prodMk mh)) (measurableSet_singleton true)
    apply Measurable.of_eval
    intro t
    apply Measurable.of_eval
    intro i
    have z (site : NormSite s) (k j) : Measurable (fun θ ↦ normalize r θ site (h θ k) j) := by
      simp only [normalize, average]
      fun_prop
    change Measurable (fun θ ↦ h θ t i + _ * rawBranch r g θ sl (h θ) t i)
    apply Measurable.add (by fun_prop)
    apply Measurable.const_mul
    cases g <;> simp only [rawBranch, attention, project, headValue, attend, mlp, affine, relu] <;>
      fun_prop

theorem streamAt_measurable (r : Recipe) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s)
    (gs : List (ResidualGroup s)) : Measurable (fun θ ↦ streamAt r θ sl tokens gs) :=
  stream_measurable (fun _ _ ↦ true) measurable_const r sl tokens gs

private def groupCost (K : ℝ) (T : ℕ) : ResidualGroup s → ℝ
  | .attention _ => T * K ^ 2
  | .mlp _ => 6 * K ^ 3

include test_meas in
/-- Integrated squared distance from c times the original token embedding.
Setting c=1 measures coupled displacement; c=0 gives hidden coordinate mean square. -/
private theorem prefix_bounds (r : Recipe) (v : ℝ≥0) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s)
    (gs : List (ResidualGroup s)) (distinct : gs.Nodup) (t : Fin T) (i : Channel s) (c : ℝ) :
    let q := 1 / depthRatio r s
    let K := (v : ℝ) * r.baseWidth
    let initial := (1 - c) ^ 2 * v
    MeanBounds (standardLaw s r v)
      (fun θ ↦ (streamUntil active r (initialized θ) sl tokens gs t i - c *
          θ (.embed (tokens t) i)) ^ 2)
      initial (initial + q ^ 2 * (gs.map (groupCost K T)).sum) := by
  let μ := standardLaw s r v
  let q := 1 / depthRatio r s
  let K := (v : ℝ) * r.baseWidth
  let start := fun θ : Weights s ↦ θ (.embed (tokens t) i)
  induction gs using List.reverseRecOn with
  | nil =>
    have law := (init_laws s r v (Measure.dirac 1)).1 (.embed (tokens t) i)
    simp [marginal, CompleteP.multiplier] at law
    have h := mean_comp law (mean_affine_sq 0 (1 - c) v)
    have eq (θ : Weights s) : streamUntil active r (initialized θ) sl tokens [] t i - c *
        θ (.embed (tokens t) i) =
        (1 - c) * θ (.embed (tokens t) i) := by dsimp [streamUntil, inputStream, initialized]; ring
    simp only [eq, List.map_nil, List.sum_nil, mul_zero, add_zero]
    simp only [Function.comp_def, zero_add, zero_pow (by decide : 2 ≠ 0)] at h
    exact ⟨h.1, h.2.ge, h.2.le⟩
  | append_singleton gs g ih =>
    obtain ⟨nd, fresh⟩ : gs.Nodup ∧ g ∉ gs := by
      have d := List.nodup_append'.mp distinct
      exact ⟨d.1, fun hg ↦ d.2.2 hg (by simp)⟩
    let x := fun θ ↦ streamUntil active r (initialized θ) sl tokens gs
    let b := fun θ ↦ x θ t i - c * start θ
    let f := fun θ ↦ (streamUntil active r (initialized θ) sl tokens (gs ++ [g]) t i - c *
        start θ) ^ 2
    let cost := q ^ 2 * groupCost K T g
    have prev := ih nd
    have bound := refresh_bounds (marginal (s := s) r v (Measure.dirac 1)) (selects g)
      f (fun θ ↦ b θ ^ 2) (fun θ ↦ b θ ^ 2 + cost)
      (by
        dsimp only [f, start]
        have m := (stream_measurable active test_meas r sl tokens (gs ++ [g])).comp
          measurable_initialized
        fun_prop)
      (fun _ ↦ sq_nonneg _) prev.integrable (prev.integrable.add (integrable_const _)) (by
        intro θ
        let pass := active (inputStream (initialized θ) tokens) (x θ)
        have obs (ζ : Weights s) : f (refresh (selects g) θ ζ) =
            (if pass then (b θ +
                q * rawBranch r g (initialized ζ) sl (x θ) t i) ^ 2 else b θ ^ 2) := by
          have emb : start (refresh (selects g) θ ζ) = start θ :=
              by simp [start, refresh, selects, owner]
          dsimp only [f]
          rw [emb, stream_snoc, stream_frozen active r θ ζ sl tokens g gs fresh, input_frozen]
          have eq := raw_congr r g (initialized (refresh (selects g) θ ζ)) (initialized ζ)
            (fun p hp ↦ @init_congr s (refresh (selects g) θ ζ) ζ p
              (by simp [refresh, selects, hp])) sl (x θ)
          change ((if pass then residualBranch r g _ sl (x θ) else x θ) t i - c * start θ) ^ 2 = _
          split <;> rename_i gate
          rotate_left
          · rfl
          change (x θ t i + q * rawBranch r g _ sl (x θ) t i - c * start θ) ^ 2 = _
          rw [eq]
          dsimp only [b]
          ring
        simp only [obs]
        by_cases gate : pass = true
        rotate_left
        · simp only [ite_eq_right gate]
          have nonneg : 0 ≤ cost := by cases g <;> dsimp [cost, groupCost, K] <;> positivity
          exact ⟨integrable_const _,
              by simp, by simpa using (le_add_of_nonneg_right nonneg : b θ ^ 2 ≤ _)⟩
        simp only [ite_eq_left gate]
        cases g with
        | attention l => exact attention_init_bounds r v l sl (x θ) t i (b θ) q
        | mlp l => exact mlp_init_bounds r v l sl (x θ) t i (b θ) q)
    refine ⟨bound.integrable, prev.lower.trans bound.lower, bound.upper.trans ?_⟩
    rw [integral_add prev.integrable (integrable_const _)]
    simp only [List.map_append, List.map_singleton, List.sum_append, List.sum_singleton,
        integral_const,
      probReal_univ, one_smul, mul_add]
    simpa only [add_assoc] using add_le_add_left prev.upper cost

theorem layerGroups_nodup (ls : List (Layer s)) (distinct : ls.Nodup) : (layerGroups ls).Nodup := by
  induction ls with
  | nil => simp [layerGroups]
  | cons l ls ih =>
    obtain ⟨fresh, nd⟩ := List.nodup_cons.mp distinct
    have tail := ih nd
    simp [layerGroups, List.nodup_cons, List.mem_flatMap, fresh] at ⊢ tail
    exact tail

include test_meas in
/-- Every distinct layer prefix of the model shares one draw of all parameters.
The excess second moment is bounded independently of width. For c=1 this
is a bound on displacement from the *same* input embedding. -/
theorem stopped_init_bounds (r : Recipe) (v : ℝ≥0) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s)
    (ls : List (Layer s)) (distinct : ls.Nodup) (t : Fin T) (c : ℝ) :
    let K := (v : ℝ) * r.baseWidth
    let initial := (1 - c) ^ 2 * v
    MeanBounds (standardLaw s r v)
      (fun θ ↦ meanSquare (fun i ↦ streamUntil active r θ sl tokens (layerGroups ls) t i - c *
          θ (.embed (tokens t) i)))
      initial (initial + ls.length * (1 / depthRatio r s) ^ 2 * (T * K ^ 2 + 6 * K ^ 3)) := by
  let μ := standardLaw s r v
  let K := (v : ℝ) * r.baseWidth
  let N := (Fintype.card (Channel s) : ℝ)
  have hn : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have cost : ((layerGroups ls).map (groupCost K T)).sum = ls.length * (T * K ^ 2 + 6 * K ^ 3) := by
    induction ls with
    | nil => simp [layerGroups]
    | cons l ls ih =>
      simp only [layerGroups, List.flatMap_cons, List.cons_append, List.nil_append, List.map_cons,
        List.sum_cons, groupCost, List.length_cons, Nat.cast_add, Nat.cast_one] at *
      rw [ih (List.nodup_cons.mp distinct).2]
      ring
  let f := fun (i : Channel s) (θ : Weights s) ↦
    (streamUntil active r θ sl tokens (layerGroups ls) t i - c * θ (.embed (tokens t) i)) ^ 2
  have row (i : Channel s) := prefix_bounds active test_meas r v sl tokens (layerGroups ls)
      (layerGroups_nodup ls distinct) t i c
  have ir (i : Channel s) : Integrable (f i) μ := (row i).integrable.congr (by
    filter_upwards [initialized_ae s r v] with θ h
    simp [f, h])
  have ev (i : Channel s) : (∫ θ, f i θ ∂μ) = ∫ θ,
      (streamUntil active r (initialized θ) sl tokens (layerGroups ls) t i - c *
          θ (.embed (tokens t) i)) ^ 2 ∂μ :=
    integral_congr_ae (by filter_upwards [initialized_ae s r v] with θ h; simp [f, h])
  have sumInt := integrable_finsetSum Finset.univ fun i _ ↦ ir i
  change MeanBounds μ (fun θ ↦ (∑ i, f i θ) / N) _ _
  refine ⟨sumInt.div_const _, ?_, ?_⟩
  · rw [integral_div, integral_finsetSum _ (fun i _ ↦ ir i), le_div_iff₀ hn]
    have h := Finset.sum_le_sum (s := Finset.univ) fun i _ ↦ (row i).lower
    simp only [ev]
    simpa only [N, μ, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_comm] using h
  · rw [integral_div, integral_finsetSum _ (fun i _ ↦ ir i), div_le_iff₀ hn]
    have h := Finset.sum_le_sum (s := Finset.univ) fun i _ ↦ (row i).upper
    simp only [ev]
    dsimp only [K] at cost
    simpa only [cost, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, N, μ, mul_comm,
        mul_left_comm, mul_assoc] using h

end JaxHPLean.Transformer
