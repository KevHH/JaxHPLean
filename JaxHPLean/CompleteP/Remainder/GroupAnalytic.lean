/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Remainder.LogitRemainder
public import JaxHPLean.Foundations.AnalyticRates
public import Mathlib.Analysis.SpecialFunctions.Complex.Analytic

/-! Along a whole-group update the finite stack has finitely many analytic
formulas, one for each choice of the active squared-ReLU units. Final LayerNorm
bounds the logit of every such formula on the entire real line. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer
open MeasureTheory Filter Set
variable {s : Shape} {T : ℕ}

private theorem analytic_affine {ι ο : Type*} [Fintype ι] {w : ℝ → ο → ι → ℝ}
    {b : ℝ → ο → ℝ} {x : ℝ → ι → ℝ} {a : ℝ}
    (hw : ∀ i j, AnalyticAt ℝ (fun z ↦ w z i j) a)
    (hb : ∀ i, AnalyticAt ℝ (fun z ↦ b z i) a) (hx : ∀ i, AnalyticAt ℝ (fun z ↦ x z i) a)
    (i : ο) : AnalyticAt ℝ (fun z ↦ affine (w z) (b z) (x z) i) a := by unfold affine; fun_prop

private theorem analytic_sqrt {v : ℝ → ℝ} {a : ℝ} (hv : AnalyticAt ℝ v a) (pos : ∀ z, 0 < v z) :
    AnalyticAt ℝ (fun z ↦ Real.sqrt (v z)) a := by
  have root : (fun z ↦ Real.sqrt (v z)) = fun z ↦ Real.exp (Real.log (v z) * (1 / 2)) := by
    funext z; rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos (pos z)]
  rw [root]
  exact ((hv.log (pos a)).mul analyticAt_const).rexp

private theorem analytic_norm (r : Recipe) {θ : ℝ → Weights s} {x : ℝ → Channel s → ℝ}
    (site : NormSite s)
    {a : ℝ} (hw : ∀ p, AnalyticAt ℝ (fun z ↦ θ z p) a)
    (hx : ∀ i, AnalyticAt ℝ (fun z ↦ x z i) a) (i : Channel s) :
    AnalyticAt ℝ (fun z ↦ normalize r (θ z) site (x z) i) a := by
  let c := fun z i ↦ x z i - average (x z)
  let v := fun z ↦ average (fun j ↦ c z j ^ 2) + r.normEps
  have hc (j) : AnalyticAt ℝ (fun z ↦ c z j) a := by dsimp [c, average]; fun_prop
  have hv : AnalyticAt ℝ v a := by dsimp only [v, average]; fun_prop
  have pos z : 0 < v z := by
    apply add_pos_of_nonneg_of_pos _ r.normEps_pos
    unfold average; positivity
  exact (((hw _).mul (hc i)).div (analytic_sqrt hv pos) (Real.sqrt_pos.mpr (pos a)).ne').add (hw _)

private theorem analytic_attention {θ : ℝ → Weights s} {x : ℝ → Stream s T} {a : ℝ}
    (hw : ∀ p, AnalyticAt ℝ (fun z ↦ θ z p) a)
    (hx : ∀ t i, AnalyticAt ℝ (fun z ↦ x z t i) a) (l : Layer s) (sl : Fin s.heads → ℝ) (t i) :
    AnalyticAt ℝ (fun z ↦ attention (θ z) l sl (x z) t i) a := by
  have proj (p : Projection) (k : Fin T) (j : Channel s) :=
    analytic_affine (fun i j ↦ hw (.attn l p i j)) (fun i ↦ hw (.attnBias l p i)) (hx k) j
  apply analytic_affine (fun i j ↦ hw (.attn l .out i j)) (fun i ↦ hw (.attnBias l .out i))
  intro j
  let score := fun z (k : Fin T) ↦ (∑ d : Fin s.headDim,
    project (θ z) l .query (x z t) (j.1, d) * project (θ z) l .key (x z k) (j.1, d)) /
        (s.headDim : ℝ)
    + sl j.1 * ((k.val : ℝ) - t.val)
  have hs k : AnalyticAt ℝ (fun z ↦ Real.exp (score z k)) a := by
    apply AnalyticAt.rexp
    apply AnalyticAt.add _ analyticAt_const
    apply AnalyticAt.div _ analyticAt_const (by positivity)
    exact Finset.analyticAt_fun_sum _ fun d _ ↦ (proj .query t (j.1, d)).mul (proj .key k (j.1, d))
  exact (Finset.analyticAt_fun_sum _ fun k _ ↦ (hs k).mul (proj .value k j)).div
    (Finset.analyticAt_fun_sum _ fun k _ ↦ hs k) (partition_pos t (score a)).ne'

-- A Boolean mask fixes the branch of each activation at each position.
private def maskedBranch (r : Recipe) (g : ResidualGroup s) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (x : Stream s T) (mask : Fin T → Hidden s → Bool) : Stream s T :=
  match g with
  | .attention l => residualBranch r (.attention l) θ sl x
  | .mlp l => fun t i ↦
    let y := affine (fun j k ↦ θ (.up l j k)) (fun j ↦ θ (.upBias l j))
        (normalize r θ (.mlp l) (x t))
    x t i + (1 / depthRatio r s) * affine (fun i j ↦ θ (.down l i j)) (fun i ↦ θ (.downBias l i))
      (fun j ↦ if mask t j then y j ^ 2 else 0) i

private theorem exists_mask (r : Recipe) (g : ResidualGroup s) (θ : Weights s)
    (sl : Fin s.heads → ℝ)
    (x : Stream s T) : ∃ mask, maskedBranch r g θ sl x mask = residualBranch r g θ sl x := by
  cases g with
  | attention l => exact ⟨fun _ _ ↦ false, rfl⟩
  | mlp l =>
    let y := fun t ↦ affine (fun j k ↦ θ (.up l j k)) (fun j ↦ θ (.upBias l j))
        (normalize r θ (.mlp l) (x t))
    refine ⟨fun t j ↦ decide (0 ≤ y t j), ?_⟩
    have gate t : (fun j ↦ if decide (0 ≤ y t j) then y t j ^ 2 else 0) = fun j ↦
        relu (y t j) ^ 2 := by
      funext j; by_cases h : 0 ≤ y t j
      · simp [h, relu]
      · simp [h, relu, max_eq_right (le_of_not_ge h)]
    funext t i
    exact congrArg (fun v ↦ x t i + (1 / depthRatio r s) *
        affine (fun i j ↦ θ (.down l i j)) (fun i ↦ θ (.downBias l i)) v i) (gate t)

private theorem analytic_mask (r : Recipe) {θ : ℝ → Weights s} {x : ℝ → Stream s T} {a : ℝ}
    (hw : ∀ p, AnalyticAt ℝ (fun z ↦ θ z p) a) (hx : ∀ t i, AnalyticAt ℝ (fun z ↦ x z t i) a)
    (g : ResidualGroup s) (sl : Fin s.heads → ℝ) (mask : Fin T → Hidden s → Bool) (t i) :
    AnalyticAt ℝ (fun z ↦ maskedBranch r g (θ z) sl (x z) mask t i) a := by
  cases g with
  | attention l => exact (hx t i).add (analyticAt_const.mul
      (analytic_attention hw (fun k ↦ analytic_norm r (.attention l) hw (hx k)) l sl t i))
  | mlp l =>
    apply (hx t i).add; apply analyticAt_const.mul
    apply analytic_affine (fun i j ↦ hw (.down l i j)) (fun i ↦ hw (.downBias l i))
    intro j
    cases mask t j <;> simp only [Bool.false_eq_true, ite_false, ite_true]
    · exact analyticAt_const
    · exact (analytic_affine (fun j k ↦ hw (.up l j k)) (fun j ↦ hw (.upBias l j))
        (analytic_norm r (.mlp l) hw (hx t)) j).pow 2

/-- Every parameter on the line admits an analytic stream formula. The finite
collection may include masks that the true network never visits. -/
private theorem stream_cover (r : Recipe) {θ : ℝ → Weights s}
    (hw : ∀ a p, AnalyticAt ℝ (fun z ↦ θ z p) a)
    (sl : Fin s.heads → ℝ) (tok : Fin T → Token s) (gs : List (ResidualGroup s)) :
    ∃ C : Finset (ℝ → Stream s T),
      (∀ X ∈ C, ∀ a t i, AnalyticAt ℝ (fun z ↦ X z t i) a) ∧
      ∀ a, ∃ X ∈ C, X a = streamAt r (θ a) sl tok gs := by
  classical
  induction gs using List.reverseRecOn with
  | nil =>
    exact ⟨{fun a t i ↦ θ a (.embed (tok t) i)}, fun X h ↦ by
      simp only [Finset.mem_singleton] at h; subst X; exact fun a t i ↦ hw a (.embed (tok t) i),
      fun a ↦ ⟨_, Finset.mem_singleton_self _, rfl⟩⟩
  | append_singleton gs g ih =>
    obtain ⟨C, analytic, cover⟩ := ih
    let lift := fun (X : ℝ → Stream s T) (m : Fin T → Hidden s → Bool) (a : ℝ) ↦
        maskedBranch r g (θ a) sl (X a) m
    refine ⟨C.biUnion (fun X ↦ Finset.univ.image (lift X)), ?_, ?_⟩
    · intro Y hY
      obtain ⟨X, hX, hY⟩ := Finset.mem_biUnion.mp hY
      obtain ⟨m, _, rfl⟩ := Finset.mem_image.mp hY
      exact fun a ↦ analytic_mask r (hw a) (analytic X hX a) g sl m
    · intro a
      obtain ⟨X, hX, eq⟩ := cover a
      obtain ⟨m, hm⟩ := exists_mask r g (θ a) sl (X a)
      exact ⟨lift X m, Finset.mem_biUnion.mpr ⟨X, hX,
          Finset.mem_image.mpr ⟨m, Finset.mem_univ _, rfl⟩⟩, by
        simp only [streamAt, List.foldl_append, List.foldl_cons, List.foldl_nil]
        exact hm.trans (congrArg (residualBranch r g (θ a) sl) eq)⟩

/-- For any whole residual-group update, a nonzero initial slope in a
pairwise logit margin forces a genuine Taylor remainder outside isolated
rates, even across changes of squared-ReLU activation pattern. -/
theorem group_margin_remainder (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ)
    (tok : Fin T → Token s) (t : Fin T) (u w : Token s) (g : ResidualGroup s) :
    let path := groupPath g θ next
    let f := fun a ↦ logits r (path a) sl tok t u - logits r (path a) sl tok t w
    deriv f 0 ≠ 0 → ∀ᶠ a in codiscreteWithin (univ : Set ℝ), f a ≠ f 0 + a * deriv f 0 := by
  intro path f nz
  let gs := layerGroups (s := s) (List.finRange _)
  have hw a p : AnalyticAt ℝ (fun z ↦ path z p) a := by
    by_cases hp : owner p =
        some g <;> simp only [path, groupPath, hp, ite_true, ite_false] <;> fun_prop
  obtain ⟨C, analytic, cover⟩ := stream_cover r hw sl tok gs
  let bias := fun v ↦ average fun i ↦ θ (.readout v i) * θ (.shift .final i)
  let read := fun (v : Token s) (x : Channel s → ℝ) ↦
    (r.baseWidth : ℝ) * (LayerNorm.score r.normEps (effectiveReadout θ v) x + bias v)
  have actual a v : logits r (path a) sl tok t v = read v (streamAt r (path a) sl tok gs t) := by
    rw [logit_eq_score]; rfl
  have B : 0 ≤ (r.baseWidth : ℝ) := by positivity
  let cap := fun v ↦ Real.sqrt (LayerNorm.cov (effectiveReadout θ v) (effectiveReadout θ v))
  have branch (X) (hX : X ∈ C) :
      ∀ᶠ a in codiscreteWithin (univ : Set ℝ), read u (X a t) - read w (X a t) ≠ f 0 + a *
          deriv f 0 := by
    have ax v a : AnalyticAt ℝ (fun z ↦ read v (X z t)) a := by
      let V := fun z ↦ LayerNorm.cov (X z t) (X z t) + r.normEps
      have entries := analytic X hX a t
      have hc i : AnalyticAt ℝ (fun z ↦ LayerNorm.center (X z t) i) a := by
        dsimp only [LayerNorm.center, average]; fun_prop
      have hv : AnalyticAt ℝ V a := by dsimp only [V, LayerNorm.cov, average]; fun_prop
      have pos z : 0 < V z := add_pos_of_nonneg_of_pos (LayerNorm.cov_self_nonneg _) r.normEps_pos
      apply analyticAt_const.mul; apply AnalyticAt.add _ analyticAt_const
      apply AnalyticAt.div _ (analytic_sqrt hv pos) (Real.sqrt_pos.mpr (pos a)).ne'
      dsimp only [LayerNorm.cov, average]; fun_prop
    apply analytic_ne_line (M := (r.baseWidth : ℝ) * (cap u + bias u) - (r.baseWidth : ℝ) *
        (-cap w + bias w))
      (fun a _ ↦ (ax u a).sub (ax w a)) _ _ nz
    intro a
    have upper := (abs_le.mp (LayerNorm.score_bound r.normEps_pos (effectiveReadout θ u) (X a t))).2
    have lower := (abs_le.mp (LayerNorm.score_bound r.normEps_pos (effectiveReadout θ w) (X a t))).1
    exact sub_le_sub (mul_le_mul_of_nonneg_left (add_le_add upper le_rfl) B)
      (mul_le_mul_of_nonneg_left (add_le_add lower le_rfl) B)
  filter_upwards [C.eventually_all.mpr branch] with a all
  obtain ⟨X, hX, h⟩ := cover a
  change logits r (path a) sl tok t u - logits r (path a) sl tok t w ≠ _
  rw [actual, actual, ← h]
  exact all X hX

/-- A rate fixed before the draw gives a nonzero margin error whenever the
chosen training direction has nonzero slope. No assumptions on independence
between the update direction and the initial parameters are needed. -/
theorem ae_group_margin_remainder (r : Recipe) (μ : Measure (Weights s)) [IsFiniteMeasure μ]
    (next : Weights s → Weights s) (hn : Continuous next) (sl : Fin s.heads → ℝ)
    (tok : Fin T → Token s) (t : Fin T) (u w : Token s) (g : ResidualGroup s) :
    ∀ᵐ a : ℝ ∂volume, ∀ᵐ θ ∂μ, let path := groupPath g θ (next θ)
      let f := fun z ↦ logits r (path z) sl tok t u - logits r (path z) sl tok t w
      deriv f 0 ≠ 0 → f a ≠ f 0 + a * deriv f 0 := by
  let path := fun (θ : Weights s) ↦ groupPath g θ (next θ)
  let f := fun θ z ↦ logits r (path θ z) sl tok t u - logits r (path θ z) sl tok t w
  have cp : Continuous (Function.uncurry path) := by
    apply continuous_pi; intro p
    by_cases hp : owner p =
        some g <;> simp only [Function.uncurry, path, groupPath, hp, ite_true, ite_false]
    · exact ((continuous_apply p).comp continuous_fst).add (continuous_snd.mul
        (((continuous_apply p).comp (hn.comp continuous_fst)).sub
          ((continuous_apply p).comp continuous_fst)))
    · exact (continuous_apply p).comp continuous_fst
  have logits' j := logits_contDiff (s := s) (θ := id) r (fun p ↦ contDiff_apply _ _ p) sl tok t j
  have cont : Continuous (Function.uncurry f) :=
      ((logits' u).continuous.sub (logits' w).continuous).comp cp
  let A := {θ | deriv (f θ) 0 ≠ 0}
  have measurable : MeasurableSet A := (measurableSet_eq_fun
    ((measurable_deriv_with_param cont).comp
      (measurable_id.prodMk (measurable_const (a := (0 : ℝ))))) measurable_const).compl
  have slices := (ae_restrict_mem (μ := μ) measurable).mono fun θ h ↦
    group_margin_remainder r θ (next θ) sl tok t u w g h
  exact (ae_rate_remainder cont slices).mono fun _ h ↦ (ae_restrict_iff' measurable).mp h

end JaxHPLean.Transformer
