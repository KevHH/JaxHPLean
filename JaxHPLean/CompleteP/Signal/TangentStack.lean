/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Signal.BranchTangent

/-! Mean-square stability of the Jacobian of a one-token residual stack.
Weights come from one full-model initialization and the incoming state may
depend on all parameters outside the traversed branches. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter
open scoped NNReal Topology
variable {s : Shape}
/-- A residual-stream vector together with a direction at it: what `transport` carries through
the residual branches. -/
abbrev State (s : Shape) := (Channel s → ℝ) × (Channel s → ℝ)

/-- Advance the actual stream and its derivative in the same weights. -/
def advance (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ) (z : State s)
    (g : ResidualGroup s) : State s :=
  let x := residualBranch r g (initialized θ) sl (fun _ : Fin 1 ↦ z.1) 0
  (x, fun i ↦ z.2 i + (1 / depthRatio r s) * rawTangent r g θ z.1 z.2 i)

/-- Run the residual branches `gs` on one token from the stream `x`, at initialized weights, and
carry the direction `u` along by each branch's input derivative. The second component is the
Jacobian of these branches applied to `u` (`transport_linear`). -/
def transport (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ) (x u : Channel s → ℝ)
    (gs : List (ResidualGroup s)) := gs.foldl (advance r θ sl) (x, u)

private theorem measurable_advance (r : Recipe) (sl : Fin s.heads → ℝ) (g : ResidualGroup s) :
    Measurable (fun z : Weights s × State s ↦ advance r z.1 sl z.2 g) := by
  apply Measurable.prodMk
  · have cm := (continuous_residualBranch (T := 1) r g sl).measurable
    have ins : Measurable (fun z : Weights s × State s ↦
        (initialized z.1, fun _ : Fin 1 ↦ z.2.1)) :=
      (measurable_initialized.comp measurable_fst).prodMk (Measurable.of_eval fun _ ↦
          measurable_fst.comp measurable_snd)
    exact (measurable_pi_apply 0).comp (cm.comp ins)
  · apply Measurable.of_eval; intro i
    cases g <;> dsimp only [advance, rawTangent, innerTangent, outputRow, LayerNorm.push,
      LayerNorm.cov, LayerNorm.center, normalize, average, relu, initialized] <;> fun_prop

theorem transport_measurable (r : Recipe) (sl : Fin s.heads → ℝ) {x u : Weights s → Channel s → ℝ}
    (mx : Measurable x) (mu : Measurable u) (gs : List (ResidualGroup s)) :
    Measurable (fun θ ↦ transport r θ sl (x θ) (u θ) gs) := by
  induction gs using List.reverseRecOn with
  | nil => exact mx.prodMk mu
  | append_singleton gs g ih =>
    simp only [transport, List.foldl_append, List.foldl_cons, List.foldl_nil]
    exact (measurable_advance r sl g).comp (measurable_id.prodMk ih)

private theorem advance_congr (r : Recipe) (θ ζ : Weights s) (sl : Fin s.heads → ℝ)
    (g : ResidualGroup s)
    (same : ∀ p, owner p = some g → θ p = ζ p) (z : State s) :
    advance r θ sl z g = advance r ζ sl z g := by
  have cl (p : Parameter s) (hp : owner p = some g) : initialized θ p = initialized ζ p := by
    cases p <;> first | rfl | exact same _ hp
  have raw := raw_congr r g (initialized θ) (initialized ζ) cl sl (fun _ : Fin 1 ↦ z.1)
  apply Prod.ext
  · funext i
    change z.1 i + _ * rawBranch r g (initialized θ) sl (fun _ : Fin 1 ↦ z.1) 0 i = _
    rw [raw]; rfl
  · funext i
    change z.2 i + _ * rawTangent r g θ z.1 z.2 i = z.2 i + _ * rawTangent r g ζ z.1 z.2 i
    cases g with
    | attention l =>
      simp only [rawTangent, innerTangent, outputRow, fun a b ↦ same (.attn l .out a b) rfl,
        fun a b ↦ same (.attn l .value a b) rfl]
    | mlp l => simp only [rawTangent, innerTangent, outputRow, fun a b ↦ same (.up l a b) rfl,
      fun a b ↦ same (.down l a b) rfl]

/-- The directional transport reads only the groups it traverses. -/
theorem transport_congr (r : Recipe) (sl : Fin s.heads → ℝ) (θ ζ : Weights s)
    (gs : List (ResidualGroup s))
    (eq : ∀ g ∈ gs, ∀ p, owner p = some g → θ p = ζ p) (x u : Channel s → ℝ) :
    transport r θ sl x u gs = transport r ζ sl x u gs :=
  List.foldl_ext _ _ (x, u) fun z g mem ↦ advance_congr r θ ζ sl g (eq g mem) z

private theorem transport_frozen (r : Recipe) (sl : Fin s.heads → ℝ) (g : ResidualGroup s)
    (x : Weights s → Channel s → ℝ) (u : Channel s → ℝ) (gs : List (ResidualGroup s))
    (source : Ignores {p | owner p = some g} x) (fresh : g ∉ gs) :
    Ignores {p | owner p = some g} (fun θ ↦ transport r θ sl (x θ) u gs) := by
  induction gs using List.reverseRecOn with
  | nil => exact fun θ ζ agree ↦ congrArg (fun z ↦ (z, u)) (source θ ζ agree)
  | append_singleton gs h ih =>
    obtain ⟨past, ne⟩ : g ∉ gs ∧ g ≠ h := by simpa using fresh
    intro θ ζ agree
    dsimp only
    simp only [transport, List.foldl_append, List.foldl_cons, List.foldl_nil]
    have prev := ih past θ ζ agree
    change advance r θ sl (transport r θ sl (x θ) u gs) h =
        advance r ζ sl (transport r ζ sl (x ζ) u gs) h
    dsimp only at prev
    rw [prev]
    exact advance_congr r θ ζ sl h (fun p hp ↦ agree p (by simp [hp, ne.symm])) _

private theorem tangentCost_nonneg (r : Recipe) (v : ℝ≥0) (g : ResidualGroup s) : 0 ≤
    tangentCost r v g := by
  cases g <;> dsimp [tangentCost] <;> positivity [r.normEps_pos]

/-- The product over the branches `gs` of `1 + tangentCost / D²`, with `D` the depth ratio. It
bounds how much the transported direction's mean square can grow (`transport_bounds`). -/
def factor (r : Recipe) (v : ℝ≥0) (gs : List (ResidualGroup s)) :=
  (gs.map (fun g ↦ 1 + (1 / depthRatio r s) ^ 2 * tangentCost r v g)).prod

/-- A bound for each transported coordinate relative to an arbitrary fixed
reference. Choosing c = u i gives drift from the skip derivative. -/
theorem transport_bounds (r : Recipe) (v : ℝ≥0) (sl : Fin s.heads → ℝ)
    {x : Weights s → Channel s → ℝ}
    (mx : Measurable x) (u : Channel s → ℝ) (gs : List (ResidualGroup s)) (nd : gs.Nodup)
    (outside : ∀ g ∈ gs, Ignores {p | owner p = some g} x) (i : Channel s) (c : ℝ) :
    MeanBounds (standardLaw s r v) (fun θ ↦ ((transport r θ sl (x θ) u gs).2 i - c) ^ 2)
      ((u i - c) ^ 2) ((u i - c) ^ 2 + (factor r v gs - 1) * meanSquare u) := by
  let μ := standardLaw s r v
  let q := 1 / depthRatio r s
  induction gs using List.reverseRecOn generalizing i c with
  | nil =>
    simp only [factor, List.map_nil, List.prod_nil, sub_self, zero_mul, add_zero, transport,
      List.foldl_nil]
    exact ⟨integrable_const _, by simp, by simp⟩
  | append_singleton gs g ih =>
    obtain ⟨nd', fresh⟩ : gs.Nodup ∧ g ∉ gs :=
      ⟨(List.nodup_append'.mp nd).1, fun h ↦ (List.nodup_append'.mp nd).2.2 h (by simp)⟩
    have prev := ih nd' (fun h hg ↦ outside h (List.mem_append_left _ hg))
    let F := factor r v gs
    let C := tangentCost r v g
    let st := fun θ ↦ transport r θ sl (x θ) u gs
    let b := fun θ ↦ (st θ).2 i - c
    let E := fun θ ↦ meanSquare (st θ).2
    let N := (Fintype.card (Channel s) : ℝ)
    have np : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
    have row (j) : MeanBounds μ (fun θ ↦ ((st θ).2 j) ^ 2) ((u j) ^ 2)
        ((u j) ^ 2 + (F - 1) * meanSquare u) := by
      simpa only [sub_zero] using prev j 0
    have ie : Integrable E μ := (integrable_finsetSum Finset.univ fun j _ ↦
        (row j).integrable).div_const _
    have eupper : (∫ θ, E θ ∂μ) ≤ F * meanSquare u := by
      simp only [E, meanSquare, average, integral_div,
          integral_finsetSum _ (fun j _ ↦ (row j).integrable)]
      apply (div_le_div_of_nonneg_right (Finset.sum_le_sum (s := Finset.univ) (fun j _ ↦
          (row j).upper)) np.le).trans_eq
      simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      change (∑ j, u j ^ 2 + N * ((F - 1) * meanSquare u)) / N = _
      rw [add_div, mul_div_cancel_left₀ _ np.ne']
      change meanSquare u + _ = F * meanSquare u
      ring
    let f := fun θ ↦ ((transport r θ sl (x θ) u (gs ++ [g])).2 i - c) ^ 2
    have ms := transport_measurable r sl mx (u := fun _ ↦ u) measurable_const (gs ++ [g])
    have meas : Measurable f :=
        (((measurable_pi_apply i).comp (measurable_snd.comp ms)).sub measurable_const).pow_const 2
    let pick := fun p ↦ decide (owner p = some g)
    have freeze (θ ζ) : st (refresh pick θ ζ) = st θ :=
        transport_frozen r sl g x u gs (outside g (by simp)) fresh _ _
      (by intro p hp; simp only [Set.mem_ofPred_eq] at hp; simp [refresh, pick, hp])
    have cost : 0 ≤ q ^ 2 * C := mul_nonneg (sq_nonneg _) (tangentCost_nonneg ..)
    have h := refresh_bounds (marginal (s := s) r v (Measure.dirac 1)) pick f
      (fun θ ↦ b θ ^ 2) (fun θ ↦ b θ ^ 2 + (q ^ 2 * C) * E θ) meas (fun _ ↦ sq_nonneg _)
      (prev i c).integrable ((prev i c).integrable.add (ie.const_mul _)) (by
        intro θ
        have eq (ζ : Weights s) : f (refresh pick θ ζ) =
            (b θ + q * rawTangent r g ζ (st θ).1 (st θ).2 i) ^ 2 := by
          simp only [f, transport, List.foldl_append, List.foldl_cons, List.foldl_nil]
          change ((advance r (refresh pick θ ζ) sl (st (refresh pick θ ζ)) g).2 i - c) ^ 2 = _
          rw [freeze, advance_congr r _ ζ sl g (fun p hp ↦ by simp [refresh, pick, hp])]
          dsimp only [advance, b, q]; ring
        simp only [eq]
        exact rawTangent_bounds r v g (st θ).1 (st θ).2 i (b θ) q)
    refine ⟨h.integrable, (prev i c).lower.trans h.lower, h.upper.trans ?_⟩
    rw [integral_add (prev i c).integrable (ie.const_mul _), integral_const_mul]
    apply (add_le_add (prev i c).upper (mul_le_mul_of_nonneg_left eupper cost)).trans_eq
    simp only [factor, List.map_append, List.map_singleton, List.prod_append, List.prod_singleton,
        F, q, C]; ring

/-- The one-token forward map of a list of actual residual branches. -/
def blockMap (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ) (gs : List (ResidualGroup s))
    (x : Channel s → ℝ) :=
  gs.foldl (fun y g ↦ residualBranch r g θ sl (fun _ : Fin 1 ↦ y) 0) x

theorem transport_fst (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (gs : List (ResidualGroup s))
    (x u : Channel s → ℝ) : (transport r θ sl x u gs).1 = blockMap r (initialized θ) sl gs x := by
  induction gs using List.reverseRecOn with
  | nil => rfl
  | append_singleton gs g ih =>
    simp only [transport, blockMap, List.foldl_append, List.foldl_cons, List.foldl_nil,
        advance] at ih ⊢
    rw [ih]

private theorem contDiff_raw_input (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (g : ResidualGroup s) (i : Channel s) :
    ContDiff ℝ 1 (fun y : Channel s → ℝ ↦
        rawBranch r g (initialized θ) sl (fun _ : Fin 1 ↦ y) 0 i) := by
  have n (site : NormSite s) (j : Channel s) :=
    contDiff_normalize (θ := fun _ : Channel s → ℝ ↦ initialized θ) r (fun _ ↦ contDiff_const)
      site (fun k ↦ contDiff_apply _ _ k) j
  cases g with
  | mlp l =>
    exact contDiff_mlp (θ := fun _ ↦ initialized θ) (fun _ ↦ contDiff_const) l (n (.mlp l)) i
  | attention l =>
    exact contDiff_attention (θ := fun _ ↦ initialized θ) (fun _ ↦ contDiff_const) l sl
      (fun _ ↦ n (.attention l)) (0 : Fin 1) i

private theorem raw_path (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ) (g : ResidualGroup s)
    {x : ℝ → Channel s → ℝ} {u : Channel s → ℝ} {a : ℝ} (dx : HasDerivAt x u a) (i : Channel s) :
    HasDerivAt (fun t ↦ rawBranch r g (initialized θ) sl (fun _ : Fin 1 ↦ x t) 0 i)
      (rawTangent r g θ (x a) u i) a := by
  let f := fun y : Channel s → ℝ ↦ rawBranch r g (initialized θ) sl (fun _ : Fin 1 ↦ y) 0 i
  have smooth : ContDiff ℝ 1 f := contDiff_raw_input r θ sl g i
  let line := fun z : ℝ ↦ fun k ↦ x a k + z * u k
  have dl : HasDerivAt line u 0 :=
    hasDerivAt_pi.mpr fun k ↦
        by simpa [line] using (((hasDerivAt_id (0 : ℝ)).mul_const (u k)).const_add (x a k))
  have at0 : line 0 = x a := by simp [line]
  have D := (smooth.differentiable (by decide) (x a)).hasFDerivAt
  have d₀ : HasFDerivAt f (fderiv ℝ f (x a)) (line 0) := at0.symm ▸ D
  have eq := (d₀.comp_hasDerivAt 0 dl).unique (rawTangent_deriv r g θ sl (x a) u i)
  exact eq ▸ D.comp_hasDerivAt a dx

/-- The transported vector is the derivative of the composed block map
along any differentiable incoming path, including a perturbation at an interior cut. -/
theorem transport_deriv (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (gs : List (ResidualGroup s))
    {x : ℝ → Channel s → ℝ} {u : Channel s → ℝ} {a : ℝ} (dx : HasDerivAt x u a) :
    HasDerivAt (fun t ↦ blockMap r (initialized θ) sl gs (x t))
        (transport r θ sl (x a) u gs).2 a := by
  induction gs using List.reverseRecOn with
  | nil => exact dx
  | append_singleton gs g ih =>
    let v := (transport r θ sl (x a) u gs).2
    let y := fun t ↦ blockMap r (initialized θ) sl gs (x t)
    apply hasDerivAt_pi.mpr; intro i
    have raw := raw_path r θ sl g (show HasDerivAt y v a from ih) i
    have h := (hasDerivAt_pi.mp ih i).add (raw.const_mul (1 / depthRatio r s))
    simp only [blockMap, transport, List.foldl_append, List.foldl_cons, List.foldl_nil, advance,
        residualBranch]
    change HasDerivAt (fun t ↦ y t i + (1 / depthRatio r s) *
        rawBranch r g (initialized θ) sl (fun _ : Fin 1 ↦ y t) 0 i)
      (v i + (1 / depthRatio r s) * rawTangent r g θ (transport r θ sl (x a) u gs).1 v i) a
    rw [transport_fst]
    exact h

/-- The larger of the per-branch costs `tangentCost` of attention and of the MLP,
`max (K², 48 K³) / ε` with `K = v N₀`. -/
def maxCost (r : Recipe) (v : ℝ≥0) :=
  let K := (v : ℝ) * r.baseWidth
  max (K ^ 2) (48 * K ^ 3) / r.normEps

/-- The transported direction agrees with the derivative as a linear map.
This lets a random prefix perturb several bias coordinates together. -/
theorem transport_linear (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (gs : List (ResidualGroup s)) (x u : Channel s → ℝ) :
    (transport r θ sl x u gs).2 = fderiv ℝ (blockMap r (initialized θ) sl gs) x u := by
  have smooth (j : Channel s) : ContDiff ℝ 1 (fun y ↦ blockMap r (initialized θ) sl gs y j) := by
    induction gs using List.reverseRecOn generalizing j with
    | nil => exact contDiff_apply _ _ j
    | append_singleton gs g ih =>
      let z := blockMap r (initialized θ) sl gs
      have dz : ContDiff ℝ 1 z := contDiff_pi.mpr ih
      have raw := (contDiff_raw_input r θ sl g j).comp dz
      simp only [blockMap, List.foldl_append, List.foldl_cons, List.foldl_nil]
      exact (ih j).add (contDiff_const.mul raw)
  have ds := ((contDiff_pi.mpr smooth).differentiable (by decide) x).hasFDerivAt
  let line := fun a : ℝ ↦ fun k ↦ x k + a * u k
  have dl : HasDerivAt line u 0 := hasDerivAt_pi.mpr fun k ↦ by
    simpa [line] using (((hasDerivAt_id (0 : ℝ)).mul_const (u k)).const_add (x k))
  have origin : line 0 = x := by simp [line]
  have d₀ : HasFDerivAt (blockMap r (initialized θ) sl gs)
      (fderiv ℝ (blockMap r (initialized θ) sl gs) x) (line 0) := origin.symm ▸ ds
  simpa only [origin] using (transport_deriv r θ sl gs dl).unique (d₀.comp_hasDerivAt 0 dl)

/-- The mean squared departure from the identity Jacobian, relative to the
incoming direction's mean square, has a width-independent O(1/L) bound for any
suffix containing at most the model's 2L residual branches. -/
theorem jacobian_drift (r : Recipe) (v : ℝ≥0) (sl : Fin s.heads → ℝ) {x : Weights s → Channel s → ℝ}
    (mx : Measurable x) (u : Channel s → ℝ) (gs : List (ResidualGroup s)) (nd : gs.Nodup)
    (outside : ∀ g ∈ gs, Ignores {p | owner p = some g} x)
        (length : gs.length ≤ 2 * (s.layers : ℕ)) :
    MeanBounds (standardLaw s r v)
      (fun θ ↦ meanSquare (fun i ↦ (transport r θ sl (x θ) u gs).2 i - u i)) 0
      ((Real.exp (2 * r.baseDepth ^ 2 * maxCost r v / (s.layers : ℝ)) - 1) * meanSquare u) := by
  let μ := standardLaw s r v
  let C := maxCost r v
  let q := 1 / depthRatio r s
  have hc : 0 ≤ C := by
    dsimp [C, maxCost]
    apply div_nonneg ((sq_nonneg _).trans (le_max_left ..)) r.normEps_pos.le
  have cmp (g : ResidualGroup s) : tangentCost r v g ≤ C := by
    cases g <;> apply div_le_div_of_nonneg_right _ r.normEps_pos.le
    · exact le_max_left ..
    · exact le_max_right ..
  have factors (ws : List (ResidualGroup s)) : factor r v ws ≤
      (Real.exp (q ^ 2 * C)) ^ ws.length := by
    induction ws with
    | nil => simp [factor]
    | cons g ws ih =>
      have one : 1 + q ^ 2 * tangentCost r v g ≤ Real.exp (q ^ 2 * C) := by
        linarith only [mul_le_mul_of_nonneg_left (cmp g) (sq_nonneg q),
            Real.add_one_le_exp (q ^ 2 * C)]
      simp only [factor, List.map_cons, List.prod_cons, List.length_cons,
          pow_succ' (Real.exp (q ^ 2 * C)) ws.length]
      have pos : 0 ≤ 1 + q ^ 2 * tangentCost r v g := by
        linarith [mul_nonneg (sq_nonneg q) (tangentCost_nonneg r v g)]
      exact (mul_le_mul_of_nonneg_left ih pos).trans
        (mul_le_mul_of_nonneg_right one (by positivity))
  have expBound : factor r v gs ≤ Real.exp (2 * r.baseDepth ^ 2 * C / (s.layers : ℝ)) := by
    have fac := factors gs
    rw [← Real.exp_natCast_mul] at fac
    apply fac.trans (Real.exp_le_exp.mpr ?_)
    have len : (gs.length : ℝ) ≤ 2 * (s.layers : ℝ) := by exact_mod_cast length
    apply (mul_le_mul_of_nonneg_right len (mul_nonneg (sq_nonneg q) hc)).trans_eq
    dsimp [q, depthRatio]; field_simp
  let X := fun (i : Channel s) θ ↦ ((transport r θ sl (x θ) u gs).2 i - u i) ^ 2
  have h (i) := transport_bounds r v sl mx u gs nd outside i (u i)
  have int : Integrable (fun θ ↦ meanSquare (fun i ↦ (transport r θ sl (x θ) u gs).2 i -
      u i)) μ :=
    (integrable_finsetSum Finset.univ (fun i _ ↦ (h i).integrable)).div_const _
  refine ⟨int, integral_nonneg (fun _ ↦ by unfold meanSquare average; positivity), ?_⟩
  simp only [meanSquare, average, integral_div, integral_finsetSum _ (fun i _ ↦ (h i).integrable)]
  have bound (i) : (∫ θ, X i θ ∂μ) ≤ (Real.exp (2 * r.baseDepth ^ 2 * C / (s.layers : ℝ)) - 1) *
      meanSquare u := by
    apply (h i).upper.trans
    simpa only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_add] using
      mul_le_mul_of_nonneg_right (sub_le_sub_right expBound 1)
          (by unfold meanSquare average; positivity : 0 ≤ meanSquare u)
  apply (div_le_div_of_nonneg_right (Finset.sum_le_sum (s := Finset.univ) fun i _ ↦ bound i)
    (Nat.cast_nonneg (α := ℝ) (Fintype.card (Channel s)))).trans_eq
  simp [meanSquare, average, C]

/-- The starting perturbation may depend arbitrarily on earlier layers.
Condition jointly on the arriving state and direction before resampling
the suffix. The bound needs only finite expected mean square of the perturbation. -/
theorem jacobian_drift_fresh_direction (r : Recipe) (v : ℝ≥0) (sl : Fin s.heads → ℝ)
    (x d : Weights s → Channel s → ℝ) (mx : Measurable x) (md : Measurable d)
    (gs : List (ResidualGroup s)) (nd : gs.Nodup) (len : gs.length ≤ 2 * (s.layers : ℕ))
    (freshX : Ignores {p | ∃ g ∈ gs, owner p = some g} x)
    (freshD : Ignores {p | ∃ g ∈ gs, owner p = some g} d)
    (meanSquareInt : Integrable (fun θ ↦ meanSquare (d θ)) (standardLaw s r v)) :
    let Δ := Real.exp (2 * r.baseDepth ^ 2 * maxCost r v / (s.layers : ℝ)) - 1
    MeanBounds (standardLaw s r v)
      (fun θ ↦ meanSquare ((transport r θ sl (x θ) (d θ) gs).2 - d θ)) 0
      (Δ * ∫ θ, meanSquare (d θ) ∂standardLaw s r v) := by
  classical
  let pick := fun p : Parameter s ↦ decide (∃ g ∈ gs, owner p = some g)
  let Δ := Real.exp (2 * r.baseDepth ^ 2 * maxCost r v / (s.layers : ℝ)) - 1
  let obs := fun θ ↦ meanSquare ((transport r θ sl (x θ) (d θ) gs).2 - d θ)
  have mz := (transport_measurable r sl mx md gs).snd.sub md
  have mo : Measurable obs :=
    (Finset.measurable_sum _ fun j _ ↦ (((measurable_pi_apply j).comp mz).pow_const 2)).div_const _
  have joint := refresh_bounds (marginal (s := s) r v (Measure.dirac 1)) pick obs
    (fun _ ↦ 0) (fun θ ↦ Δ * meanSquare (d θ)) mo (fun _ ↦
        div_nonneg (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _) (Nat.cast_nonneg _))
    (integrable_const _) (meanSquareInt.const_mul _) (by
      intro θ
      have frozen (ζ) (p : Parameter s) (outside : p ∉ {p | ∃ g ∈ gs, owner p = some g}) :
          refresh pick θ ζ p = θ p := by
        simp only [Set.mem_ofPred_eq] at outside
        simp [refresh, pick, outside]
      have eq (ζ) : obs (refresh pick θ ζ) = meanSquare ((transport r ζ sl (x θ) (d θ) gs).2 -
          d θ) := by
        dsimp only [obs]
        rw [freshX _ _ (frozen ζ), freshD _ _ (frozen ζ)]
        rw [transport_congr r sl _ ζ gs (fun g hg p own ↦
            by simp [refresh, pick, show ∃ k ∈ gs, owner p = some k from ⟨g, hg, own⟩])]
      rw [show (fun ζ ↦ obs (refresh pick θ ζ)) =
        (fun ζ ↦ meanSquare ((transport r ζ sl (x θ) (d θ) gs).2 - d θ)) from funext eq]
      exact jacobian_drift r v sl (x := fun _ ↦ x θ) measurable_const (d θ) gs nd
          (fun _ _ _ _ _ ↦ rfl) len)
  simpa only [integral_zero, integral_const_mul] using joint

end JaxHPLean.Transformer.BranchSignal
