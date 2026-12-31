/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.GroupResponse
public import JaxHPLean.CompleteP.Signal.StepBounds
public import JaxHPLean.CompleteP.Probability.GaussianOperator

/-! Finite Taylor errors for the squared-ReLU MLP, including gate changes.
Partitioning the 4N hidden units into four N-wide groups lets us use the
same Gaussian operator estimate in both directions. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open GaussianMatrix Finset
variable {s : Shape}

/-- The `4N` hidden units of an MLP as four blocks of `N`: `(b, i)` is unit `i` of block `b`. -/
def hiddenIndex (s : Shape) : Fin 4 × Channel s ≃ Hidden s :=
  (Equiv.prodAssoc _ _ _).symm.trans
    ((finProdFinEquiv.prodCongr (Equiv.refl _)).trans finProdFinEquiv)

/-- The parameter at entry `ij` of block `b` of the MLP at layer `l`: of the up matrix
(hidden row, channel column) when `up`, else of the down matrix (channel row, hidden column). -/
def mlpAddress (l : Layer s) (up : Bool) (b : Fin 4) (ij : Channel s × Channel s) : Parameter s :=
  if up then .up l (hiddenIndex s (b, ij.1)) ij.2 else .down l ij.1 (hiddenIndex s (b, ij.2))

/-- Block `b` of the up (when `up`) or down matrix of the MLP at layer `l`, read from `θ` as an
`N × N` matrix. -/
def mlpMatrix (θ : Weights s) (l : Layer s) (up : Bool) (b : Fin 4) := θ ∘ mlpAddress l up b

/-- Taylor's quadratic error bound holds on both sides of zero and for a
step that crosses zero. -/
theorem reluSq_error (y h : ℝ) : |relu (y + h) ^ 2 - relu y ^ 2 - 2 * relu y * h| ≤ h ^ 2 := by
  by_cases old : 0 ≤ y <;> by_cases new : 0 ≤ y + h
  · simp only [relu, max_eq_left old, max_eq_left new,
      show (y + h) ^ 2 - y ^ 2 - 2 * y * h = h ^ 2 by ring, abs_of_nonneg (sq_nonneg h), le_refl]
  · simp only [relu, max_eq_left old, max_eq_right (le_of_not_ge new),
      zero_pow (by decide : 2 ≠ 0), zero_sub]
    apply abs_le.mpr
    constructor <;> nlinarith [sq_nonneg (y + h),
      mul_nonpos_of_nonneg_of_nonpos old (le_of_not_ge new), sq_nonneg y]
  · simp only [relu, max_eq_right (le_of_not_ge old), max_eq_left new,
      zero_pow (by decide : 2 ≠ 0), mul_zero, zero_mul, sub_zero, abs_of_nonneg (sq_nonneg (y + h))]
    exact pow_le_pow_left₀ new (by linarith) 2
  · simp [relu, max_eq_right (le_of_not_ge old), max_eq_right (le_of_not_ge new), sq_nonneg]

private def slicePath {ι : Type*} [Fintype ι] (V dV : ι × ι → ℝ) (y u v : ι → ℝ) (a : ℝ) :=
  applyMatrix (fun ij ↦ V ij + a * dV ij) (fun i ↦ relu (y i + a * u i + a ^ 2 * v i) ^ 2)

/-- The unscaled contribution from one N-wide slice, with its linear
prediction removed. u and v are the first and second preactivation terms. -/
private def sliceError {ι : Type*} [Fintype ι] (V dV : ι × ι → ℝ) (y u v : ι → ℝ) :=
  let h := u + v
  let change := fun i ↦ relu (y i + h i) ^ 2 - relu (y i) ^ 2
  applyMatrix V (fun i ↦ change i - 2 * relu (y i) * u i) + applyMatrix dV change

private theorem slice_deriv {ι : Type*} [Fintype ι] (V dV : ι × ι → ℝ) (y u v : ι → ℝ) (i : ι) :
    HasDerivAt (fun a ↦ slicePath V dV y u v a i)
      (∑ j : ι, (dV (i, j) * relu (y j) ^ 2 + V (i, j) * (2 * relu (y j) * u j))) 0 := by
  apply HasDerivAt.fun_sum
  intro j _
  let z := fun a : ℝ ↦ y j + a * u j + a ^ 2 * v j
  have dz : HasDerivAt z (u j) 0 := by
    simpa [z] using! ((((hasDerivAt_id (0 : ℝ)).mul_const (u j)).const_add (y j)).add
      (((hasDerivAt_id (0 : ℝ)).pow 2).mul_const (v j)))
  have act := (reluSq_deriv (z 0)).comp 0 dz
  have lin := (((hasDerivAt_id (0 : ℝ)).mul_const (dV (i, j))).const_add (V (i, j)))
  simpa [slicePath, applyMatrix, z, Function.comp_def] using! lin.mul act

private theorem slice_error_eq {ι : Type*} [Fintype ι] (V dV : ι × ι → ℝ) (y u v : ι → ℝ) (i : ι) :
    remainder (slicePath V dV y u v) i = sliceError V dV y u v i := by
  rw [remainder, tangent, (slice_deriv V dV y u v i).deriv]
  simp only [netChange, slicePath, sliceError, applyMatrix, Pi.add_apply, one_mul, one_pow,
      zero_mul, zero_pow (by decide : 2 ≠ 0), add_zero,
    ← sum_sub_distrib, ← sum_add_distrib]
  apply sum_congr rfl; intro j _
  ring_nf

private theorem rms_abs {ι : Type*} [Fintype ι] (x : ι → ℝ) : rms (fun i ↦ |x i|) = rms x :=
    by simp [rms, meanSquare]

/-- What the linearization of the squared ReLU at `y` misses for a change `h`. -/
private def gateError (y h : ℝ) := relu (y + h) ^ 2 - relu y ^ 2 - 2 * relu y * h

/-- Second-order Taylor error of one `N`-wide block of the squared-ReLU MLP over a step. The old
down block `V` has operator norm at most `C` and its change `dV` has entries at most `η B / N`.
The old preactivation `y` has RMS at most `C`, and it moves by `u + v` of RMS at most `η K` with
`v` entrywise `O(η²)`. If the gate errors differ from `spike` by `O(η²)` in RMS, then the block
output error minus `V spike` is `O(η²)` in RMS. -/
private theorem slice_bound {ι : Type*} [Fintype ι] [Nonempty ι] (V dV : ι × ι → ℝ)
    (y u v spike : ι → ℝ)
    {η B C K J : ℝ} (hr : 0 ≤ η) (small : η ≤ 1) (bp : 0 ≤ B) (cp : 0 ≤ C) (kp : 0 ≤ K)
    (op : ‖matrixOperator V‖ ≤ C) (weight : ∀ i j, |dV (i, j)| ≤ η * B / (Fintype.card ι : ℝ))
    (old : rms y ≤ C) (first : rms (u + v) ≤ η * K)
    (regular : rms (fun i ↦ gateError (y i) ((u + v) i) - spike i) ≤ η ^ 2 * J)
    (second : ∀ i, |v i| ≤ 2 * B * η ^ 2) :
    rms (sliceError V dV y u v - applyMatrix V spike) ≤
      η ^ 2 * (C * (J + 4 * B * C) + B * (K ^ 2 + 2 * C * K)) := by
  let h := u + v
  let change := fun i ↦ relu (y i + h i) ^ 2 - relu (y i) ^ 2
  let err := fun i ↦ change i - 2 * relu (y i) * h i
  have point (i) : |err i| ≤ (h i) ^ 2 := reluSq_error _ _
  have rel (i) : |relu (y i)| ≤ |y i| := by
    rw [relu, abs_of_nonneg (le_max_right (y i) 0)]
    exact max_le (le_abs_self _) (abs_nonneg _)
  have cross := (rms_dominate (fun i ↦ 2 * relu (y i) *
      v i) y (by positivity : 0 ≤ 4 * B * η ^ 2) (fun i ↦ by
    simp only [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    nlinarith only [mul_le_mul (rel i) (second i) (abs_nonneg _) (abs_nonneg (y i))])).trans
    (mul_le_mul_of_nonneg_left old (by positivity))
  have parts : (fun i ↦ change i - 2 * relu (y i) * u i - spike i) = (err - spike) + fun i ↦ 2 *
      relu (y i) * v i := by
    ext i; simp only [err, h, Pi.add_apply, Pi.sub_apply]; ring
  have branch := (rms_operator V (fun i ↦ change i - 2 * relu (y i) * u i - spike i)).trans
    (mul_le_mul_of_nonneg_right op (Real.sqrt_nonneg _))
  have erms : rms (err - spike) ≤ η ^ 2 * J := regular
  have remainderCap := (rms_add _ _).trans (add_le_add erms cross)
  rw [← parts] at remainderCap
  have cs := average_mul_le_rms_mul_rms (fun i ↦ |y i|) (fun i ↦ |h i|)
  simp only [rms_abs] at cs
  have mean : avgAbs change ≤ (η * K) ^ 2 + 2 * C * (η * K) := by
    have term (i) : |change i| ≤ h i ^ 2 + 2 * (|y i| * |h i|) := by
      have triangle := abs_add_le (err i) (2 * relu (y i) * h i)
      have merge : err i + 2 * relu (y i) * h i = change i := by
        dsimp [err]
        ring
      rw [merge, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)] at triangle
      linarith only [triangle, point i, mul_le_mul_of_nonneg_right (rel i) (abs_nonneg (h i))]
    have total := div_le_div_of_nonneg_right (sum_le_sum (s := univ) fun i _ ↦ term i)
        (Nat.cast_nonneg (Fintype.card ι) : (0 : ℝ) ≤ _)
    simp only [sum_add_distrib, ← Finset.mul_sum, add_div, mul_div_assoc] at total
    have ms := (rms_sq h).symm.le.trans (pow_le_pow_left₀ (Real.sqrt_nonneg _) first 2)
    refine total.trans ?_
    change meanSquare h + 2 * average _ ≤ _
    linarith only [ms, cs.trans (mul_le_mul old first (Real.sqrt_nonneg _) cp)]
  have row (i) :=
      (entry_bound dV weight change i).trans (mul_le_mul_of_nonneg_left mean (mul_nonneg hr bp))
  have mat := rms_sup _ (by positivity : 0 ≤ η * B * ((η * K) ^ 2 + 2 * C * (η * K))) row
  have separate : sliceError V dV y u v - applyMatrix V spike =
      applyMatrix V (fun i ↦ change i - 2 * relu (y i) * u i - spike i) +
          applyMatrix dV change := by
    funext i
    simp only [sliceError, h, change, applyMatrix, Pi.sub_apply, Pi.add_apply, mul_sub,
        sum_sub_distrib]
    ring
  rw [separate]
  apply (rms_add _ _).trans
  nlinarith only [branch, mul_le_mul_of_nonneg_left remainderCap cp, mat,
    mul_le_mul_of_nonneg_right small (by positivity : 0 ≤ η ^ 2 * B * K ^ 2)]


/-- One `N`-wide block of an MLP over a step: the old down block and its change, and the old
hidden preactivation with its change split by order in the step. -/
structure Slice (ι : Type*) where
  /-- The old down block. -/
  down : ι × ι → ℝ
  /-- The change of the down block. -/
  deltaDown : ι × ι → ℝ
  /-- The old hidden preactivation. -/
  pre : ι → ℝ
  /-- The first-order change of the preactivation. -/
  linear : ι → ℝ
  /-- The second-order change: the up-block change applied to the normalization change. -/
  quadratic : ι → ℝ

/-- Block `b` of the MLP at layer `l` on input `x`, for the step from `θ` to `next`. -/
def mlpSlice (r : Recipe) (θ next : Weights s) (l : Layer s) (x : Channel s → ℝ) (b : Fin 4) :
    Slice (Channel s) :=
  let site := NormSite.mlp l
  let z := normalize r θ site x
  let dz := normalize r next site x - z
  let U := mlpMatrix θ l true b
  let dU := mlpMatrix next l true b - U
  let bias := fun (w : Weights s) i ↦ w (.upBias l (hiddenIndex s (b, i)))
  ⟨mlpMatrix θ l false b, mlpMatrix next l false b - mlpMatrix θ l false b,
    bias θ + applyMatrix U z, bias next - bias θ + applyMatrix dU z +
        applyMatrix U dz, applyMatrix dU dz⟩

private def Slice.path {ι : Type*} [Fintype ι] (w : Slice ι) :=
    slicePath w.down w.deltaDown w.pre w.linear w.quadratic
private def Slice.error {ι : Type*} [Fintype ι] (w : Slice ι) :=
    sliceError w.down w.deltaDown w.pre w.linear w.quadratic

/-- The hidden preactivations of the MLP at layer `l` on stream vector `x`: the up projection
with its bias, applied to the normalized input. -/
def mlpPreactivation (r : Recipe) (θ : Weights s) (l : Layer s) (x : Channel s → ℝ) :=
  affine (fun j k ↦ θ (.up l j k)) (fun j ↦ θ (.upBias l j)) (normalize r θ (.mlp l) x)

private theorem pre_path (r : Recipe) (θ next : Weights s) (l : Layer s) (x : Channel s → ℝ)
    (a : ℝ) (b : Fin 4) (j : Channel s) :
    mlpPreactivation r (groupPath (.mlp l) θ next a) l x (hiddenIndex s (b, j)) =
      let w := mlpSlice r θ next l x b
      w.pre j + a * w.linear j + a ^ 2 * w.quadratic j := by
  let path := groupPath (.mlp l) θ next a
  let z := normalize r θ (.mlp l) x
  let dz := normalize r next (.mlp l) x - z
  have norm (j) : normalize r path (.mlp l) x j = z j + a * dz j := by
    simp only [path, z, dz, normalize, groupPath, owner, ite_true, Pi.sub_apply]; ring
  have dot (W dW : Channel s → ℝ) : (∑ j, (W j + a * dW j) * (z j + a * dz j)) =
      (∑ j, W j * z j) + a * ((∑ j, dW j * z j) + ∑ j, W j * dz j) + a ^ 2 * ∑ j, dW j * dz j := by
    simp only [mul_add, Finset.mul_sum, ← sum_add_distrib]
    apply sum_congr rfl; intro j _; ring
  simp only [mlpPreactivation, affine, norm, path, groupPath, owner, ite_true]
  rw [dot (fun k ↦ θ (.up l (hiddenIndex s (b, j)) k)) (fun k ↦
      next (.up l (hiddenIndex s (b, j)) k) - θ (.up l (hiddenIndex s (b, j)) k))]
  simp only [mlpSlice, mlpMatrix, Function.comp_apply, mlpAddress, ite_true, Pi.add_apply,
      Pi.sub_apply, applyMatrix, z, dz]
  ring

/-- Partition the trained MLP into four square slices; normalization, up
weights and biases, down weights and biases all follow the same segment. -/
private theorem mlp_path (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ) (x : Stream s 1)
    (l : Layer s) (a : ℝ) (i : Channel s) :
    rawBranch r (.mlp l) (groupPath (.mlp l) θ next a) sl x 0 i =
      θ (.downBias l i) + a * (next (.downBias l i) - θ (.downBias l i)) +
        ∑ b : Fin 4, (mlpSlice r θ next l (x 0) b).path a i := by
  let path := groupPath (.mlp l) θ next a
  let pre := mlpPreactivation r path l (x 0)
  have inside (b j) := pre_path r θ next l (x 0) a b j
  let term := fun k ↦ path (.down l i k) * relu (pre k) ^ 2
  change path (.downBias l i) + ∑ k, term k = _
  rw [show path (.downBias l i) = _ from
    ite_eq_left (show owner (.downBias l i) = some (.mlp l) from rfl)]
  rw [← (hiddenIndex s).sum_comp term, Fintype.sum_prod_type]
  congr 1
  apply sum_congr rfl; intro b _
  apply sum_congr rfl; intro j _
  simp only [term, pre, path, inside, groupPath, owner, ite_true, mlpSlice, mlpMatrix, mlpAddress,
      Function.comp_apply,
    Pi.sub_apply, Pi.add_apply, applyMatrix, Bool.false_eq_true, ite_false]

private theorem mlp_tangent_sum (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ)
    (x : Stream s 1) (l : Layer s) (i : Channel s) :
    tangent (fun a ↦ rawBranch r (.mlp l) (groupPath (.mlp l) θ next a) sl x 0) i =
      next (.downBias l i) - θ (.downBias l i) +
          ∑ b : Fin 4, tangent (mlpSlice r θ next l (x 0) b).path i := by
  let w := mlpSlice r θ next l (x 0)
  let db := next (.downBias l i) - θ (.downBias l i)
  have one (b) := slice_deriv (w b).down (w b).deltaDown (w b).pre (w b).linear (w b).quadratic i
  change tangent _ i = db + ∑ b : Fin 4, tangent (w b).path i
  unfold tangent
  simp_rw [mlp_path]
  have sum := HasDerivAt.fun_sum (u := (univ : Finset (Fin 4))) fun b _ ↦ one b
  have lin := (((hasDerivAt_id (0 : ℝ)).mul_const db).const_add (θ (.downBias l i))).add sum
  simpa only [one_mul, zero_add, db, Slice.path, (one _).deriv] using! lin.deriv

private theorem mlp_error_sum (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ)
    (x : Stream s 1) (l : Layer s) :
    remainder (fun a ↦ rawBranch r (.mlp l) (groupPath (.mlp l) θ next a) sl x 0) =
      ∑ b : Fin 4, (mlpSlice r θ next l (x 0) b).error := by
  let w := mlpSlice r θ next l (x 0)
  funext i
  let db := next (.downBias l i) - θ (.downBias l i)
  have tan := mlp_tangent_sum r θ next sl x l i
  change netChange _ i - tangent _ i = _
  rw [tan]; simp only [netChange, mlp_path, one_mul, zero_mul, add_zero, Finset.sum_apply]
  have each (b) : (w b).error i = (w b).path 1 i - (w b).path 0 i - tangent (w b).path i :=
    (slice_error_eq (w b).down (w b).deltaDown (w b).pre (w b).linear (w b).quadratic i).symm
  change _ = ∑ b, (w b).error i
  simp only [each, Finset.sum_sub_distrib, w]; ring


/-- RMS of the squared change in each of the four preactivation slices.
It is the square root of the empirical fourth moment of the *actual* hidden
change, including both the up matrix and the pre-LayerNorm update. -/
def mlpFourthMomentRoot (r : Recipe) (θ next : Weights s) (l : Layer s) (x : Channel s → ℝ)
    (b : Fin 4) :=
  let w := mlpSlice r θ next l x b
  rms (fun i ↦ ((w.linear + w.quadratic) i) ^ 2)

theorem mlpFourthMomentRoot_eq (r : Recipe) (θ next : Weights s) (l : Layer s) (x : Channel s → ℝ)
    (b : Fin 4) :
    mlpFourthMomentRoot r θ next l x b = rms (fun i ↦
        (mlpPreactivation r next l x (hiddenIndex s (b, i)) -
      mlpPreactivation r θ l x (hiddenIndex s (b, i))) ^ 2) := by
  apply congrArg rms; funext i
  have endpoint (a : ℝ) := pre_path r θ next l x a b i
  have z := endpoint 0
  have o := endpoint 1
  simp only [mlpPreactivation, affine, normalize, groupPath, owner, ite_true, one_mul,
      add_sub_cancel, zero_mul, add_zero,
    zero_pow (by decide : 2 ≠ 0), one_pow] at z o
  simp only [mlpPreactivation, affine, normalize, Pi.add_apply]
  rw [o, z]; ring

/-- The shape-independent coefficient of `η²` in the RMS bound on the second-order remainder of
the MLP output over one step. Here `B` is the base width, `C` bounds the operator norms of the
blocks and `J` bounds, per unit `η²`, the RMS of the gate errors left after the spike. -/
def mlpErrorCap (B C J : ℝ) :=
  let K := 1 + 3 * B + 2 * C
  4 * (C * (J + 4 * B * C) + B * (K ^ 2 + 2 * C * K))

/-- The block bounds that `slice_bound` needs, over one AdamW step from an initialized draw
whose MLP blocks at layer `l` have operator norm at most `C`. The down change has entries at most
`η B / N`, the old preactivation has RMS at most `C`, the total and the linear preactivation
changes have RMS at most `η (1 + 3B + 2C)` and `η (1 + B + 2C)`, and the quadratic change is at
most `2 B η²` entrywise. -/
private theorem slice_controls (r : Recipe) (θ next : Weights s) (x : Channel s → ℝ) (l : Layer s)
    {η C : ℝ} (hr : 0 ≤ η) (small : η ≤ 1) (cp : 0 ≤ C) (fixed : initialized θ = θ)
    (move : ∀ p, |next p - θ p| ≤ (group r η 1 1 0 p).rate)
    (op : ∀ up b, ‖matrixOperator (mlpMatrix θ l up b)‖ ≤ C) (b : Fin 4) :
    let w := mlpSlice r θ next l x b
    let B := (r.baseWidth : ℝ)
    (∀ i j, |w.deltaDown (i, j)| ≤ η * B / (Fintype.card (Channel s) : ℝ)) ∧
      rms w.pre ≤ C ∧ rms (w.linear + w.quadratic) ≤ η * (1 + 3 * B + 2 * C) ∧
      (∀ i, |w.quadratic i| ≤ 2 * B * η ^ 2) ∧ rms w.linear ≤ η * (1 + B + 2 * C) := by
  let B := (r.baseWidth : ℝ)
  let K := 1 + 3 * B + 2 * C
  let n := (Fintype.card (Channel s) : ℝ)
  let z := normalize r θ (.mlp l) x
  let dz := normalize r next (.mlp l) x - z
  have bp : 0 ≤ B := by dsimp [B]; positivity
  have kp : 0 ≤ K := by dsimp [K]; positivity
  obtain ⟨zcap, dzcap⟩ := normalization_update_bounds r θ next (.mlp l) x hr fixed
    (fun i ↦ by simpa only [group, CompleteP.multiplier, mul_one] using move (.gain (.mlp l) i))
    (fun i ↦ by simpa only [group, CompleteP.multiplier, mul_one] using move (.shift (.mlp l) i))
  let w := mlpSlice r θ next l x
  let U := mlpMatrix θ l true b
  let dU := mlpMatrix next l true b - U
  let db := fun i ↦ next (.upBias l (hiddenIndex s (b, i))) - θ (.upBias l (hiddenIndex s (b, i)))
  have entry (up i j) : |mlpMatrix next l up b (i, j) - mlpMatrix θ l up b (i, j)| ≤ η * B / n := by
    apply (move (mlpAddress l up b (i, j))).trans_eq
    cases up <;> simp only [mlpAddress, ite_true, Bool.false_eq_true, ite_false, group,
      CompleteP.multiplier, widthRatio, n, B,
      Channel, Fintype.card_prod, Fintype.card_fin, Nat.cast_mul] <;> field_simp
  have base (i) : θ (.upBias l (hiddenIndex s (b, i))) = 0 := (congrFun fixed _).symm
  have y : (w b).pre = applyMatrix U z := by ext i; simp [w, mlpSlice, U, z, base]
  have old : rms (w b).pre ≤ C := by
    rw [y]; apply (rms_operator _ _).trans
    simpa only [mul_one] using mul_le_mul (op true b) zcap (Real.sqrt_nonneg _) cp
  have mult (v : Channel s → ℝ) (i) : |applyMatrix dU v i| ≤ η * B * rms v :=
    (entry_bound _ (entry true) _ _).trans
      (mul_le_mul_of_nonneg_left (avgAbs_le_rms v) (mul_nonneg hr bp))
  have quad (i) : |(w b).quadratic i| ≤ 2 * B * η ^ 2 := (mult dz i).trans
    (by linarith only [mul_le_mul_of_nonneg_left dzcap (mul_nonneg hr bp)])
  have dbcap : rms db ≤ η := rms_sup _ hr fun i ↦ by
    simpa only [db, group, CompleteP.multiplier, mul_one] using
      move (.upBias l (hiddenIndex s (b, i)))
  have oldChange : rms (applyMatrix dU z) ≤ η * B := rms_sup _ (mul_nonneg hr bp) fun i ↦
    (mult z i).trans (by linarith only [mul_le_mul_of_nonneg_left zcap (mul_nonneg hr bp)])
  have inputChange :=
      (rms_operator U dz).trans (mul_le_mul (op true b) dzcap (Real.sqrt_nonneg _) cp)
  have lin : rms (w b).linear ≤ η * (1 + B + 2 * C) :=
    (rms_add _ _).trans (by change rms (db + applyMatrix dU z) + rms (applyMatrix U dz) ≤ _
                            linarith only [(rms_add _ _).trans (add_le_add dbcap oldChange),
                                inputChange])
  have first : rms ((w b).linear + (w b).quadratic) ≤ η * K := by
    apply (rms_add _ _).trans; dsimp only [K]
    linarith only [lin, rms_sup _ (by positivity : 0 ≤ 2 * B * η ^ 2) quad,
      mul_le_mul_of_nonneg_left small (by positivity : 0 ≤ 2 * B * η)]
  exact ⟨entry false, old, first, quad, lin⟩

/-- Send a hidden activation change through the initial down weights. -/
def downImage (θ : Weights s) (l : Layer s) (spike : Hidden s → ℝ) (i : Channel s) :=
  ∑ j, spike j * θ (.down l i j)

private theorem remainder_without (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ)
    (x : Stream s 1) (l : Layer s)
    {η C J : ℝ} (hr : 0 ≤ η) (small : η ≤ 1) (cp : 0 ≤ C) (fixed : initialized θ = θ)
    (move : ∀ p, |next p - θ p| ≤ (group r η 1 1 0 p).rate)
    (op : ∀ up b, ‖matrixOperator (mlpMatrix θ l up b)‖ ≤ C) (spike : Hidden s → ℝ)
    (regular : ∀ b, let w := mlpSlice r θ next l (x 0) b
      rms (fun i ↦ gateError (w.pre i) ((w.linear + w.quadratic) i) -
          spike (hiddenIndex s (b, i))) ≤ η ^ 2 * J) :
    rms (remainder (fun a ↦ rawBranch r (.mlp l) (groupPath (.mlp l) θ next a) sl x 0) -
        downImage θ l spike) ≤
      η ^ 2 * mlpErrorCap r.baseWidth C J := by
  let B := (r.baseWidth : ℝ)
  let K := 1 + 3 * B + 2 * C
  let w := mlpSlice r θ next l (x 0)
  let cap := η ^ 2 * (C * (J + 4 * B * C) + B * (K ^ 2 + 2 * C * K))
  let part := fun (b : Fin 4) ↦ applyMatrix (w b).down (fun i ↦ spike (hiddenIndex s (b, i)))
  have each (b : Fin 4) : rms ((w b).error - part b) ≤ cap := by
    obtain ⟨entry, old,
        first, quad, _⟩ := slice_controls r θ next (x 0) l hr small cp fixed move op b
    exact slice_bound _ _ _ _ _ _ hr small (by positivity) cp (by dsimp [K, B]; positivity)
      (op false b) entry old first (regular b) quad
  have image_eq : downImage θ l spike = ∑ b, part b := by
    funext i
    unfold downImage
    rw [← (hiddenIndex s).sum_comp (fun j ↦ spike j * θ (.down l i j)), Fintype.sum_prod_type]
    simp only [part, w, mlpSlice, mlpMatrix, mlpAddress, applyMatrix, Finset.sum_apply,
        Function.comp_apply, Bool.false_eq_true, ite_false]
    simp only [mul_comm]
  rw [mlp_error_sum, image_eq, ← sum_sub_distrib]
  have tri (P : Finset (Fin 4)) : rms (∑ b ∈ P, ((w b).error - part b)) ≤ ∑ _b ∈ P, cap := by
    induction P using Finset.induction_on with
    | empty => simp [rms, meanSquare, average]
    | @insert b P hb ih =>
      simp only [sum_insert hb]
      exact (rms_add _ _).trans (add_le_add (each b) ih)
  apply (tri univ).trans_eq
  simp only [sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_ofNat, cap,
      mlpErrorCap, K, B]
  ring

/-- A width-independent certificate if the squared preactivation changes
have RMS at most Jη². The unconditional alternative pays a factor √N in J. -/
theorem mlp_remainder_bound (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ)
    (x : Stream s 1) (l : Layer s)
    {η C J : ℝ} (hr : 0 ≤ η) (small : η ≤ 1) (cp : 0 ≤ C) (fixed : initialized θ = θ)
    (move : ∀ p, |next p - θ p| ≤ (group r η 1 1 0 p).rate)
    (op : ∀ up b, ‖matrixOperator (mlpMatrix θ l up b)‖ ≤ C)
    (fourth : (∀ b, mlpFourthMomentRoot r θ next l (x 0) b ≤ η ^ 2 * J) ∨
      Real.sqrt (Fintype.card (Channel s)) * (1 + 3 * r.baseWidth + 2 * C) ^ 2 ≤ J) :
    rms (remainder (fun a ↦ rawBranch r (.mlp l) (groupPath (.mlp l) θ next a) sl x 0)) ≤
      η ^ 2 * mlpErrorCap r.baseWidth C J := by
  let B := (r.baseWidth : ℝ)
  let K := 1 + 3 * B + 2 * C
  let n := (Fintype.card (Channel s) : ℝ)
  let w := mlpSlice r θ next l (x 0)
  have regular (b : Fin 4) :
      rms (fun i ↦ gateError ((w b).pre i) (((w b).linear + (w b).quadratic) i) -
          (0 : Hidden s → ℝ) (hiddenIndex s (b, i))) ≤ η ^ 2 * J := by
    let h := (w b).linear + (w b).quadratic
    have erms : rms (fun i ↦ gateError ((w b).pre i) (h i)) ≤ rms (fun i ↦ h i ^ 2) := by
      simpa only [one_mul] using rms_dominate (fun i ↦ gateError ((w b).pre i) (h i))
          (fun i ↦ h i ^ 2) zero_le_one
        (fun i ↦ by
          simpa only [one_mul, abs_of_nonneg (sq_nonneg (h i))] using!
            reluSq_error ((w b).pre i) (h i))
    simp only [Pi.zero_apply, sub_zero]
    apply erms.trans
    rcases fourth with supplied | width
    · exact supplied b
    obtain ⟨_, _, first, _⟩ := slice_controls r θ next (x 0) l hr small cp fixed move op b
    apply (square_rms_bound h).trans
    have cap :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (Real.sqrt_nonneg _) first 2)
          (Real.sqrt_nonneg n)
    change Real.sqrt n * K ^ 2 ≤ J at width
    change Real.sqrt n * (rms h) ^ 2 ≤ _
    change Real.sqrt n * (rms h) ^ 2 ≤ Real.sqrt n * (η * K) ^ 2 at cap
    linarith only [cap, mul_le_mul_of_nonneg_left width (sq_nonneg η)]
  have zero : downImage θ l 0 = 0 := by ext i; simp [downImage]
  simpa only [zero,
      sub_zero] using remainder_without r θ next sl x l hr small cp fixed move op 0 regular

/-- Split the true finite remainder at a preactivation threshold ρ. Large
gate changes occupy a small set of initial down-projection columns. All
other terms have a shape-independent RMS bound. -/
theorem mlp_sparse_remainder (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ)
    (x : Stream s 1) (l : Layer s)
    {η C ρ : ℝ} (hr : 0 < η) (small : η ≤ 1) (cp : 0 ≤ C) (rp : 0 < ρ) (fixed : initialized θ = θ)
    (move : ∀ p, |next p - θ p| ≤ (group r η 1 1 0 p).rate)
    (op : ∀ up b, ‖matrixOperator (mlpMatrix θ l up b)‖ ≤ C) :
    let B := (r.baseWidth : ℝ)
    let K := 1 + 3 * B + 2 * C
    let f := fun a ↦ rawBranch r (.mlp l) (groupPath (.mlp l) θ next a) sl x 0
    ∃ P : Finset (Hidden s), (P.card : ℝ) * ρ ^ 2 ≤
        4 * (Fintype.card (Channel s) : ℝ) * (η * K) ^ 2 ∧
      ∃ a : Hidden s → ℝ, rms (remainder f - fun i ↦ ∑ j ∈ P, a j * θ (.down l i j)) ≤
        η * (4 * C * ρ * K) + η ^ 2 * mlpErrorCap B C 0 := by
  classical
  let B := (r.baseWidth : ℝ)
  let K := 1 + 3 * B + 2 * C
  let n := (Fintype.card (Channel s) : ℝ)
  let w := mlpSlice r θ next l (x 0)
  let h := fun (b : Fin 4) ↦ (w b).linear + (w b).quadratic
  let hidden := hiddenIndex s
  let shift := fun j : Hidden s ↦ h (hidden.symm j).1 (hidden.symm j).2
  let P := univ.filter fun j ↦ ρ < |shift j|
  let a := fun j : Hidden s ↦ gateError ((w (hidden.symm j).1).pre (hidden.symm j).2) (shift j)
  let spike := fun j ↦ if j ∈ P then a j else 0
  have hk (b) : rms (h b) ≤ η * K :=
      (slice_controls r θ next (x 0) l hr.le small cp fixed move op b).2.2.1
  have sumSq (b) : ∑ i, (h b i) ^ 2 ≤ n * (η * K) ^ 2 := by
    have sq := pow_le_pow_left₀ (Real.sqrt_nonneg _) (hk b) 2
    change (rms (h b)) ^ 2 ≤ _ at sq
    rw [rms_sq] at sq
    exact (div_le_iff₀' (Nat.cast_pos.mpr Fintype.card_pos : (0 : ℝ) <
        Fintype.card (Channel s))).mp sq
  have sz : (P.card : ℝ) * ρ ^ 2 ≤ ∑ j, shift j ^ 2 := calc
    _ = ∑ _j ∈ P, ρ ^ 2 := by simp
    _ ≤ ∑ j ∈ P, shift j ^ 2 := sum_le_sum fun j hj ↦ by
      simpa only [sq_abs] using pow_le_pow_left₀ rp.le (le_of_lt (mem_filter.mp hj).2) 2
    _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun j _ _ ↦ sq_nonneg _)
  have total : ∑ j, shift j ^ 2 ≤ 4 * n * (η * K) ^ 2 := by
    rw [← hidden.sum_comp (fun j ↦ shift j ^ 2), Fintype.sum_prod_type]
    simpa only [shift, Equiv.symm_apply_apply, sum_const, card_univ, Fintype.card_fin,
        nsmul_eq_mul, Nat.cast_ofNat, mul_assoc] using
      sum_le_sum (s := (univ : Finset (Fin 4))) (fun b _ ↦ sumSq b)
  refine ⟨P, sz.trans total, a, ?_⟩
  let J := ρ * K / η
  have regular (b) : rms (fun i ↦ gateError ((w b).pre i) (h b i) - spike (hidden (b, i))) ≤
      η ^ 2 * J := by
    have point (i) : |gateError ((w b).pre i) (h b i) - spike (hidden (b, i))| ≤ ρ * |h b i| := by
      by_cases hi : ρ < |h b i|
      · simp [spike, P, a, shift, hi, mul_nonneg rp.le (abs_nonneg (h b i))]
      · simp only [spike, P, mem_filter, mem_univ, true_and, shift, Equiv.symm_apply_apply,
          ite_eq_right hi, sub_zero]
        apply (reluSq_error _ _).trans
        rw [← sq_abs, sq]
        exact mul_le_mul_of_nonneg_right (le_of_not_gt hi) (abs_nonneg _)
    apply (rms_dominate _ (h b) rp.le point).trans
      ((mul_le_mul_of_nonneg_left (hk b) rp.le).trans_eq ?_)
    dsimp [J]; field_simp
  have image_eq : downImage θ l spike = fun i ↦ ∑ j ∈ P, a j * θ (.down l i j) := by
    funext i; simp only [downImage, spike, ite_mul, zero_mul, P, sum_filter, mem_filter, mem_univ,
        true_and]
  have bound := remainder_without r θ next sl x l hr.le small cp fixed move op spike regular
  rw [image_eq] at bound
  apply bound.trans_eq
  unfold mlpErrorCap
  dsimp [J, K, B]; field_simp; ring

/-- The first-order prediction splits into a bounded output-projection
and bias change, plus the initial down projection of the gate derivative.
The hidden preactivation tangent u is bounded in RMS at the true rate. -/
theorem mlp_tangent_parts (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ) (x : Stream s 1)
    (l : Layer s)
    {η C : ℝ} (hr : 0 ≤ η) (small : η ≤ 1) (cp : 0 ≤ C) (fixed : initialized θ = θ)
    (move : ∀ p, |next p - θ p| ≤ (group r η 1 1 0 p).rate)
    (op : ∀ up b, ‖matrixOperator (mlpMatrix θ l up b)‖ ≤ C) :
    let B := (r.baseWidth : ℝ)
    let y := mlpPreactivation r θ l (x 0)
    let f := fun a ↦ rawBranch r (.mlp l) (groupPath (.mlp l) θ next a) sl x 0
    ∃ b : Channel s → ℝ, ∃ u : Hidden s → ℝ, rms b ≤ η * (1 + 4 * B * C ^ 2) ∧ rms u ≤ η *
        (1 + B + 2 * C) ∧
      tangent f = b + downImage θ l (fun j ↦ 2 * relu (y j) * u j) := by
  let B := (r.baseWidth : ℝ)
  let n := (Fintype.card (Channel s) : ℝ)
  let K := 1 + B + 2 * C
  let w := mlpSlice r θ next l (x 0)
  let e := hiddenIndex s
  let u := fun j : Hidden s ↦ (w (e.symm j).1).linear (e.symm j).2
  let db := fun i ↦ next (.downBias l i) - θ (.downBias l i)
  let part := fun b ↦ applyMatrix (w b).deltaDown (fun j ↦ relu ((w b).pre j) ^ 2)
  let base := fun i ↦ db i + ∑ b : Fin 4, part b i
  have bp : 0 ≤ B := by dsimp [B]; positivity
  have np : 0 < n := Nat.cast_pos.mpr Fintype.card_pos
  have kp : 0 ≤ K := by dsimp [K]; positivity
  have cap (b i) : |part b i| ≤ η * B * C ^ 2 := by
    obtain ⟨entries, old, _, _, _⟩ := slice_controls r θ next (x 0) l hr small cp fixed move op b
    have act : avgAbs (fun j ↦ relu ((w b).pre j) ^ 2) ≤ C ^ 2 := by
      have point (j) : |relu ((w b).pre j) ^ 2| ≤ ((w b).pre j) ^ 2 := by
        rw [abs_of_nonneg (sq_nonneg (relu ((w b).pre j)))]
        unfold relu
        rcases le_total ((w b).pre j) 0 with h|h
        · simp [max_eq_right h, sq_nonneg]
        · simp [max_eq_left h]
      have av := div_le_div_of_nonneg_right (sum_le_sum (s := univ) fun j _ ↦ point j) np.le
      exact av.trans ((rms_sq _).symm.le.trans (pow_le_pow_left₀ (Real.sqrt_nonneg _) old 2))
    exact (entry_bound _ entries _ _).trans (mul_le_mul_of_nonneg_left act (mul_nonneg hr bp))
  have bc : rms base ≤ η * (1 + 4 * B * C ^ 2) := by
    apply rms_sup _ (by positivity)
    intro i
    have bias : |db i| ≤ η :=
        by simpa only [db, group, CompleteP.multiplier, mul_one] using move (.downBias l i)
    have sum := (abs_sum_le_sum_abs _ _).trans (sum_le_sum (s :=
        (univ : Finset (Fin 4))) fun b _ ↦ cap b i)
    simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_ofNat] at sum
    exact (abs_add_le _ _).trans ((add_le_add bias sum).trans_eq (by ring))
  have uc : rms u ≤ η * K := by
    have each (b : Fin 4) : ∑ i, (w b).linear i ^ 2 ≤ n * (η * K) ^ 2 := by
      have lin := (slice_controls r θ next (x 0) l hr small cp fixed move op b).2.2.2.2
      have sq := pow_le_pow_left₀ (Real.sqrt_nonneg _) lin 2
      change (rms (w b).linear) ^ 2 ≤ _ at sq
      rw [rms_sq] at sq
      exact (div_le_iff₀' np).mp sq
    have card : (Fintype.card (Hidden s) : ℝ) = 4 * n := hidden_card s
    apply (sq_le_sq₀ (Real.sqrt_nonneg _) (mul_nonneg hr kp)).mp
    change (rms u) ^ 2 ≤ _
    rw [rms_sq, meanSquare, average, card, ← e.sum_comp (fun j ↦ u j ^ 2), Fintype.sum_prod_type]
    apply (div_le_iff₀' (by positivity)).mpr
    simpa only [u, Equiv.symm_apply_apply, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul,
        Nat.cast_ofNat, mul_assoc] using
      sum_le_sum (s := (univ : Finset (Fin 4))) fun b _ ↦ each b
  refine ⟨base, u, bc, uc, ?_⟩
  ext i
  rw [mlp_tangent_sum]
  have y (b j) : mlpPreactivation r θ l (x 0) (e (b, j)) = (w b).pre j := by
    simp [e, w, mlpSlice, mlpPreactivation, affine, mlpMatrix, mlpAddress, applyMatrix]
  let term := fun j ↦ 2 * relu (mlpPreactivation r θ l (x 0) j) * u j * θ (.down l i j)
  change db i + _ = (db i + ∑ b : Fin 4, part b i) + ∑ j, term j
  rw [← e.sum_comp term, Fintype.sum_prod_type, add_assoc, ← sum_add_distrib]
  congr 1
  apply sum_congr rfl; intro b _
  have derivEq :=
      (slice_deriv (w b).down (w b).deltaDown (w b).pre (w b).linear (w b).quadratic i).deriv
  change deriv (fun a ↦ (w b).path a i) 0 = _
  unfold Slice.path
  rw [derivEq]
  simp only [part, term, applyMatrix, y, u, Equiv.symm_apply_apply, ← sum_add_distrib]
  apply sum_congr rfl; intro j _
  change _ = _ + _ * θ (.down l i (e (b, j)))
  change (w b).deltaDown (i, j) * _ + θ (.down l i (e (b, j))) * _ = _
  ring

/-- Covector seen by the hidden activations before differentiating the gate. -/
def downPull {s : Shape} (θ : Weights s) (l : Layer s) (G : Channel s → ℝ) (j : Hidden s) :=
  ∑ i, G i * θ (.down l i j)

private theorem rms_transpose {ι : Type*} [Fintype ι] (W : ι × ι → ℝ) (G : ι → ℝ) :
    rms (applyMatrix (fun p ↦ W p.swap) G) ≤ ‖matrixOperator W‖ * rms G := by
  let q := applyMatrix (fun p ↦ W p.swap) G
  have eq : meanSquare q = average (fun i ↦ applyMatrix W q i * G i) := by
    unfold meanSquare average
    congr 1
    calc
      (∑ i, q i ^ 2) = ∑ j, ∑ i, W (i, j) * G i * q j := by
        apply Finset.sum_congr rfl; intro j _
        rw [sq, ← Finset.sum_mul]; rfl
      _ = _ := by
        rw [Finset.sum_comm]
        apply Finset.sum_congr rfl; intro i _
        change _ = (∑ j, W (i, j) * q j) * G i
        rw [Finset.sum_mul]
        apply Finset.sum_congr rfl; intro j _; ring
  have b := (average_mul_le_rms_mul_rms (applyMatrix W q) G).trans
    (mul_le_mul_of_nonneg_right (rms_operator W q) (Real.sqrt_nonneg _))
  rw [← eq, ← rms_sq] at b
  change rms q ≤ _
  by_cases zero : rms q = 0
  · rw [zero]; exact mul_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
  have pos : 0 < rms q := lt_of_le_of_ne (Real.sqrt_nonneg _) (Ne.symm zero)
  apply (le_of_mul_le_mul_right _ pos)
  nlinarith only [b]

theorem rms_pull {s : Shape} (θ : Weights s) (l : Layer s) (G : Channel s → ℝ) {C : ℝ}
    (cp : 0 ≤ C) (op : ∀ b, ‖matrixOperator (mlpMatrix θ l false b)‖ ≤ C) :
    rms (downPull θ l G) ≤ C * rms G := by
  let n := (Fintype.card (Channel s) : ℝ)
  have np : 0 < n := Nat.cast_pos.mpr Fintype.card_pos
  have card : (Fintype.card (Hidden s) : ℝ) = 4 * n := hidden_card s
  have bound (b : Fin 4) : ∑ j, downPull θ l G (hiddenIndex s (b, j)) ^ 2 ≤
      n * (C * rms G) ^ 2 := by
    let W := mlpMatrix θ l false b
    have eq : (fun j ↦ downPull θ l G (hiddenIndex s (b, j))) =
        applyMatrix (fun p ↦ W p.swap) G := by
      ext j; simp [downPull, applyMatrix, W, mlpMatrix, mlpAddress, mul_comm]
    have le := (rms_transpose W G).trans (mul_le_mul_of_nonneg_right (op b) (Real.sqrt_nonneg _))
    rw [← eq] at le
    have sq := pow_le_pow_left₀ (Real.sqrt_nonneg _) le 2
    change (rms (fun j ↦ downPull θ l G (hiddenIndex s (b, j)))) ^ 2 ≤ _ at sq
    rw [rms_sq] at sq
    exact (div_le_iff₀' np).mp sq
  apply (sq_le_sq₀ (Real.sqrt_nonneg _) (mul_nonneg cp (Real.sqrt_nonneg _))).mp
  change (rms (downPull θ l G)) ^ 2 ≤ _
  rw [rms_sq, meanSquare, average, card, ← (hiddenIndex s).sum_comp (fun j ↦ downPull θ l G j ^ 2),
      Fintype.sum_prod_type]
  apply (div_le_iff₀' (by positivity)).mpr
  simpa only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_ofNat,
      mul_assoc] using!
    Finset.sum_le_sum (s := (Finset.univ : Finset (Fin 4))) (fun b _ ↦ bound b)

end JaxHPLean.Transformer.BranchSignal
