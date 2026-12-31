/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Foundations.GaussianLaws

/-! Resampling Gaussian rows and matrices after linear observations.
A row keeps its projection onto the observed input and takes its orthogonal component
from an independent copy. The same construction preserves the joint law of the entries. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.GaussianMatrix
open MeasureTheory ProbabilityTheory
open scoped NNReal
variable {ι : Type*} [Fintype ι]

/-- Scalar of the orthogonal projection along x. It is zero when x is zero. -/
def projectionCoefficient (x w : ι → ℝ) := dotProduct x w / dotProduct x x

/-- Replace the part of a row orthogonal to x. At x = 0 the observation
is zero for every row, so the independent row supplies all coordinates. -/
def refreshRow (x old fresh : ι → ℝ) (i : ι) :=
  fresh i + x i * (projectionCoefficient x old - projectionCoefficient x fresh)

/-- Observing a coordinate retains that entry and refreshes all others. -/
theorem refreshRow_single [DecidableEq ι] (k i : ι) (old fresh : ι → ℝ) :
    refreshRow (Pi.single k 1) old fresh i = if i = k then old i else fresh i := by
  by_cases eq : i = k <;>
    simp [refreshRow, projectionCoefficient, dotProduct, Pi.single_apply, ite_mul, mul_ite, eq]

theorem refreshRow_observation (x old fresh : ι → ℝ) :
    ∑ i, x i * refreshRow x old fresh i = ∑ i, x i * old i := by
  have formula : (∑ i, x i * refreshRow x old fresh i) =
      dotProduct x fresh + dotProduct x x *
        (projectionCoefficient x old - projectionCoefficient x fresh) := by
    simp only [refreshRow, dotProduct, mul_add, Finset.sum_add_distrib, ← mul_assoc, Finset.sum_mul]
  rw [formula]; change _ = dotProduct x old
  by_cases z : dotProduct x x = 0
  · have all (i) : x i = 0 := by
      have each := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ ↦
          mul_self_nonneg (x j))).mp z i (Finset.mem_univ _)
      exact mul_self_eq_zero.mp each
    simp [dotProduct, all]
  · unfold projectionCoefficient; field_simp; ring

private theorem refreshRow_test (x t old fresh : ι → ℝ) :
    dotProduct t (refreshRow x old fresh) =
      dotProduct (fun i ↦ x i * projectionCoefficient x t) old +
          dotProduct (fun i ↦ t i - x i * projectionCoefficient x t) fresh := by
  have cancel (w : ι → ℝ) :
      dotProduct x t * projectionCoefficient x w = projectionCoefficient x t * dotProduct x w := by
    unfold projectionCoefficient; ring
  have sym : dotProduct t x = dotProduct x t := by simp only [dotProduct, mul_comm]
  have eq : dotProduct t (refreshRow x old fresh) = dotProduct t fresh + dotProduct t x *
      (projectionCoefficient x old - projectionCoefficient x fresh) := by
    simp only [refreshRow, dotProduct, mul_add, Finset.sum_add_distrib, ← mul_assoc, Finset.sum_mul]
  rw [eq, sym, mul_sub, cancel, cancel]
  simp only [dotProduct, sub_mul, Finset.sum_sub_distrib, Finset.mul_sum]
  have regroup (i w : ℝ) :
      i * projectionCoefficient x t * w = projectionCoefficient x t * (i * w) := by ring
  simp_rw [regroup]
  ring

/-- Component of a test vector perpendicular to the observed direction.
A zero direction removes nothing. -/
def orthogonalPart (x t : ι → ℝ) (i : ι) := t i - x i * projectionCoefficient x t

/-- The projection and its orthogonal remainder split the sum of squared coordinates. -/
private theorem split_sum_sq (x t : ι → ℝ) :
    (∑ i, (x i * projectionCoefficient x t) ^ 2) +
        (∑ i, (t i - x i * projectionCoefficient x t) ^ 2) = ∑ i, t i ^ 2 := by
  let a := projectionCoefficient x t
  have expand (i) : (x i * a) ^ 2 + (t i - x i * a) ^ 2 = t i ^ 2 + 2 * a *
      (a * (x i * x i) - x i * t i) := by ring
  change (∑ i, (x i * a) ^ 2) + (∑ i, (t i - x i * a) ^ 2) = _
  rw [← Finset.sum_add_distrib]; simp only [expand, Finset.sum_add_distrib, ← Finset.mul_sum,
      Finset.sum_sub_distrib]
  change _ + 2 * a * (a * dotProduct x x - dotProduct x t) = _
  dsimp only [a, projectionCoefficient]; by_cases z : dotProduct x x = 0
  · simp [z]
  · field_simp; ring

/-- The squared length of the projection cannot exceed that of the test vector. -/
theorem projectionCoefficient_sum_sq_le (x t : ι → ℝ) :
    projectionCoefficient x t ^ 2 * (∑ i, x i ^ 2) ≤ ∑ i, t i ^ 2 := by
  have h := (le_add_of_nonneg_right (Finset.sum_nonneg (fun i _ ↦
      sq_nonneg (t i - x i * projectionCoefficient x t)))).trans_eq (split_sum_sq x t)
  simpa only [mul_pow, ← Finset.sum_mul, mul_comm (∑ i, x i ^ 2)] using h

/-- Removing the observed direction cannot increase the sum of squared coordinates. -/
theorem orthogonalPart_sum_sq_le (x t : ι → ℝ) :
    ∑ i, orthogonalPart x t i ^ 2 ≤ ∑ i, t i ^ 2 :=
  (le_add_of_nonneg_left (Finset.sum_nonneg (fun i _ ↦
      sq_nonneg (x i * projectionCoefficient x t)))).trans_eq (split_sum_sq x t)

/-- An exact finite Gaussian identity for the retained observation and
the refreshed row, for every variance and input, including x = 0.
The two source rows are independent in the product over the sum type. -/
theorem refreshRow_law [Nonempty ι] (v : ℝ≥0) (x : ι → ℝ) :
    HasLaw (fun (w : ι ⊕ ι → ℝ) ↦ refreshRow x (fun i ↦ w (.inl i)) (fun i ↦ w (.inr i)))
      (Measure.pi fun _ : ι ↦ gaussianReal 0 v) (Measure.pi fun _ ↦ gaussianReal 0 v) := by
  classical
  let ν := Measure.pi fun _ : ι ↦ gaussianReal 0 v
  let μ := Measure.pi fun _ : ι ⊕ ι ↦ gaussianReal 0 v
  let F := fun (w : ι ⊕ ι → ℝ) ↦ refreshRow x (fun i ↦ w (.inl i)) (fun i ↦ w (.inr i))
  have mf : Measurable F := by unfold F refreshRow projectionCoefficient dotProduct; fun_prop
  refine ⟨mf.aemeasurable, ?_⟩
  change μ.map F = ν
  apply Measure.ext_of_charFunDual; funext L
  rw [charFunDual_eq_charFun_map_one, charFunDual_eq_charFun_map_one,
      Measure.map_map L.continuous.measurable mf]
  let t := fun i ↦ L (Pi.single i 1)
  have linear (w : ι → ℝ) : L w = dotProduct t w := by
    conv_lhs => rw [pi_eq_sum_univ' w]
    simp only [map_sum, map_smul, smul_eq_mul, t, dotProduct, mul_comm]
  let c : ι ⊕ ι → ℝ := Sum.elim (fun i ↦ x i * projectionCoefficient x t)
      (fun i ↦ t i - x i * projectionCoefficient x t)
  have eq : (L ∘ F) = fun w ↦ ∑ k, c k * w k := by
    funext w
    rw [Function.comp_apply, linear]
    change dotProduct t (refreshRow x _ _) = _
    rw [refreshRow_test]
    simp only [dotProduct, c, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr]
  have sumSq : ∑ k, c k ^ 2 = ∑ i, t i ^ 2 := by
    simpa only [c, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr] using split_sum_sq x t
  rw [eq, show (⇑L : (ι → ℝ) → ℝ) = fun w ↦ ∑ i, t i * w i from funext linear,
    (row_law v c).map_eq, (row_law v t).map_eq, sumSq]

variable {κ : Type*} [Fintype κ]

/-- Resample every row, retaining the forward matrix-vector product. -/
def refreshRows (x : ι → ℝ) (a b : κ × ι → ℝ) (ji : κ × ι) :=
  refreshRow x (fun i ↦ a (ji.1, i)) (fun i ↦ b (ji.1, i)) ji.2

omit [Fintype κ] in
theorem measurable_refreshRows :
    Measurable (fun p : (ι → ℝ) × ((κ × ι → ℝ) × (κ × ι → ℝ)) ↦ refreshRows p.1 p.2.1 p.2.2) := by
  unfold refreshRows refreshRow projectionCoefficient dotProduct; fun_prop

/-- Resample every column, retaining the transposed product against q. -/
def refreshColumns (q : κ → ℝ) (a b : κ × ι → ℝ) (ji : κ × ι) :=
  refreshRow q (fun j ↦ a (j, ji.2)) (fun j ↦ b (j, ji.2)) ji.1

/-- Product law on all entries of a centered rectangular Gaussian matrix. -/
abbrev iidEntries (κ ι : Type*) [Fintype κ] [Fintype ι] (v : ℝ≥0) :=
  Measure.pi fun _ : κ × ι ↦ gaussianReal 0 v

theorem refreshRows_preserves [Nonempty ι] (v : ℝ≥0) (x : ι → ℝ) :
    let μ := iidEntries κ ι v
    MeasurePreserving (fun w ↦ refreshRows x w.1 w.2) (μ.prod μ) μ := by
  let ν := gaussianReal 0 v
  let row := Measure.pi fun _ : ι ↦ ν
  let rows := Measure.pi fun _ : κ ↦ row
  let mat := iidEntries κ ι v
  let flat := fun (a : κ → ι → ℝ) (p : κ × ι) ↦ a p.1 p.2
  let unflat := fun (a : κ × ι → ℝ) (j : κ) (i : ι) ↦ a (j, i)
  have pack : MeasurePreserving flat rows mat := (flat_law ν).measurePreserving (by fun_prop)
  have unpack : MeasurePreserving unflat mat rows := by
    refine ⟨by fun_prop, ?_⟩
    rw [← pack.map_eq, Measure.map_map (by fun_prop : Measurable unflat) pack.measurable]
    exact Measure.map_id
  have join := measurePreserving_sumPiEquivProdPi_symm (fun _ : ι ⊕ ι ↦ ν)
  have single : MeasurePreserving (fun w : (ι → ℝ) × (ι → ℝ) ↦ refreshRow x w.1 w.2)
      (row.prod row) row :=
    ((refreshRow_law v x).measurePreserving
      (by unfold refreshRow projectionCoefficient dotProduct; fun_prop)).comp join
  have rearrange := measurePreserving_arrowProdEquivProdArrow (ι → ℝ) (ι → ℝ) κ (fun _ ↦ row)
      (fun _ ↦ row)
  exact pack.comp ((measurePreserving_pi (fun _ : κ ↦ row.prod row) _ (fun _ ↦ single)).comp
    ((rearrange.symm _).comp (unpack.prod unpack)))

/-- Keeping a Gaussian matrix `U` and refreshing each row of an independent one along a
measurable function `a U` of it preserves their independent Gaussian law. -/
theorem refreshRowsAlong_preserves [Nonempty ι] (w : ℝ≥0) (a : (ι × κ → ℝ) → ι → ℝ)
    (ma : Measurable a) :
    let ν := iidEntries κ ι w
    let μU := iidEntries ι κ w
    MeasurePreserving (fun p ↦ (p.1.1, refreshRows (a p.1.1) p.1.2 p.2))
      ((μU.prod ν).prod ν) (μU.prod ν) := by
  intro ν μU
  have md : Measurable (Function.uncurry fun (U : ι × κ → ℝ) (dd : (κ × ι → ℝ) × (κ × ι → ℝ)) ↦
      refreshRows (a U) dd.1 dd.2) :=
    measurable_refreshRows.comp ((ma.comp measurable_fst).prodMk measurable_snd)
  exact ((MeasurePreserving.id μU).skew_product md (.of_forall fun U ↦
    (refreshRows_preserves (κ := κ) w (a U)).map_eq)).comp
    (measurePreserving_prodAssoc μU ν ν)

theorem refreshColumns_preserves [Nonempty κ] (v : ℝ≥0) (q : κ → ℝ) :
    let μ := iidEntries κ ι v
    MeasurePreserving (fun w ↦ refreshColumns q w.1 w.2) (μ.prod μ) μ := by
  let swap := Equiv.prodComm κ ι
  have trans := measurePreserving_piCongrLeft (fun _ : ι × κ ↦ gaussianReal 0 v) swap
  have back := trans.symm _
  exact back.comp ((refreshRows_preserves (κ := ι) v q).comp (trans.prod trans))

/-- A fresh matrix after retaining the forward observation from a and the
backward observation from the first two draws. The choice of q may depend
on the observed forward product. -/
def refreshObserved (x : ι → ℝ) (q : (κ → ℝ) → κ → ℝ) (a b c : κ × ι → ℝ) :=
  let y := fun j ↦ ∑ i, x i * a (j, i)
  refreshRows x a (refreshColumns (q y) b c)

/-- Exact unconditional law of the reconstruction from three independent
Gaussian matrices. The two observations below are preserved samplewise. -/
theorem refreshObserved_preserves [Nonempty ι] [Nonempty κ] (v : ℝ≥0)
    (x : ι → ℝ) (q : (κ → ℝ) → κ → ℝ) (mq : Measurable q) :
    let μ := iidEntries κ ι v
    MeasurePreserving (fun w ↦ refreshObserved x q w.1 w.2.1 w.2.2) (μ.prod (μ.prod μ)) μ := by
  let μ := iidEntries κ ι v
  let Q := fun (a : κ × ι → ℝ) ↦ q (fun j ↦ ∑ i, x i * a (j, i))
  have mQ : Measurable Q := mq.comp (by fun_prop)
  let G := fun a (w : (κ × ι → ℝ) × (κ × ι → ℝ)) ↦ refreshColumns (Q a) w.1 w.2
  have mG : Measurable (Function.uncurry G) := by
    unfold Function.uncurry G refreshColumns refreshRow projectionCoefficient dotProduct; fun_prop
  have cond := (MeasurePreserving.id μ).skew_product mG
    (.of_forall fun a ↦ (refreshColumns_preserves (ι := ι) v (Q a)).map_eq)
  exact (refreshRows_preserves v x).comp cond

private theorem projection_sum (x : ι → ℝ) (q : κ → ℝ) (w : κ × ι → ℝ) :
    (∑ j, q j * projectionCoefficient x (fun k ↦ w (j, k))) =
        projectionCoefficient x (fun k ↦ ∑ j, q j * w (j, k)) := by
  simp only [projectionCoefficient, dotProduct, ← mul_div_assoc, ← Finset.sum_div, Finset.mul_sum]
  rw [Finset.sum_comm]; congr 1
  apply Finset.sum_congr rfl; intro k _
  apply Finset.sum_congr rfl; intro j _; ring

/-- Transposing a refreshed matrix against a fixed vector refreshes the
transposed products along the same observation. -/
theorem transpose_refreshRows (x : ι → ℝ) (q : κ → ℝ) (a b : κ × ι → ℝ) (i : ι) :
    ∑ j, q j * refreshRows x a b (j, i) =
      refreshRow x (fun k ↦ ∑ j, q j * a (j, k)) (fun k ↦ ∑ j, q j * b (j, k)) i := by
  simp only [refreshRows, refreshRow, mul_add, Finset.sum_add_distrib]
  rw [← projection_sum x q a, ← projection_sum x q b]
  simp only [mul_sub, Finset.sum_sub_distrib, Finset.mul_sum, mul_left_comm (q _) (x i)]

/-- On the same draws, the reconstructed matrix agrees with a on the
forward product, and with the first row refresh on the backward product.
Neither observation depends on the third independent Gaussian matrix. -/
theorem refreshObserved_products (x : ι → ℝ) (q : (κ → ℝ) → κ → ℝ) (a b c : κ × ι → ℝ) :
    let y := fun j ↦ ∑ i, x i * a (j, i)
    let U := refreshObserved x q a b c
    (∀ j, ∑ i, x i * U (j, i) = y j) ∧
      (∀ i, ∑ j, q y j * U (j, i) = ∑ j, q y j * refreshRows x a b (j, i)) := by
  intro y U
  constructor
  · intro j
    exact refreshRow_observation x (fun i ↦ a (j, i)) (fun i ↦ refreshColumns (q y) b c (j, i))
  · intro i
    change (∑ j, q y j * refreshRows x a (refreshColumns (q y) b c) (j, i)) = _
    rw [transpose_refreshRows, transpose_refreshRows]
    have second (k) : ∑ j, q y j * refreshColumns (q y) b c (j, k) = ∑ j, q y j * b (j, k) :=
      refreshRow_observation (q y) (fun j ↦ b (j, k)) (fun j ↦ c (j, k))
    simp_rw [second]

/-- Conditional center of the reconstructed matrix acting on a test vector.
Its output belongs to the span of the observed forward product y and the
backward direction Q y, even when either observation vanishes. -/
theorem refreshObserved_center (x d : ι → ℝ) (Q : (κ → ℝ) → κ → ℝ) (a b : κ × ι → ℝ) (j : κ) :
    let y := fun k ↦ ∑ i, x i * a (k, i)
    let q := Q y
    let t := fun k ↦ ∑ i, orthogonalPart x d i * b (k, i)
    ∑ i, d i * refreshObserved x Q a b 0 (j, i) =
      projectionCoefficient x d * y j + projectionCoefficient q t * q j := by
  intro y q t
  have h := refreshRow_test x d (fun i ↦ a (j, i)) (fun i ↦ refreshColumns q b 0 (j, i))
  change dotProduct d (refreshRow x (fun i ↦ a (j, i)) (fun i ↦ refreshColumns q b 0 (j, i))) = _
  rw [h]
  have form (i) : refreshColumns q b 0 (j, i) = q j *
      projectionCoefficient q (fun k ↦ b (k, i)) := by
    simp [refreshColumns, refreshRow, projectionCoefficient, dotProduct]
  have swap := projection_sum q (orthogonalPart x d) (fun p ↦ b (p.2, p.1))
  change (∑ i, orthogonalPart x d i * projectionCoefficient q (fun k ↦ b (k, i))) =
      projectionCoefficient q t at swap
  rw [← swap]
  change (∑ i, x i * projectionCoefficient x d * a (j, i)) +
      (∑ i, orthogonalPart x d i * refreshColumns q b 0 (j, i)) = _
  simp only [form, y, Finset.mul_sum, Finset.sum_mul]
  congr 1 <;> apply Finset.sum_congr rfl <;> intro i _ <;> ring

/-- Conditional on the first two draws, the change from the third matrix
in a fixed output coordinate is one Gaussian linear form. Its coefficient
is the product of the two orthogonal test vectors. -/
theorem refreshObserved_fluctuation [DecidableEq κ] (x d : ι → ℝ) (q : (κ → ℝ) → κ → ℝ)
    (a b c : κ × ι → ℝ) (j : κ) :
    let y := fun k ↦ ∑ i, x i * a (k, i)
    (∑ i, d i * refreshObserved x q a b c (j, i)) - (∑ i, d i * refreshObserved x q a b 0 (j, i)) =
      ∑ p : κ × ι, (orthogonalPart (q y) (Pi.single j 1) p.1 * orthogonalPart x d p.2) * c p := by
  intro y
  let Q := q y
  let C := fun h ↦ refreshColumns Q b h
  have col (h : κ × ι → ℝ) (i : ι) :
      C h (j, i) = dotProduct (fun k ↦ Q k * projectionCoefficient Q (Pi.single j 1))
          (fun k ↦ b (k, i)) +
        dotProduct (orthogonalPart Q (Pi.single j 1)) (fun k ↦ h (k, i)) := by
    have lin := refreshRow_test Q (Pi.single j 1) (fun k ↦ b (k, i)) (fun k ↦ h (k, i))
    convert! lin using 1
    simp [C, refreshColumns, dotProduct, Pi.single_apply, ite_mul]
  have line (h : κ × ι → ℝ) :
      (∑ i, d i * refreshObserved x q a b h (j, i)) =
        dotProduct (fun i ↦ x i * projectionCoefficient x d) (fun i ↦ a (j, i)) +
            dotProduct (orthogonalPart x d) (fun i ↦ C h (j, i)) :=
    refreshRow_test x d (fun i ↦ a (j, i)) (fun i ↦ C h (j, i))
  rw [line, line, add_sub_add_left_eq_sub]
  simp only [dotProduct, col, Pi.zero_apply, mul_zero, Finset.sum_const_zero, add_zero, mul_add,
      Finset.sum_add_distrib,
    add_sub_cancel_left, Fintype.sum_prod_type, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl; intro k _
  apply Finset.sum_congr rfl; intro i _
  dsimp only [Q]; ring

/-- With the observations fixed, the fresh output is an independent-row
matrix-vector product with its backward component removed. -/
theorem refreshObserved_noise (x d : ι → ℝ) (Q : (κ → ℝ) → κ → ℝ) (a b c : κ × ι → ℝ) (j : κ) :
    let q := Q (fun k ↦ ∑ i, x i * a (k, i))
    let g := fun k ↦ ∑ i, orthogonalPart x d i * c (k, i)
    (∑ i, d i * refreshObserved x Q a b c (j, i)) - (∑ i, d i * refreshObserved x Q a b 0 (j, i)) =
      orthogonalPart q g j := by
  classical
  intro q g
  rw [refreshObserved_fluctuation, Fintype.sum_prod_type]
  simp_rw [mul_assoc, ← Finset.mul_sum]
  change dotProduct (orthogonalPart q (Pi.single j 1)) g = orthogonalPart q g j
  have single : dotProduct q (Pi.single j 1) = q j := by simp [dotProduct, Pi.single_apply, mul_ite]
  have pick : dotProduct (Pi.single j 1) g = g j := by simp [dotProduct, Pi.single_apply, ite_mul]
  change (∑ k, ((Pi.single j 1 : κ → ℝ) k - q k * projectionCoefficient q (Pi.single j 1)) *
      g k) = _
  simp_rw [sub_mul, Finset.sum_sub_distrib]
  change dotProduct (Pi.single j 1) g - _ = _
  rw [pick]; unfold orthogonalPart projectionCoefficient
  rw [single]
  simp_rw [mul_right_comm (q _) (q j / dotProduct q q), ← Finset.sum_mul]
  dsimp only [dotProduct]; ring

end JaxHPLean.GaussianMatrix
