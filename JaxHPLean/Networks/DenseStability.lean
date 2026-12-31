/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.IR.DenseExponents
public import JaxHPLean.Networks.DenseInitialization

/-!
# Stable initialization of a dense chain

`stable_initialization_iff`: for any valid chain, of any depth, the decidable
criterion `stableInit` on the width exponents is equivalent to the statement
about the Gaussian network itself.
-/

@[expose] public section

noncomputable section
namespace JaxHPLean.FC
open MeasureTheory ProbabilityTheory

/-- For every nonzero input, the expected mean square (mean squared coordinate) of
every hidden layer is one positive number at all widths, and that of the output
is bounded over all widths. -/
def StableInitialization (net : Network) (input : Dim) : Prop :=
  ∀ x : Nat → ℝ, 0 < vectorMeanSquare (input.size 1) x →
    (∀ k < net.length, ∃ q > (0 : ℝ), ∀ n ≠ 0,
      HasMean (runLaw n (net.take k) (Measure.dirac x))
        (vectorMeanSquare ((outputDim input (net.take k)).size n)) q) ∧
    ∃ Q : ℝ, ∀ n ≠ 0, ∃ q ≤ Q,
      HasMean (runLaw n net (Measure.dirac x)) (vectorMeanSquare ((outputDim input net).size n)) q

/-- The fold records the total exponent after each nonempty prefix. -/
private theorem prefix_exponents (net : Network) :
    initMeanSquareExponents net = (List.range net.length).map fun i ↦
      totalMeanSquareExponent (net.take (i + 1)) := by
  have fold (ls : Network) (s : Int) (acc : List Int) :
      (ls.foldl (fun (p : Int × List Int) l ↦
        let q := p.1 + l.meanSquareExponent
        (q, p.2 ++ [q])) (s, acc)).2 =
        acc ++ (List.range ls.length).map fun i ↦
          s + totalMeanSquareExponent (ls.take (i + 1)) := by
    induction ls generalizing s acc with
    | nil => simp
    | cons l ls ih =>
      simp [ih, List.range_succ_eq_map, Function.comp_def, totalMeanSquareExponent,
        add_comm, add_left_comm]
  simpa [initMeanSquareExponents] using fold net 0 []

/-- The Boolean test checks every proper prefix and the full chain. -/
private theorem stableInit_iff (net : Network) :
    stableInit net = true ↔
      (∀ k < net.length, totalMeanSquareExponent (net.take k) = 0) ∧
        totalMeanSquareExponent net ≤ 0 := by
  cases net with
  | nil => simp [stableInit, initMeanSquareExponents, totalMeanSquareExponent]
  | cons l ls =>
    unfold stableInit
    rw [prefix_exponents, List.length_cons, List.range_succ, List.map_append,
      Nat.forall_lt_succ_left]
    simp [List.all_eq_true, totalMeanSquareExponent]

/-- Valid chains have a fixed positive input and positive dimensions at every width. -/
private theorem valid_dims {net : Network} {first : Layer} (hv : valid net = true)
    (hf : net.head? = some first) :
    (∃ d > 0, first.input = .fixed d) ∧ connected first.input net = true ∧
      (∀ l ∈ net, 0 < l.input.base) ∧ (∀ n ≠ 0, ∀ l ∈ net, l.output.size n ≠ 0) := by
  cases net with
  | nil => contradiction
  | cons l ls =>
    simp only [List.head?_cons, Option.some.injEq] at hf
    subst l
    simp only [valid] at hv
    split at hv
    · rename_i d last hi hl
      split at hv
      · rename_i k ho
        simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at hv
        obtain ⟨⟨⟨⟨⟨hd, hk⟩, hc⟩, hout⟩, hin⟩, _⟩ := hv
        refine ⟨⟨d, hd, hi⟩, by simp [connected, hc], ?_, ?_⟩
        · intro a ha
          rcases List.mem_cons.mp ha with rfl | ha
          · simpa [hi, Dim.base] using hd
          · simp [hin a ha, Dim.base]
        · obtain ⟨ys, rfl⟩ := List.getLast?_eq_some_iff.mp hl
          rw [← List.cons_append, List.dropLast_concat] at hout
          rw [← List.cons_append]
          intro n hn a ha
          rcases List.mem_append.mp ha with ha | ha
          · simpa [hout a ha, Dim.size] using hn
          · obtain rfl := List.mem_singleton.mp ha
            simpa [ho, Dim.size] using hk.ne'
      · contradiction
    · contradiction

/-- The hypotheses of `chain_initialization_fixed`, for every valid chain. -/
theorem valid_chain {net : Network} {first : Layer} (hv : valid net = true)
    (hf : net.head? = some first) :
    connected first.input net = true ∧ ∀ n ≠ 0, ∀ l ∈ net, l.output.size n ≠ 0 :=
  ⟨(valid_dims hv hf).2.1, (valid_dims hv hf).2.2.2⟩

/-- Each prefix stays connected and has a positive mean-square constant. -/
private theorem prefix_data {net p : Network} {input : Dim} (hp : p <+: net)
    (hc : connected input net = true) (hi : ∀ l ∈ net, 0 < l.input.base) :
    connected input p = true ∧ 0 < meanSquareConstant p := by
  obtain ⟨tail, rfl⟩ := hp
  induction p generalizing input with
  | nil => simp [connected, meanSquareConstant]
  | cons l ls ih =>
    simp only [List.cons_append, connected, Bool.and_eq_true] at hc
    simp only [List.cons_append, List.forall_mem_cons] at hi
    obtain ⟨hconn, hpos⟩ := ih hc.2 hi.2
    have ha : 0 < l.activation.meanSquareFactor := by
      cases l.activation <;> norm_num [Activation.meanSquareFactor]
    exact ⟨by simp only [connected, hc.1, hconn, Bool.and_self], mul_pos hpos (mul_pos ha hi.1)⟩

/-- A constant scale at widths one and four forces a zero exponent. -/
private theorem exponent_eq_zero {e : Int} (h : scale e 4 = scale e 1) : e = 0 := by
  apply (zpow_right_strictMono₀ (show (1 : ℝ) < 2 by norm_num)).injective
  have hs : Real.sqrt 4 = 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  simpa [scale, hs] using h

/-- A positive exponent exceeds every bound along square widths. -/
private theorem exponent_nonpos {e : Int} {B : ℝ} (h : ∀ n ≠ 0, scale e n ≤ B) :
    e ≤ 0 := by
  by_contra! he
  obtain ⟨m, hm⟩ := exists_nat_gt (max 1 B)
  obtain ⟨hm1, hmB⟩ := max_lt_iff.mp hm
  have hm0 : m ≠ 0 := by exact_mod_cast (zero_lt_one.trans hm1).ne'
  apply hmB.not_ge
  refine le_trans ?_ (h (m ^ 2) (by positivity))
  rw [scale, Nat.cast_pow, Real.sqrt_sq (Nat.cast_nonneg m)]
  simpa using zpow_le_zpow_right₀ hm1.le (show (1 : Int) ≤ e by omega)

/-- The criterion on the exponents is exact. -/
theorem stable_initialization_iff {net : Network} {first : Layer} (hv : valid net = true)
    (hf : net.head? = some first) :
    StableInitialization net first.input ↔ stableInit net = true := by
  obtain ⟨⟨d, hd, hi⟩, hc, hin, hout⟩ := valid_dims hv hf
  rw [hi] at hc ⊢
  rw [stableInit_iff]
  let c (p : Network) (x : Nat → ℝ) := meanSquareConstant p * vectorMeanSquare d x
  have pos {p : Network} (hp : p <+: net) {x : Nat → ℝ} (hx : 0 < vectorMeanSquare d x) :
      0 < c p x := mul_pos (prefix_data hp hc hin).2 hx
  have mean (p : Network) (hp : p <+: net) (x : Nat → ℝ) (n : Nat) (hn : n ≠ 0) :
      HasMean (runLaw n p (Measure.dirac x)) (vectorMeanSquare ((outputDim (.fixed d) p).size n))
        (c p x * scale (totalMeanSquareExponent p) n) := by
    simpa only [c, Dim.size, mul_right_comm] using
      chain_initialization_fixed p (.fixed d) (prefix_data hp hc hin).1 n hn
        (fun l hl ↦ hout n hn l (hp.subset hl)) x
  have full := List.prefix_refl net
  constructor
  · intro h
    let x : Nat → ℝ := fun _ ↦ 1
    have hx : 0 < vectorMeanSquare d x := by
      simp [vectorMeanSquare, meanSquare, average, x, hd.ne']
    obtain ⟨hidden, Q, bound⟩ := h x hx
    constructor
    · intro k hk
      obtain ⟨q, _, hq⟩ := hidden k hk
      have hp := List.take_prefix k net
      have eq (n : Nat) (hn : n ≠ 0) :=
        (mean _ hp x n hn).2.symm.trans (hq n hn).2
      exact exponent_eq_zero (mul_left_cancel₀ (pos hp hx).ne'
        ((eq 4 (by decide)).trans (eq 1 (by decide)).symm))
    · apply exponent_nonpos (B := Q / c net x)
      intro n hn
      obtain ⟨q, hq, hm⟩ := bound n hn
      rw [le_div_iff₀' (pos full hx), ← (mean net full x n hn).2, hm.2]
      exact hq
  · rintro ⟨hidden, out⟩ x hx
    constructor
    · intro k hk
      have hp := List.take_prefix k net
      refine ⟨c _ x, pos hp hx, fun n hn ↦ ?_⟩
      simpa [hidden k hk, scale] using mean _ hp x n hn
    · refine ⟨c net x, fun n hn ↦ ⟨_, ?_, mean net full x n hn⟩⟩
      apply mul_le_of_le_one_right (pos full hx).le
      apply zpow_le_one_of_nonpos₀ _ out
      exact Real.one_le_sqrt.mpr (by exact_mod_cast Nat.one_le_iff_ne_zero.mpr hn)

end JaxHPLean.FC
