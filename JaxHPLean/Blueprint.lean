/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import Architect
public import JaxHPLean.Networks.Depth
public import JaxHPLean.Checker.Examples.GaussianBlock
public import JaxHPLean.CompleteP.Examples.BilinearBlock
public import JaxHPLean.CompleteP.Model.AttentionInvariance
public import JaxHPLean.CompleteP.Attention.CausalTraining
public import JaxHPLean.CompleteP.Attention.AttentionCoordinates
public import JaxHPLean.CompleteP.Remainder.WholeGroupAnalytic
public import JaxHPLean.CompleteP.Remainder.FinalBiasLaziness
public import JaxHPLean.CompleteP.Remainder.WholeGroupBatchLimit
public import JaxHPLean.CompleteP.Weights.WeightTypical

public import JaxHPLean.DesiderataProofs
public import JaxHPLean.MuP.LinearNetwork.BoundedSteps
public import JaxHPLean.MuP.ScalarReLU.FirstStep
public import JaxHPLean.Networks.DenseStability
public import JaxHPLean.Networks.ConstrainedTraining
public import JaxHPLean.Optimizers.Constrained

/-!
# Blueprint tags for the results that the desiderata rest on

`Desiderata.lean` tags the desiderata, the assumptions, and the proved and refuted results.
`Conjectures.lean` tags the open theorems. This file only tags supporting definitions and
results. It declares nothing. `Desiderata.lean` imports it, so that Lean's own dependency
graph links each desideratum to the results below it. The reading order is
in `blueprint/src/content.tex`.
-/

@[expose] public section

/-! ## Mean square and Gaussian sums -/

attribute [blueprint "def:mean-square" (title := /-- Mean square -/)
  (statement := /-- For $x \in \mathbb{R}^n$, the mean squared coordinate
    $\mathrm{MS}(x) = \frac1n \sum_i x_i^2$. -/)]
  JaxHPLean.meanSquare
attribute [blueprint "def:has-mean" (title := /-- A finite expectation with a given value -/)
  (statement := /-- The function $f$ is integrable under $\mu$, and $\int f\,d\mu = q$.
    Integrability is part of the claim, because Lean gives the value 0 to the integral of a
    function that is not integrable. -/)]
  JaxHPLean.HasMean
attribute [blueprint "lem:gaussian-row" (title := /-- A Gaussian row applied to a fixed vector -/)
  (statement := /-- Let $w_1, \dots, w_n$ be independent with law $\mathcal N(0, v/n)$, and let
    $x \in \mathbb{R}^n$ be fixed. Then $\sum_i x_i w_i$ has law
    $\mathcal N(0, v\,\mathrm{MS}(x))$, with the mean square of \cref{def:mean-square}. -/)
  (proof := /-- Induction over the coordinates: the sum of independent centred Gaussian numbers is
    Gaussian, and the variances add. -/)
  (latexEnv := "lemma")] JaxHPLean.GaussianMatrix.row_hasLaw
attribute [blueprint "lem:relu-second-moment" (title := /-- ReLU halves the second moment -/)
  (statement := /-- If $Z$ has law $\mathcal N(0, v)$, then $\mathbb E \max(Z, 0)^2 = v/2$. -/)
  (proof := /-- The law is symmetric and $\max(z,0)^2 + \max(-z,0)^2 = z^2$. -/)
  (latexEnv := "lemma")] JaxHPLean.gaussian_relu_second_moment

/-! ## Dense chains: description, initialization and training -/

attribute [blueprint "def:dense-layer" (title := /-- Dense layer -/)
  (statement := /-- A layer without bias. It has an input size and an output size, each a fixed
    number or the width $n$; an activation, the identity or ReLU; and three integers $f$, $s$
    and $r$. The forward multiplier is $n^{f/2}$, the standard deviation of the initial weights
    is $n^{s/2}$, and the learning rate is $n^{r/2}$ times the base rate. A network is a list
    of such layers. -/)]
  JaxHPLean.FC.Layer
attribute [blueprint "def:dense-eval" (title := /-- Output of a chain -/)
  (statement := /-- The output of a list of layers at width $n$. A layer with activation $\phi$,
    forward integer $f$ and weights $W$ maps $x$ to $\phi(n^{f/2}\, W x)$, coordinate by
    coordinate, and the layers are applied in order. -/)]
  JaxHPLean.FC.eval
attribute [blueprint "def:dense-recipe" (title := /-- The three recipes -/)
  (statement := /-- What a recipe asks of one layer. The first layer is the one with a fixed input
    size, the last layer the one with a fixed output size.

    Standard: all multipliers are $1$ and all learning rates are the base rate. The standard
    deviation is $1$ in the first layer and $n^{-1/2}$ in the others.

    Maximal update: all multipliers are $1$. In the first, the middle and the last layers the
    standard deviation is $1$, $n^{-1/2}$ and $n^{-1}$, and the learning rate is $n$, $1$ and
    $n^{-1}$ times the base rate.

    Neural tangent: all standard deviations are $1$ and all learning rates are the base rate. The
    multiplier is $1$ in the first layer and $n^{-1/2}$ in the others. -/)]
  JaxHPLean.FC.Recipe.layer
attribute [blueprint "def:dense-law" (title := /-- Law of the output at initialization -/)
  (statement := /-- The law of the output of a chain at width $n$ when its input has a given law.
    Each layer draws its weights independently of its input and of the earlier layers, with
    independent entries $\mathcal N(0, n^s)$, where $s$ is the standard-deviation integer. -/)]
  JaxHPLean.FC.runLaw
attribute [blueprint "thm:dense-mean-square"
  (title := /-- Exact expected mean square at initialization -/)
  (statement := /-- Take a chain whose sizes fit together, a fixed input $x$, and a width $n \ge 1$
    at which no layer has output size $0$. The expected mean square of the output under
    \cref{def:dense-law} is exactly $c\, n^{e/2}\, \mathrm{MS}(x)$. Here $c$ is the product of
    the fixed input sizes and of one factor $\frac12$ for each ReLU layer. The integer $e$ is the
    sum over the layers of $g + 2f + 2s$, with $g = 2$ if the input size of the layer is $n$ and
    $g = 0$ if it is fixed. This concerns initialization only. -/)
  (proof := /-- Induction over the layers. Given its input, each coordinate before the activation is
    a centred Gaussian with variance proportional to the mean square of the input
    (\cref{lem:gaussian-row}), so a layer multiplies the expected mean square by a fixed
    factor, which contains $\frac12$ for ReLU (\cref{lem:relu-second-moment}). -/)]
  JaxHPLean.FC.chain_initialization_fixed
attribute [blueprint "def:dense-criterion" (title := /-- Exponent criterion -/)
  (statement := /-- A test on the integers of a chain, which a computer can decide. Let $e_k$ be the
    sum of $g + 2f + 2s$ over the first $k$ layers, with $g = 2$ if the input size of the layer is
    $n$ and $g = 0$ if it is fixed. The test asks that $e_k = 0$ after every hidden layer and that
    the sum over the whole chain is at most $0$. -/)]
  JaxHPLean.FC.stableInit
attribute [blueprint "thm:dense-criterion" (title := /-- The exponent criterion is exact -/)
  (statement := /-- For a valid chain (\cref{def:valid}), the test \cref{def:dense-criterion}
    succeeds if and only if, for every nonzero input, the expected mean square of every
    hidden layer is one positive number at all widths $n \ge 1$, and that of the output is bounded
    over all widths. The chain can have any depth. -/)
  (proof := /-- By \cref{thm:dense-mean-square} the expected mean square after $k$ layers is
    a positive constant times $n^{e_k/2}$. Equal values at the widths $1$ and $4$ force $e_k = 0$,
    and a bound along the square widths forces the last exponent to be at most $0$. -/)]
  JaxHPLean.FC.stable_initialization_iff
attribute [blueprint "def:same-scaling" (title := /-- Equal up to rescaling the weights -/)
  (statement := /-- A test on two chains. They have the same length, and at each position the two
    layers have the same sizes, the same activation, the same $f + s$ and the same $2f + r$, with
    the integers of \cref{def:dense-layer}. -/)]
  JaxHPLean.FC.sameScalings
attribute [blueprint "def:valid" (title := /-- Dense width family -/)
  (statement := /-- A chain of at least two layers of \cref{def:dense-layer}, from a fixed positive
    input size through hidden layers of one shared width $n$ to a fixed positive output size. The
    last layer is linear; every other layer has identity or ReLU activation. -/)]
  JaxHPLean.FC.valid
attribute [blueprint "def:dense-loss" (title := /-- Loss on one sample -/)
  (statement := /-- Half the squared distance between the output of the chain and the target, as a
    function of all weights. -/)]
  JaxHPLean.FC.trainLoss
attribute [blueprint "def:dense-field" (title := /-- The flow that training follows -/)
  (statement := /-- For each weight: minus the base rate $\eta$, times $n^{r/2}$ with $r$ the
    learning-rate integer of its layer, times the derivative of \cref{def:dense-loss} in that
    weight with all other weights fixed. One step of Euler's method on this field is one step of
    SGD. Where the loss is not differentiable in a weight, as can happen at a ReLU kink, Lean's
    derivative is $0$ by convention. -/)]
  JaxHPLean.FC.trainField

attribute [blueprint "def:trained" (title := /-- Training of a dense chain -/)
  (statement := /-- The weights after $t$ steps, as a function of a draw $z$: the draw times the
    declared standard deviation of each layer, then $t$ steps of an explicit Runge--Kutta method on
    the field \cref{def:dense-field}, where step $t$ uses its own sample. The law of $z$ is not part
    of the definition. -/)]
  JaxHPLean.FC.trained
attribute [blueprint "lem:rescaling" (title := /-- Rescaling carries training to training -/)
  (statement := /-- If two chains agree up to rescaling the weights (\cref{def:same-scaling}), then
    from every draw, for every $n \ge 1$ and after every number of steps of \cref{def:trained}, they
    compute the same values at every layer, on every input. -/)
  (proof := /-- Multiplying the weights of each layer by the ratio of the two forward factors is
    linear. It keeps the value of every layer, and it carries the training field of one chain to
    that of the other because the learning rates differ by the square of that ratio. By
    \cref{lem:rk-step-map} it carries every Runge--Kutta step. -/)
  (latexEnv := "lemma")] JaxHPLean.FC.rescaling_invariance

/-! ## Runge–Kutta steps -/

attribute [blueprint "def:tableau" (title := /-- Explicit Runge–Kutta method -/)
  (statement := /-- The coefficients of the method, as rational numbers. Row $i$ of the list $a$
    holds the coefficients of the earlier stages in stage $i$, and the list $b$ holds the weights of
    the stages in the step. The step size is not stored here: it is part of the vector field. -/)]
  JaxHPLean.RungeKutta.Tableau
attribute [blueprint "def:rk-step" (title := /-- One Runge–Kutta step -/)
  (statement := /-- One step of a method (\cref{def:tableau}) on the flow $\theta' = G(\theta)$. The
    stages are $k_i = G\bigl(\theta + \sum_{j<i} a_{ij} k_j\bigr)$, and the step returns
    $\theta + \sum_i b_i k_i$. -/)]
  JaxHPLean.RungeKutta.Tableau.step
attribute [blueprint "lem:rk-step-map" (title := /-- Linear maps carry steps to steps -/)
  (statement := /-- Let $M$ be a linear map, and let two vector fields satisfy
    $H(\varphi + M v) = M\, G(\theta + v)$ for all $v$. Then, for every method, the step
    (\cref{def:rk-step}) on $H$ from $\varphi$ changes $\varphi$ by $M$ applied to the change that
    the step on $G$ makes to $\theta$. -/)
  (proof := /-- By induction over the rows, $M$ carries each stage of the step on $G$ to the stage
    of the step on $H$, since every stage argument is a linear combination of earlier stages. -/)
  (latexEnv := "lemma")] JaxHPLean.RungeKutta.step_map
attribute [blueprint "def:rk-stability" (title := /-- Stability polynomial -/)
  (statement := /-- $R(z)$ is the result of one step (\cref{def:rk-step}) on the scalar flow
    $r' = z r$ from $r = 1$. It is the factor by which a step multiplies a solution of this
    flow. -/)]
  JaxHPLean.RungeKutta.Tableau.stability
attribute [blueprint "lem:rk-linear" (title := /-- A step on a linear flow -/)
  (statement := /-- Let $H(y + s v) = z s\, v$ for all real $s$: along the line through $y$ in the
    direction $v$ the flow is linear, with rest point $y$. Then a step of any method takes $y + v$
    to $y + R(z)\, v$, with $R$ the polynomial of \cref{def:rk-stability}. -/)
  (proof := /-- Apply \cref{lem:rk-step-map} to the linear map $s \mapsto s v$. -/)
  (latexEnv := "lemma")] JaxHPLean.RungeKutta.step_eigen
attribute [blueprint "lem:euler-polynomial" (title := /-- Stability polynomial of SGD -/)
  (statement := /-- For Euler's method, $R(z) = 1 + z$. -/)
  (latexEnv := "lemma")] JaxHPLean.RungeKutta.euler_stability
attribute [blueprint "lem:heun-polynomial" (title := /-- Stability polynomial of Heun's method -/)
  (statement := /-- For Heun's method, $R(z) = 1 + z + \frac{z^2}{2}$. -/)
  (latexEnv := "lemma")] JaxHPLean.RungeKutta.heun_stability
attribute [blueprint "lem:rk4-polynomial" (title := /-- Stability polynomial of RK4 -/)
  (statement := /-- For the classical method with four stages,
    $R(z) = 1 + z + \frac{z^2}{2} + \frac{z^3}{6} + \frac{z^4}{24}$. -/)
  (latexEnv := "lemma")] JaxHPLean.RungeKutta.rk4_stability

/-! ## The linear network: one hidden identity layer, scalar input and output -/

attribute [blueprint "def:linear-param" (title := /-- Parametrization of the linear network -/)
  (statement := /-- Four numbers at one width: a multiplier $m$ of the output, the standard
    deviation $\sigma$ of the output weights at initialization, a learning rate for the input
    weights and one for the output weights. The input weights always start with standard deviation
    $1$. -/)]
  JaxHPLean.MuP.Param
attribute [blueprint "def:linear-output" (title := /-- Output of the linear network -/)
  (statement := /-- With $n$ hidden units, input weights $u_i$ and output weights $v_i$, the output
    at a real input $x$ is $f(x) = m\, x \sum_i u_i v_i$, with $m$ the multiplier of
    \cref{def:linear-param}. -/)]
  JaxHPLean.MuP.out
attribute [blueprint "def:linear-sp" (title := /-- Standard parametrization -/)
  (statement := /-- Multiplier $1$, output weights of standard deviation $1/\sqrt n$, and the
    learning rate $\eta$ for all weights. -/)]
  JaxHPLean.MuP.sp
attribute [blueprint "def:linear-nt" (title := /-- Neural tangent parametrization -/)
  (statement := /-- Multiplier $1/\sqrt n$, output weights of standard deviation $1$, and the
    learning rate $\eta$ for all weights. -/)]
  JaxHPLean.MuP.ntp
attribute [blueprint "def:linear-mup" (title := /-- Maximal update parametrization -/)
  (statement := /-- Multiplier $1$, output weights of standard deviation $1/n$, learning rate $\eta
    n$ for the input weights and $\eta/n$ for the output weights. -/)]
  JaxHPLean.MuP.mup
attribute [blueprint "def:linear-law" (title := /-- The random draw -/)
  (statement := /-- One pair $(z_i, w_i)$ of independent standard normal numbers for each of the $n$
    hidden units, independent across the units. -/)]
  JaxHPLean.MuP.drawLaw
attribute [blueprint "def:linear-init" (title := /-- Initial weights -/)
  (statement := /-- The weights made from a draw: $u_i = z_i$ and $v_i = \sigma w_i$, with $\sigma$
    the standard deviation in \cref{def:linear-param}. -/)]
  JaxHPLean.MuP.init
attribute [blueprint "def:linear-step" (title := /-- One step of SGD -/)
  (statement := /-- On a sample $(x, y)$ with loss $\frac12 (f(x) - y)^2$, every weight moves by
    minus its learning rate times the derivative of the loss in that weight, all other weights held
    fixed. -/)]
  JaxHPLean.MuP.step
attribute [blueprint "def:linear-train" (title := /-- Training by SGD -/)
  (statement := /-- Steps of \cref{def:linear-step}, where step $t = 0, 1, \dots$ uses the sample
    $(x_t, y_t)$ of a given sequence. -/)]
  JaxHPLean.MuP.train
attribute [blueprint "def:linear-stats" (title := /-- Three statistics of the weights -/)
  (statement := /-- The hidden mean square $A = \frac1n \sum_i u_i^2$, the scaled mean square
    $B = \frac{1}{n \sigma^2} \sum_i v_i^2$ of the output weights, and the output at input one,
    $F = f(1)$. -/)]
  JaxHPLean.MuP.stats
attribute [blueprint "def:linear-stats-step" (title := /-- One step on the three statistics -/)
  (statement := /-- For a sample $(x, y)$ and $\chi = x F - y$, the map
    \[ A' = A - 2 a_1 \chi x F + a_2 \chi^2 x^2 B, \qquad
       B' = B - 2 b_1 \chi x F + b_2 \chi^2 x^2 A, \]
    \[ F' = F - \chi x (k_1 B + k_2 A) + r \chi^2 x^2 F . \]
    It has seven coefficients $a_1, a_2, b_1, b_2, k_1, k_2, r$. -/)]
  JaxHPLean.MuP.statsStep
attribute [blueprint "thm:linear-closure" (title := /-- Training closes in three statistics -/)
  (statement := /-- At every width $n \ge 1$ and with $\sigma \ne 0$, the statistics
    (\cref{def:linear-stats}) after a step of SGD (\cref{def:linear-step}) are the map
    \cref{def:linear-stats-step} of the prior statistics. The seven coefficients depend only on the
    parametrization and the width. The identity is exact: no limit and no probability are
    involved. -/)
  (proof := /-- In closed form, a step replaces $(u_i, v_i)$ by a linear combination of the two that
    is the same for all units. So $\sum u_i^2$, $\sum v_i^2$ and $\sum u_i v_i$ after the step are
    combinations of the same three sums before it. -/)]
  JaxHPLean.MuP.stats_step

/-! ### The random draw at large width -/

attribute [blueprint "lem:gram-tail" (title := /-- The averages of a draw concentrate -/)
  (statement := /-- For a draw \cref{def:linear-law} at width $n \ge 1$ and $\delta > 0$, each of
    $\frac1n \sum z_i^2$ and $\frac1n \sum w_i^2$ is at distance at least $\delta$ from $1$ with
    probability at most $\frac{2}{n \delta^2}$, and $\frac1n \sum z_i w_i$ is at distance at least
    $\delta$ from $0$ with probability at most $\frac{1}{n \delta^2}$. -/)
  (proof := /-- Chebyshev's inequality: $z_i^2$ and $w_i^2$ have variance $2$ and $z_i w_i$ has
    variance $1$. -/)
  (latexEnv := "lemma")] JaxHPLean.MuP.gram_tail
attribute [blueprint "lem:limit-concentrated" (title :=
    /-- Limits of continuous functions of the averages -/)
  (statement := /-- Let $H$ be continuous at $(1, 1, 0)$. As $n$ grows, $H$ evaluated at
    $\bigl(\frac1n \sum z_i^2, \frac1n \sum w_i^2, \frac1n \sum z_i w_i\bigr)$ converges to
    $H(1, 1, 0)$ in probability. -/)
  (proof := /-- Continuity turns an error of $H$ into an error of one of the three averages, and
    \cref{lem:gram-tail} bounds the probability of each. -/)
  (latexEnv := "lemma")] JaxHPLean.MuP.tendsto_gram
attribute [blueprint "lem:limit-tight" (title :=
    /-- Limits with one bounded argument that need not converge -/)
  (statement := /-- Let $H$ be continuous on $\mathbb{R}^4$ with $H(1, 1, F, 0) = 0$ for every $F$.
    As $n$ grows, $H$ evaluated at $\bigl(\frac1n \sum z_i^2, \frac1n \sum w_i^2,
    \sqrt n \cdot \frac1n \sum z_i w_i, \frac1n\bigr)$ converges to $0$ in probability. -/)
  (proof := /-- The third argument stays in a bounded interval with probability close to one,
    uniformly in the width. On a compact box $H$ is uniformly continuous, and \cref{lem:gram-tail}
    controls the first two arguments. -/)
  (latexEnv := "lemma")] JaxHPLean.MuP.tendsto_zero_of_tight
attribute [blueprint "lem:anti-concentration" (title :=
    /-- The scaled cross term avoids every point -/)
  (statement := /-- For every width $n \ge 1$, every number $c$ and every $\kappa > 0$, the
    probability that both $\bigl|\sqrt n \cdot \frac1n \sum z_i w_i - c\bigr| < \kappa$ and
    $\frac1n \sum z_i^2 \ge \frac12$ is at most $2 \kappa$. -/)
  (proof := /-- Given the $z_i$, the sum $\sum z_i w_i$ is Gaussian with variance $\sum z_i^2$
    (\cref{lem:gaussian-row}), and a Gaussian density is at most its value at the mean. -/)
  (latexEnv := "lemma")] JaxHPLean.MuP.cross_small

/-! ### What one step changes -/

attribute [blueprint "def:linear-movement" (title := /-- Movement of the hidden features -/)
  (statement := /-- Between two sets of weights, $\frac1n \sum_i (u_i' - u_i)^2$: the mean squared
    change of the hidden features at input $1$. -/)]
  JaxHPLean.MuP.movement
attribute [blueprint "def:linear-tangent" (title := /-- Linear part of the output change -/)
  (statement := /-- The derivative at the start of the output at $x$ along the straight segment from
    the old weights to the new ones. -/)]
  JaxHPLean.MuP.tangent
attribute [blueprint "def:linear-remainder" (title := /-- Taylor remainder of the output change -/)
  (statement := /-- The change of the output at $x$ from the old weights to the new ones, minus its
    linear part (\cref{def:linear-tangent}). -/)]
  JaxHPLean.MuP.remainder
attribute [blueprint "lem:linear-step-observables" (title :=
    /-- Movement, tangent and remainder of one step -/)
  (statement := /-- Take one SGD step on the sample $(x', y')$, at width $n \ge 1$ and with
    $\sigma \ne 0$. Let $(A, B, F)$ be the statistics before the step, $\chi = x' F - y'$, and
    $a_2, k_1, k_2, r$ the coefficients of the parametrization. Then the movement
    (\cref{def:linear-movement}) is $a_2 \chi^2 x'^2 B$, the tangent
    (\cref{def:linear-tangent}) at $x$ is $-x\, x' \chi (k_1 B + k_2 A)$, and the remainder
    (\cref{def:linear-remainder}) at $x$ is $r \chi^2 x'^2 x F$. -/)
  (latexEnv := "lemma")] JaxHPLean.MuP.step_observables

/-! ### Maximal update under SGD -/

attribute [blueprint "def:mup-limit" (title := /-- The limiting statistics under maximal update -/)
  (statement := /-- $(A_t, B_t, F_t)$ comes after $t$ steps of \cref{def:linear-stats-step}
    starting at $(1, 1, 0)$, with the coefficients $a_1 = b_1 = k_1 = k_2 = \eta$ and
    $a_2 = b_2 = r = \eta^2$. Step $t$ uses the sample $(x_t, y_t)$. -/)]
  JaxHPLean.MuP.mupLimit
attribute [blueprint "thm:linear-mup-init" (title := /-- Maximal update starts stable -/)
  (statement := /-- Under \cref{def:linear-mup}, at initialization and as the width grows, the
    output at every fixed input converges to $0$ in probability, and the hidden mean square
    $A$ converges to $1$ in probability. -/)]
  JaxHPLean.MuP.mup_stable_init
attribute [blueprint "thm:linear-mup-limit" (title :=
    /-- Training has a limit under maximal update -/)
  (statement := /-- Under \cref{def:linear-mup} and SGD at a fixed rate $\eta$, for every sequence
    of samples, every number $t$ of steps and every input $x$, the output after $t$ steps converges
    in probability to the number $x F_t$ of \cref{def:mup-limit} as the width grows. -/)
  (proof := /-- Under maximal update the seven coefficients do not depend on the width. So by
    \cref{thm:linear-closure} the output after $t$ steps is one continuous function of the three
    averages of the draw, and \cref{lem:limit-concentrated} applies. -/)]
  JaxHPLean.MuP.mup_training_limit
attribute [blueprint "thm:linear-mup-movement" (title :=
    /-- Feature movement has a limit under maximal update -/)
  (statement := /-- Under \cref{def:linear-mup} and SGD at a fixed rate $\eta$, the mean squared
    movement of the hidden features (\cref{def:linear-movement}) in step $t$ converges in
    probability to $\eta^2 (x_t F_t - y_t)^2 x_t^2 B_t$ as the width grows. This number can be
    zero, for example when the limit already fits the sample. -/)]
  JaxHPLean.MuP.mup_feature_movement
attribute [blueprint "lem:linear-mup-first-movement" (title :=
    /-- Feature movement of the first step -/)
  (statement := /-- At the first step the limit $\eta^2 (x_0 F_0 - y_0)^2 x_0^2 B_0$ of the movement
    is $(\eta x_0 y_0)^2$. -/)
  (proof := /-- The limit starts with $F_0 = 0$ and $B_0 = 1$. -/)
  (latexEnv := "lemma")] JaxHPLean.MuP.mupMovement_zero
attribute [blueprint "thm:linear-mup-taylor" (title :=
    /-- Tangent and remainder converge under maximal update -/)
  (statement := /-- Under \cref{def:linear-mup} and SGD at a fixed rate $\eta$, the tangent of step
    $t$ at input $x$ converges in probability to $-x\, x_t (x_t F_t - y_t)(\eta B_t + \eta A_t)$,
    and the Taylor remainder to $\eta^2 (x_t F_t - y_t)^2 x_t^2\, x F_t$, as the width grows. -/)]
  JaxHPLean.MuP.mup_step_limit
attribute [blueprint "lem:linear-mup-first-linear" (title :=
    /-- The first step is linear in the limit -/)
  (statement := /-- The limit $\eta^2 (x_0 F_0 - y_0)^2 x_0^2\, x F_0$ of the Taylor remainder of
    the first step is $0$. -/)
  (proof := /-- The limit starts with $F_0 = 0$. -/)
  (latexEnv := "lemma")] JaxHPLean.MuP.mupRemainder_zero
attribute [blueprint "thm:linear-mup-not-lazy" (title := /-- Maximal update is not lazy -/)
  (statement := /-- Under \cref{def:linear-mup} and SGD at a fixed rate $\eta$, fix a sequence of
    samples, a step $t$ and an input $x$ at which the limit
    $\eta^2 (x_t F_t - y_t)^2 x_t^2\, x F_t$ of the remainder is not zero. Then there is a number
    $c > 0$ such that, with probability tending to one as the width grows, the remainder of step
    $t$ at $x$ is at least $c$ times its tangent, in absolute value. The number $c$ may depend on
    the rate, the samples, the step and the input. -/)
  (proof := /-- By \cref{thm:linear-mup-taylor} both quantities are close to their limits, and the
    limit of the remainder is not zero. -/)]
  JaxHPLean.MuP.mup_not_lazy
attribute [blueprint "thm:linear-mup-second-step" (title := /-- The second step is not lazy -/)
  (statement := /-- Under \cref{def:linear-mup}, repeat the one sample $(1, y)$ with $y \ne 0$, at a
    fixed rate $\eta$ other than $0$ and $\frac12$. Then there is a number $c > 0$ such that, with
    probability tending to one as the width grows, the Taylor remainder of the second step at
    input $1$ is at least $c$ times its tangent, in absolute value. -/)
  (proof := /-- The limit of this remainder is $2 \eta^3 y^3 (2 \eta - 1)^2$, which is not zero, so
    \cref{thm:linear-mup-not-lazy} applies. -/)]
  JaxHPLean.MuP.mup_second_step_not_lazy

/-! ### Neural tangent and standard under SGD -/

attribute [blueprint "thm:linear-nt-init" (title := /-- Neural tangent starts bounded -/)
  (statement := /-- Under \cref{def:linear-nt}, at every width $n \ge 1$ and for every $R > 0$, the
    initial output at input $1$ is at least $R$ in absolute value with probability at most
    $1/R^2$. -/)]
  JaxHPLean.MuP.ntp_init_bounded
attribute [blueprint "thm:linear-nt-kernel" (title := /-- Neural tangent follows a fixed kernel -/)
  (statement := /-- Under \cref{def:linear-nt} and SGD at a fixed rate $\eta$, write $f_t$ for the
    network after $t$ steps. For every step $t$ and input $x$,
    $f_{t+1}(x) = f_t(x) - \eta\, (2 x x_t)\, (f_t(x_t) - y_t)$ up to an error that converges to $0$
    in probability as the width grows. This is gradient descent with the fixed kernel
    $2 x x'$. -/)
  (proof := /-- \cref{thm:linear-closure} gives the output as a continuous function of the averages
    of the draw and $1/n$. At $1/n = 0$ the mean squares $A$ and $B$ never move and the identity is
    exact, so \cref{lem:limit-tight} applies. -/)]
  JaxHPLean.MuP.ntp_kernel_regime
attribute [blueprint "thm:linear-nt-frozen" (title :=
    /-- Features do not move under neural tangent -/)
  (statement := /-- Under \cref{def:linear-nt} and SGD at a fixed rate, the mean squared movement of
    the hidden features (\cref{def:linear-movement}) in every step converges to $0$ in probability
    as the width grows. -/)]
  JaxHPLean.MuP.ntp_features_frozen
attribute [blueprint "thm:linear-nt-lazy" (title := /-- Neural tangent is lazy -/)
  (statement := /-- Under \cref{def:linear-nt} and SGD at a fixed rate, for every step, every input
    and every $\delta > 0$, the probability that the Taylor remainder of the step is more than
    $\delta$ times its tangent, in absolute value, tends to zero as the width grows. -/)
  (proof := /-- In \cref{lem:linear-step-observables} the remainder has a factor $1/n$ that the
    tangent does not have, and the two mean squares stay near $1$ by \cref{lem:limit-tight}. -/)]
  JaxHPLean.MuP.ntp_lazy
attribute [blueprint "thm:linear-sp-unstable" (title :=
    /-- The standard parametrization diverges after one step -/)
  (statement := /-- Under \cref{def:linear-sp} and SGD at a fixed rate $\eta \ne 0$, on a sample
    whose input is not zero, the output at every nonzero input after one step is larger than any
    given bound in absolute value, with probability tending to one as the width grows. -/)
  (proof := /-- The update of the output contains the hidden mean square times $\eta n$ times the
    residual. By \cref{lem:anti-concentration} the residual is away from zero with probability close
    to one, so this term dominates. -/)]
  JaxHPLean.MuP.sp_unstable

/-! ### Runge–Kutta training of the linear network -/

attribute [blueprint "def:linear-rk-train" (title :=
    /-- Runge–Kutta training of the linear network -/)
  (statement := /-- Steps of a method (\cref{def:rk-step}) on the vector field whose value is the
    change that one SGD step (\cref{def:linear-step}) makes. All stages of step $t$ use the sample
    $(x_t, y_t)$. With Euler's method this is SGD. -/)]
  JaxHPLean.MuP.rkTrain
attribute [blueprint "thm:linear-rk-closure" (title :=
    /-- Runge–Kutta training closes in three statistics -/)
  (statement := /-- At every width $n \ge 1$ and with $\sigma \ne 0$, the statistics
    (\cref{def:linear-stats}) after one Runge–Kutta step are a function of the statistics before
    it, the method, the sample and the seven coefficients. The width enters only through the
    coefficients. The identity is exact. -/)
  (proof := /-- Every stage acts on all hidden units by one common $2 \times 2$ matrix. The map from
    that matrix to the weights is linear, so by \cref{lem:rk-step-map} the step on the weights comes
    from a step on the four matrix entries. -/)]
  JaxHPLean.MuP.stats_rkStep
attribute [blueprint "thm:linear-rk-mup-limit" (title :=
    /-- Maximal update has a limit under every method -/)
  (statement := /-- Under \cref{def:linear-mup} and \cref{def:linear-rk-train} at a fixed rate, for
    every method, every sequence of samples, every number of steps and every input $x$, the output
    converges in probability to $x$ times a number, as the width grows. The number is the third
    statistic of the recursion of \cref{thm:linear-rk-closure} started from $(1, 1, 0)$. -/)]
  JaxHPLean.MuP.mup_rk_training_limit
attribute [blueprint "thm:linear-rk-mup-movement" (title :=
    /-- Feature movement converges under every method -/)
  (statement := /-- Under \cref{def:linear-mup} and \cref{def:linear-rk-train} at a fixed rate, the
    mean squared movement of the hidden features (\cref{def:linear-movement}) in every step
    converges in probability to a number that the method, the rate and the samples determine. The
    theorem does not say that this number is positive. -/)]
  JaxHPLean.MuP.mup_rk_feature_movement
attribute [blueprint "def:first-movement" (title := /-- Limiting movement of the first step -/)
  (statement := /-- A rational number computed exactly from a method, a rational rate $\eta$ and a
    rational sample $(x, y)$: the mean squared movement of the hidden features that the first step
    of the method makes under maximal update when the statistics start at their limit
    $(1, 1, 0)$. -/)]
  JaxHPLean.RungeKutta.Tableau.firstMovement
attribute [blueprint "thm:linear-rk-nt-kernel" (title :=
    /-- One Runge–Kutta step under neural tangent -/)
  (statement := /-- Under \cref{def:linear-nt} and \cref{def:linear-rk-train} at a fixed rate
    $\eta$, step $t$ multiplies the residual on its own sample $(x_t, y_t)$ by $R(-2 \eta x_t^2)$
    (\cref{def:rk-stability}), up to an error that converges to $0$ in probability as the width
    grows. -/)]
  JaxHPLean.MuP.ntp_rk_kernel_regime
attribute [blueprint "thm:linear-rk-nt-residual" (title :=
    /-- The residual after many steps under neural tangent -/)
  (statement := /-- Under \cref{def:linear-nt} and \cref{def:linear-rk-train} at a fixed rate $\eta$
    on one repeated sample $(x, y)$, the residual after $t$ steps is $R(-2 \eta x^2)^t$
    (\cref{def:rk-stability}) times the initial residual, up to an error that converges to $0$ in
    probability as the width grows. The number $t$ of steps is fixed while the width grows. -/)
  (proof := /-- At $1/n = 0$ the two mean squares stay fixed and the step follows a linear flow, so
    each step multiplies the residual by the polynomial. \cref{lem:limit-tight} carries this to
    growing width. -/)]
  JaxHPLean.MuP.ntp_rk_residual
attribute [blueprint "thm:linear-rk-nt-bounded" (title :=
    /-- Neural tangent stays bounded under every method -/)
  (statement := /-- Under \cref{def:linear-nt} and \cref{def:linear-rk-train} at a fixed rate, after
    any fixed number of steps and at any fixed input, the output is bounded in probability as the
    width grows: for every $\rho > 0$ some bound fails with probability at most $\rho$ at all large
    widths. -/)]
  JaxHPLean.MuP.ntp_rk_bounded
attribute [blueprint "thm:linear-rk-nt-frozen" (title :=
    /-- Features do not move under neural tangent, every method -/)
  (statement := /-- Under \cref{def:linear-nt} and \cref{def:linear-rk-train} at a fixed rate, the
    mean squared movement of the hidden features (\cref{def:linear-movement}) in every step
    converges to $0$ in probability as the width grows. -/)]
  JaxHPLean.MuP.ntp_rk_features_frozen

/-! ## From a declared chain to the linear network -/

attribute [blueprint "def:scalar-spec" (title := /-- The linear network as a chain -/)
  (statement := /-- Four integers that fix a chain with one hidden identity layer and scalar input
    and output: the forward integer and the standard-deviation integer of the output layer, and the
    two learning-rate integers. The input layer has multiplier $1$ and standard deviation $1$. -/)]
  JaxHPLean.FC.ScalarSpec
attribute [blueprint "def:trains-as" (title := /-- A chain trains as the linear network -/)
  (statement := /-- For every Runge--Kutta method, rate, one sample repeated at every step, width $n
    \ge 1$, draw, number of steps and scalar input $x$, the chain trained as in \cref{def:trained}
    and the linear network with the four integers of \cref{def:scalar-spec} have the same output,
    and the hidden features of the chain are $x$ times the input weights of the linear network. -/)]
  JaxHPLean.FC.TrainsAs
attribute [blueprint "thm:trains-as" (title := /-- Rescaled chains train as the linear network -/)
  (statement := /-- A chain that equals the chain of \cref{def:scalar-spec} up to rescaling the
    weights (\cref{def:same-scaling}) trains as that linear network, in the sense of
    \cref{def:trains-as}. -/)
  (proof := /-- \cref{lem:rescaling} replaces the chain by the one of the four integers. Reading
    off the two weights of each hidden unit is a linear map, so \cref{lem:rk-step-map} carries the
    steps of the chain to those of the linear network. -/)]
  JaxHPLean.FC.trains_as
attribute [blueprint "lem:nt-factor-unique" (title := /-- The residual factor is unique -/)
  (statement := /-- Under the neural tangent recipe, on a sample other than $(0, 0)$, suppose that
    for both $\kappa = a$ and $\kappa = b$, and after every number $t$ of steps, the residual is
    $\kappa^t$ times the initial residual up to an error that vanishes in probability. Then
    $a = b$. -/)
  (proof := /-- By \cref{lem:anti-concentration} the initial residual stays away from zero on at
    least half of the draws, so after one step two different factors would give different
    residuals. -/)
  (latexEnv := "lemma")] JaxHPLean.Desiderata.nt_factor_unique

/-! ### Every width exponent whose steps stay bounded -/

attribute [blueprint "def:bounded-steps" (title := /-- Steps that stay bounded -/)
  (statement := /-- For the four integers $(f, s, c, e)$ of \cref{def:scalar-spec}, the seven
    coefficients $a_1, a_2, b_1, b_2, k_1, k_2, r$ of \cref{def:linear-stats-step} are
    $\eta$ or $\eta^2$ times $\sqrt n$ to the powers $c - 2$, $2(c + f + s)$, $e - 2 - 2s$,
    $2(e + f - s)$, $2f + 2s + 2 + c$, $2f + 2 + e$ and $c + e + 2f$, and the initial output at
    input one is of order $\sqrt n$ to the power $f + s + 1$. The steps stay bounded when none
    of these eight powers is positive. -/)]
  JaxHPLean.FC.ScalarSpec.boundedSteps
attribute [blueprint "def:bounded-steps-freezes" (title := /-- Frozen features -/)
  (statement := /-- The powers of $a_2$ and of $r$ in \cref{def:bounded-steps} are both
    negative. -/)]
  JaxHPLean.FC.ScalarSpec.freezes
attribute [blueprint "lem:bounded-output-vanishes" (title := /-- Moving features need a vanishing
    initial output -/)
  (statement := /-- If the steps stay bounded (\cref{def:bounded-steps}) and the features do not
    freeze (\cref{def:bounded-steps-freezes}), the power of the initial output is negative. -/)
  (proof := /-- Linear arithmetic on the eight powers. -/)
  (latexEnv := "lemma")]
  JaxHPLean.FC.ScalarSpec.outputExponent_neg
attribute [blueprint "def:bounded-limit-coef" (title := /-- The limiting coefficients -/)
  (statement := /-- At a base rate $\eta$, each coefficient of \cref{def:bounded-steps} is replaced
    by its limit as the width grows: $\eta$ or $\eta^2$ when its power is zero, and $0$ when it is
    negative. -/)]
  JaxHPLean.FC.ScalarSpec.limitCoef
attribute [blueprint "def:bounded-limit-coef-rat" (title := /-- The limiting coefficients on
    rationals -/)
  (statement := /-- The coefficients of \cref{def:bounded-limit-coef} at a rational rate,
    computed on rational numbers. Cast to real numbers, they are those of
    \cref{def:bounded-limit-coef}. -/)]
  JaxHPLean.FC.ScalarSpec.limitCoefRat
attribute [blueprint "def:bounded-limit-train" (title := /-- The limiting training on rationals -/)
  (statement := /-- $t$ steps of a Runge--Kutta method on the three statistics
    (\cref{def:linear-stats}), with the limiting coefficients on rationals
    (\cref{def:bounded-limit-coef-rat}) and one sample $(x, y)$ at every step, computed on
    rational numbers. -/)]
  JaxHPLean.FC.ratStatsTrain
attribute [blueprint "def:bounded-limit-movement" (title := /-- The limiting movement on
    rationals -/)
  (statement := /-- The mean squared movement of the hidden features (\cref{def:linear-movement})
    in one step of \cref{def:bounded-limit-train}, as a function of the statistics before it. -/)]
  JaxHPLean.FC.ratMovement
attribute [blueprint "def:bounded-limit-residual" (title := /-- The limiting residual on
    rationals -/)
  (statement := /-- $x F_t - y$, where $F_t$ is the output after $t$ steps of
    \cref{def:bounded-limit-train} from the statistics $(1, 1, 0)$. -/)]
  JaxHPLean.FC.ratResidual
attribute [blueprint "lem:bounded-limit-cast" (title := /-- The rational recursion is the real
    one -/)
  (statement := /-- Cast to real numbers, \cref{def:bounded-limit-train} is the Runge--Kutta
    recursion on the three statistics of \cref{thm:linear-rk-closure} with the limiting
    coefficients, for every method, sample and number of steps. -/)
  (proof := /-- Induction on the number of steps. Every operation is a sum or a product. -/)
  (latexEnv := "lemma")]
  JaxHPLean.FC.ratStatsTrain_cast
attribute [blueprint "thm:bounded-output-limit" (title := /-- The output has an exact limit -/)
  (statement := /-- Suppose the steps stay bounded (\cref{def:bounded-steps}). For every
    Runge--Kutta method, rate, data, number of steps $t$ and input $x$, the output after $t$ steps
    (\cref{def:linear-rk-train}) at $x$ minus $x$ times the output of $t$ steps of the recursion of
    \cref{thm:linear-rk-closure} with the limiting coefficients, started from the statistics
    $(1, 1, F_0)$ with $F_0$ the initial output at input one, converges to $0$ in probability as
    the width grows. -/)
  (proof := /-- The statistics after $t$ steps are a continuous function of the initial statistics
    and the seven coefficients. The first two initial statistics converge to $1$ in probability
    (\cref{lem:gram-tail}) and the coefficients converge to their limits. -/)]
  JaxHPLean.FC.bounded_output_limit
attribute [blueprint "thm:bounded-movement-limit" (title := /-- The feature movement has an exact
    limit -/)
  (statement := /-- Under the hypotheses of \cref{thm:bounded-output-limit}, the mean squared
    movement of the hidden features in step $t$ minus the movement of the limiting recursion at
    the statistics after its $t$ steps converges to $0$ in probability. -/)
  (proof := /-- As for \cref{thm:bounded-output-limit}: the movement is a continuous function of
    the statistics before the step and the coefficients. -/)]
  JaxHPLean.FC.bounded_movement_limit

/-! ## One hidden ReLU layer, first step -/

attribute [blueprint "def:relu-network" (title := /-- The ReLU network -/)
  (statement := /-- A chain with scalar input and output and one hidden ReLU layer, with the
    exponents of maximal update. -/)]
  JaxHPLean.FC.ReLU.network
attribute [blueprint "def:relu-step" (title := /-- One SGD step of the ReLU network -/)
  (statement := /-- On the sample $(1, y)$ with half squared error, every weight of
    \cref{def:relu-network} moves by minus its learning rate times the derivative of the loss. The
    rate is $\eta n$ for the input weights and $\eta/n$ for the output weights. Where the loss is
    not differentiable in a weight, Lean's derivative is $0$ by convention. -/)]
  JaxHPLean.FC.ReLU.step
attribute [blueprint "lem:pair-limit" (title := /-- Law of large numbers for two averages -/)
  (statement := /-- Let $\varphi$ and $\psi$ be square-integrable functions of the draw of one
    hidden unit, with means $a$ and $b$, and let $H$ be continuous at $(a, b)$. As the width grows,
    $H$ of the averages of $\varphi$ and $\psi$ over the units converges to $H(a, b)$ in
    probability. The two functions can depend on each other. -/)
  (latexEnv := "lemma")] JaxHPLean.FC.ReLU.pair_limit
attribute [blueprint "thm:relu-init" (title := /-- The ReLU network starts stable -/)
  (statement := /-- At initialization, the output of \cref{def:relu-network} at input $1$ converges
    to $0$ in probability as the width grows. -/)]
  JaxHPLean.FC.ReLU.stable_initialization
attribute [blueprint "thm:relu-movement" (title := /-- First-step movement of the ReLU network -/)
  (statement := /-- In the first step \cref{def:relu-step} from the Gaussian initialization, the
    mean squared movement of the hidden preactivations converges to $\eta^2 y^2 / 2$ in probability
    as the width grows. This concerns the first step and the input $1$ only. -/)
  (proof := /-- Almost surely no input weight is zero, so the derivative of ReLU exists at every
    unit. The movement is then a continuous function of two averages over the units, whose means are
    $0$ and $\frac12$, and \cref{lem:pair-limit} applies. -/)]
  JaxHPLean.FC.ReLU.feature_learning

/-! ## Gaussian residual networks of any width and depth -/

attribute [blueprint "def:gaussian-block" (title := /-- Gaussian residual block -/)
  (statement := /-- For a stream $x \in \mathbb{R}^n$ and matrices $U$ of size $m \times n$ and $V$
    of size $n \times m$, the map $x \mapsto x + a\, V\, \mathrm{ReLU}(U x)$, with a fixed branch
    scale $a$. -/)]
  JaxHPLean.GaussianNetwork.block
attribute [blueprint "def:gaussian-run" (title := /-- Law of the stream after many blocks -/)
  (statement := /-- The law of the stream after a list of blocks \cref{def:gaussian-block} with
    given bottleneck widths. For each block two new matrices are drawn, independent of the stream
    that reaches it, with independent entries $U \sim \mathcal N(0, u/n)$ and
    $V \sim \mathcal N(0, v/m)$. The bottleneck width $m$ can differ from block to block. -/)]
  JaxHPLean.GaussianNetwork.runLaw
attribute [blueprint "lem:gaussian-block-mean" (title :=
    /-- Expected displacement after one block -/)
  (statement := /-- For fixed $x$ and $z$ in $\mathbb{R}^n$ and one block with fresh matrices, the
    expected mean square of the new stream minus $z$ is
    $\mathrm{MS}(x - z) + a^2 \frac{uv}{2}\, \mathrm{MS}(x)$. -/)
  (proof := /-- Given $U$, each coordinate of $V\, \mathrm{ReLU}(Ux)$ is a centred Gaussian
    (\cref{lem:gaussian-row}), so the cross term vanishes. The mean over $U$ brings the factor
    $\frac12$ of \cref{lem:relu-second-moment}. -/)
  (latexEnv := "lemma")] JaxHPLean.GaussianNetwork.block_displacement
attribute [blueprint "thm:gaussian-mean-square"
  (title := /-- Exact expected mean square after L blocks -/)
  (statement := /-- If the input law has expected mean square $q$, then after $L$ blocks
    (\cref{def:gaussian-run}) the expected mean square is exactly
    $(1 + a^2 \frac{uv}{2})^L q$ for all positive stream and bottleneck widths. -/)
  (proof := /-- Induction over the blocks with \cref{lem:gaussian-block-mean}. -/)]
  JaxHPLean.GaussianNetwork.network_meanSquare
attribute [blueprint "thm:gaussian-displacement" (title :=
    /-- Exact expected displacement after L blocks -/)
  (statement := /-- From a fixed input $z$, the expected mean square of the stream after $L$
    blocks minus $z$ is exactly $\bigl((1 + a^2 \frac{uv}{2})^L - 1\bigr)\, \mathrm{MS}(z)$. -/)
  (proof := /-- Induction over the blocks with \cref{lem:gaussian-block-mean}. -/)]
  JaxHPLean.GaussianNetwork.network_displacement
attribute [blueprint "thm:gaussian-depth-limit"
  (title := /-- Depth limit of the expected mean square -/)
  (statement := /-- Let the depth $L$ grow, with a branch scale $a_L$ such that $L a_L^2 \to s$ and
    input laws whose expected mean square tends to $q_0$. Then the expected mean square
    after $L$ blocks tends to $e^{s u v / 2} q_0$. The stream width and all bottleneck widths can
    change with $L$ in any way. -/)]
  JaxHPLean.GaussianNetwork.network_meanSquare_limit
attribute [blueprint "thm:gaussian-skip-limit" (title :=
    /-- Branch scale 1/L leaves the stream at its input -/)
  (statement := /-- With the branch scale $1/L$ and fixed inputs $z_L$ whose mean square
    converges, the expected mean square of the displacement after $L$ blocks tends to $0$ as $L$
    grows. -/)]
  JaxHPLean.GaussianNetwork.skip_limit
attribute [blueprint "thm:gaussian-uniform" (title := /-- A bound for every depth -/)
  (statement := /-- If the number $L$ of blocks and the branch scale satisfy $L a^2 \le 1$, and the
    input law has expected mean square $q$, then the expected mean square after the $L$
    blocks lies between $q$ and $e^{u v / 2} q$, for all widths. -/)]
  JaxHPLean.GaussianNetwork.uniform_meanSquare

/-! ## The residual-chain checker -/

attribute [blueprint "def:checker-node" (title := /-- Residual node with a moment claim -/)
  (statement := /-- A step $h \mapsto h + s\, b(h)$ of a stream, given by the name of the branch
    $b$, a rational scale $s$ and a rule. The rule is a claim about $b$: orthogonal with variance
    $v$, aligned with numbers $d$ and $v$, a budget $\kappa$, or unknown. -/)]
  JaxHPLean.Node
attribute [blueprint "def:checker-check" (title := /-- The executable check -/)
  (statement := /-- A test on a list of nodes (\cref{def:checker-node}). The budget of a node is
    $s^2 v$ for an orthogonal rule, $2 s d + s^2 v$ for an aligned rule and $\kappa$ for a budget
    rule. The test asks for each node that the rule is not unknown, that $1$ plus the budget is at
    least $0$, that $v \ge 0$ if the rule has a $v$, and that $s \ge 0$ if the rule is aligned.
    It looks only at these rational numbers, never at the branches. -/)]
  JaxHPLean.check
attribute [blueprint "def:checker-factor" (title := /-- The reported growth factor -/)
  (statement := /-- The product over the nodes (\cref{def:checker-node}) of $1$ plus the budget of
    the node. -/)]
  JaxHPLean.factor
attribute [blueprint "def:checker-contracts" (title := /-- The contracts hold -/)
  (statement := /-- At each node, for the incoming stream $h$ and branch $b$, both mean squares
    and the pairing $\frac1n \langle h, b\rangle$ are integrable and the claim of the rule is true.
    Orthogonal: the mean of the pairing is $0$ and $\mathbb E\,\mathrm{MS}(b) \le
    v\, \mathbb E\,\mathrm{MS}(h)$. Aligned: the first mean is at most
    $d\, \mathbb E\,\mathrm{MS}(h)$ instead. Budget: $2 s$ times the first mean plus $s^2$ times
    the second is at most $\kappa\, \mathbb E\,\mathrm{MS}(h)$. The checker does not prove
    this: it is a hypothesis for whoever uses it. -/)]
  JaxHPLean.ContractsHold
attribute [blueprint "thm:checker-soundness" (title := /-- The checker is sound -/)
  (statement := /-- If the test \cref{def:checker-check} accepts a list of nodes and the contracts
    \cref{def:checker-contracts} hold, then the expected mean square after the nodes is at most the
    factor \cref{def:checker-factor} times the expected mean square before them. Acceptance alone
    proves nothing about a branch. -/)
  (proof := /-- Induction over the nodes. For one node, expand the mean square of $h + s b$ into the
    mean square of $h$, the pairing and the mean square of $b$. -/)]
  JaxHPLean.checker_sound
attribute [blueprint "thm:checker-example" (title := /-- A chain with proved contracts -/)
  (statement := /-- For one scalar node $1 + \frac14 V\, \mathrm{ReLU}(U)$ with independent standard
    normal $U$ and $V$, the contract \cref{def:checker-contracts} of the orthogonal rule with
    $v = \frac12$ holds, and the expected mean square of the output is exactly $\frac{33}{32}$. -/)]
  JaxHPLean.GaussianBlock.closed_example

/-! ## AdamW -/

attribute [blueprint "def:adamw-step" (title := /-- One step of AdamW -/)
  (statement := /-- For one number with weight $w$, moments $m$ and $v$, gradient $g$ and $t$
    completed steps: $m' = \beta_1 m + (1 - \beta_1) g$, $v' = \beta_2 v + (1 - \beta_2) g^2$ and
    \[ w' = (1 - \eta \lambda) w - \eta\,
       \frac{m' / (1 - \beta_1^{t+1})}{\sqrt{v' / (1 - \beta_2^{t+1})} + \epsilon}, \]
    with rate $\eta$, weight decay $\lambda$ and $\epsilon$ outside the square root. -/)]
  JaxHPLean.AdamW.step
attribute [blueprint "def:adamw-train" (title := /-- Training by AdamW -/)
  (statement := /-- The step \cref{def:adamw-step} on every coordinate of a vector of weights. The
    network sees each weight times a fixed scale, and the gradient in the weight is the gradient in
    that product times the scale. The gradient can be any function of the step and of the whole
    vector, and rate, $\epsilon$ and decay can depend on the step and the coordinate. -/)]
  JaxHPLean.AdamW.train
attribute [blueprint "lem:adamw-first" (title := /-- The first step of AdamW -/)
  (statement := /-- With $\beta_1 < 1$, $\beta_2 < 1$ and both moments zero, the first step
    (\cref{def:adamw-step}) is $w' = (1 - \eta \lambda) w - \eta\, \frac{g}{|g| + \epsilon}$. Both
    $\beta$ cancel. -/)
  (latexEnv := "lemma")] JaxHPLean.AdamW.first_step
attribute [blueprint "lem:adamw-displacement" (title :=
    /-- One AdamW step is at most a constant times its rate -/)
  (statement := /-- Let $0 \le \beta_1 < \sqrt{\beta_2}$ and $0 < \beta_2 < 1$, let the moments
    start at zero and let $\epsilon > 0$. Then, at every step of \cref{def:adamw-train} and
    whatever the gradients were, the new weight differs from $(1 - \eta \lambda) w$ by at most
    \[ |\eta|\, K_\beta, \qquad
       K_\beta = \frac{1}{\sqrt{1 - \beta_2}\, \bigl(1 - \beta_1 / \sqrt{\beta_2}\bigr)} . \] -/)
  (proof := /-- By induction, $|m|$ stays at most a constant times $\sqrt v$ along every sequence of
    gradients. Then the two bias corrections cost at most a factor $1/(1 - \beta_1)$. -/)
  (latexEnv := "lemma")] JaxHPLean.AdamW.train_displacement

/-! ## The transformer model -/

attribute [blueprint "def:shape" (title := /-- Shape of a transformer -/)
  (statement := /-- A number of heads, a head dimension, a number $L$ of layers and a vocabulary
    size, all positive. The width $N$, called the number of channels, is the number of heads times
    the head dimension. -/)]
  JaxHPLean.Transformer.Shape
attribute [blueprint "def:base" (title := /-- Base model -/)
  (statement := /-- A base width $N_0$, a base depth $L_0$, and the positive number
    $\epsilon_{\mathrm{LN}}$ that every LayerNorm adds to the variance. -/)]
  JaxHPLean.Transformer.Recipe
attribute [blueprint "def:depth-ratio" (title := /-- Depth ratio -/)
  (statement := /-- $d = L / L_0$: the depth of the model over the depth of the base model
    (\cref{def:base}). -/)]
  JaxHPLean.Transformer.depthRatio
attribute [blueprint "def:completep-table" (title := /-- The CompleteP factors -/)
  (statement := /-- The factors on the base hyperparameters at width ratio $m$ and depth ratio $d$,
    for $\alpha = 1$. They are $1/m$ for the variance and the learning rate of the hidden matrices,
    for the output multiplier, and for the AdamW $\epsilon$ of embedding and unembedding; $1/d$
    for the multipliers of the attention and MLP branches; $1/(m d)$ for the AdamW $\epsilon$ of
    the residual blocks; $m$ for the weight decay of the hidden matrices; and $1$ for everything
    else. This definition encodes Table 1 of the paper. Lean cannot compare it with the paper. -/)]
  JaxHPLean.CompleteP.multiplier
attribute [blueprint "def:layernorm" (title := /-- LayerNorm -/)
  (statement := /-- Subtract the mean over the channels, divide by the square root of the variance
    plus $\epsilon_{\mathrm{LN}}$, multiply by a trained gain and add a trained shift for each
    channel. -/)]
  JaxHPLean.Transformer.normalize
attribute [blueprint "def:attention" (title := /-- Causal attention -/)
  (statement := /-- At position $t$, queries, keys and values are affine functions of the input. In
    each head the weights are the softmax over the positions $k \le t$ of the inner product of query
    and key divided by the head dimension, plus a fixed slope of the head times $k - t$. The
    weighted sum of the values goes through an affine output map. -/)]
  JaxHPLean.Transformer.attention
attribute [blueprint "def:mlp" (title := /-- MLP with squared ReLU -/)
  (statement := /-- An affine map to $4N$ hidden units, the square of the ReLU, and an affine map
    back to the $N$ channels. -/)]
  JaxHPLean.Transformer.mlp
attribute [blueprint "def:transformer-block" (title := /-- Transformer layer -/)
  (statement := /-- First $h = x + \frac1d\, \mathrm{Attention}(\mathrm{LN}(x))$, then
    $h + \frac1d\, \mathrm{MLP}(\mathrm{LN}(h))$, with the depth ratio $d$. Both normalizations
    stand before their branch and have their own gains and shifts. -/)]
  JaxHPLean.Transformer.block
attribute [blueprint "def:logits" (title := /-- Logits -/)
  (statement := /-- Embed the tokens, apply the $L$ layers (\cref{def:transformer-block}), apply a
    last LayerNorm, and take the inner product with one readout row for each token of the
    vocabulary, times $N_0 / N$. Embedding and readout are separate weights. -/)]
  JaxHPLean.Transformer.logits
attribute [blueprint "def:transformer-loss" (title := /-- Training loss of the transformer -/)
  (statement := /-- The cross-entropy of the logits (\cref{def:logits}) with the target tokens,
    averaged over the sequences and positions of a batch. -/)]
  JaxHPLean.Transformer.loss
attribute [blueprint "def:transformer-gradient" (title := /-- Gradient in one weight -/)
  (statement := /-- The derivative of a function of all weights in one weight, with all other
    weights held fixed. -/)]
  JaxHPLean.Transformer.gradient
attribute [blueprint "def:optimizer-groups" (title := /-- Optimizer settings of each weight -/)
  (statement := /-- The AdamW rate, $\epsilon$ and decay of a weight: the base values times the
    factors of \cref{def:completep-table} for its kind. Weight decay acts on the hidden matrices
    only. The gains and shifts of the last LayerNorm have an $\epsilon$ of their own. -/)]
  JaxHPLean.Transformer.group
attribute [blueprint "def:transformer-train" (title := /-- AdamW training of the transformer -/)
  (statement := /-- The weights and moments after $t$ steps of AdamW, from given initial weights and
    zero moments. Step $t$ uses its own batch and base rate, the gradient
    (\cref{def:transformer-gradient}) of the loss (\cref{def:transformer-loss}) in all weights, and
    the settings of \cref{def:optimizer-groups}. -/)]
  JaxHPLean.Transformer.train
attribute [blueprint "def:transformer-law" (title :=
    /-- Gaussian initialization of the transformer -/)
  (statement := /-- All weights are independent. Entries of the embedding and of the readout have
    law $\mathcal N(0, v)$, with $v$ the base variance. Entries of the attention matrices and of the
    MLP matrices have law $\mathcal N(0, v N_0 / N)$. All gains are $1$, and all biases and shifts
    are $0$. -/)]
  JaxHPLean.Transformer.standardLaw

/-! ### Branches, paths and Taylor remainders -/

attribute [blueprint "def:rms" (title := /-- Root mean square -/)
  (statement :=
      /-- For a vector $x$ with $n$ entries, $\mathrm{rms}(x) = \sqrt{\frac1n \sum_i x_i^2}$. -/)]
  JaxHPLean.rms
attribute [blueprint "def:residual-group" (title := /-- Residual branch -/)
  (statement := /-- The attention branch or the MLP branch of one layer. The weights of a branch are
    its matrices and biases and the gains and shifts of its own LayerNorm. -/)]
  JaxHPLean.Transformer.ResidualGroup
attribute [blueprint "def:residual-branch" (title := /-- The stream after one branch -/)
  (statement := /-- The stream $x$ plus $\frac1d$ times the output of one branch
    (\cref{def:residual-group}) with its LayerNorm at $x$. A layer is its attention branch followed
    by its MLP branch. We call the branch output before the factor $\frac1d$ unscaled. -/)]
  JaxHPLean.Transformer.residualBranch
attribute [blueprint "def:incoming" (title := /-- The stream that reaches a branch -/)
  (statement := /-- For given weights and tokens, the embedding after all branches that stand before
    the given branch in the forward pass. -/)]
  JaxHPLean.Transformer.BranchSignal.incoming
attribute [blueprint "def:group-path" (title := /-- Segment in the weights of one branch -/)
  (statement := /-- For old weights $\theta$, new weights $\theta'$ and a number $a$: the weights of
    one branch (\cref{def:residual-group}) are $\theta + a(\theta' - \theta)$, and all other weights
    stay at $\theta$. -/)]
  JaxHPLean.Transformer.groupPath
attribute [blueprint "def:tangent" (title := /-- Tangent of a path -/)
  (statement := /-- For a path $f(a)$ of vectors, the derivative of each coordinate at $a = 0$. -/)]
  JaxHPLean.Transformer.tangent
attribute [blueprint "def:remainder" (title := /-- Taylor remainder of a path -/)
  (statement := /-- For a path $f(a)$ of vectors, $f(1) - f(0)$ minus the tangent
    (\cref{def:tangent}): the part of the change that the linearization misses. -/)]
  JaxHPLean.Transformer.remainder
attribute [blueprint "def:binary-shape" (title := /-- Binary shape -/)
  (statement := /-- A shape (\cref{def:shape}) whose vocabulary has two tokens. Most results
    on one training step use it. -/)]
  JaxHPLean.Transformer.binaryShape
attribute [blueprint "def:singleton-step" (title := /-- The first step on one token -/)
  (statement := /-- For a binary shape (\cref{def:binary-shape}): all weights after one step of
    \cref{def:transformer-train} on a batch with one sequence of one token, with target class $0$,
    base rate $\eta$ and zero weight decay. -/)]
  JaxHPLean.Transformer.singletonStep

/-! ## Desideratum 1: initialization of the transformer -/

attribute [blueprint "def:init-failure" (title := /-- Initialization failure -/)
  (statement := /-- The event that at some position, after some number of branches of the forward
    pass, the mean square of the stream over the channels is below $v/8$ or above $13v/4$, or that
    at some position some logit (\cref{def:logits}) is at least $\delta$ in absolute value. -/)]
  JaxHPLean.Transformer.initializationFailure
attribute [blueprint "lem:embedding-mean-square" (title := /-- Mean square of an embedding row -/)
  (statement := /-- Under \cref{def:transformer-law}, let $e$ be the embedding of one token. The
    expected square of the difference between its mean square and $v$ is exactly $2 v^2 / N$. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.embedding_meanSquare_mse
attribute [blueprint "lem:attention-init" (title := /-- Second moment of an attention branch -/)
  (statement := /-- Fix an input stream of $T$ positions, a channel, a position and two numbers $b$
    and $a$, and let $K = v N_0$. Under \cref{def:transformer-law}, let $y$ be that entry of the
    unscaled attention branch. Then $\mathbb E (b + a y)^2$ lies between $b^2$ and $b^2 + a^2 T
    K^2$, for every shape. -/)
  (proof :=
    /-- The output matrix is independent of the rest of the branch, so the cross term with $b$
    vanishes. The square of an attention average is at most the sum of the squared values,
    whatever the scores. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.attention_init_bounds
attribute [blueprint "lem:mlp-init" (title := /-- Second moment of an MLP branch -/)
  (statement := /-- Fix an input stream, a channel, a position and two numbers $b$ and $a$, and let
    $K = v N_0$. Under \cref{def:transformer-law}, let $y$ be that entry of the unscaled MLP
    branch. Then $\mathbb E (b + a y)^2$ lies between $b^2$ and $b^2 + 6 a^2 K^3$, for every
    shape. -/)
  (proof :=
    /-- The down matrix is independent of the hidden units, so the cross term with $b$ vanishes.
    The fourth moment of a Gaussian under ReLU gives $K^2$, and the variance of the down matrix
    gives the third factor $K$. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.mlp_init_bounds
attribute [blueprint "lem:stream-excess" (title := /-- Drift of the stream from the embedding -/)
  (statement := /-- Under \cref{def:transformer-law}, run $\ell$ distinct layers on $T$ tokens. For
    every number $c$ and with $K = v N_0$, the expected mean square of the stream minus $c$ times
    the embedding lies between $(1 - c)^2 v$ and
    $(1 - c)^2 v + \frac{\ell}{d^2} (T K^2 + 6 K^3)$. The same holds if the forward pass stops at
    the first branch where a given measurable test on the embedding and the stream fails. -/)
  (proof := /-- Add the branches one at a time. The weights of a new branch are independent of the
    stream that reaches it, so \cref{lem:attention-init} and \cref{lem:mlp-init} apply. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.stopped_init_bounds
attribute [blueprint "lem:hidden-mean-square"
  (title := /-- Mean square of the stream at every depth -/)
  (statement := /-- Under \cref{def:transformer-law} with $v > 0$, for one position, $T$ tokens and
    $K = v N_0$, the probability that the mean square of the stream leaves $[v/8, 13v/4]$ after some
    number of
    branches is at most
    \[ \frac8N + \frac{8 L_0^2 (T K^2 + 6 K^3)}{L v} . \] -/)
  (proof := /-- By \cref{lem:embedding-mean-square} the embedding has mean square near $v$. Stop the
    forward pass when the stream has moved from the embedding by mean square $v/8$. Then Markov's
    inequality for the final displacement in \cref{lem:stream-excess} controls every earlier
    branch. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.hidden_meanSquare_max_tail
attribute [blueprint "lem:initial-logit" (title := /-- Size of an initial logit -/)
  (statement := /-- Under \cref{def:transformer-law}, the expected square of every logit
    (\cref{def:logits}) is at most $v N_0^2 / N$, for every shape and all tokens. -/)
  (proof := /-- The readout row is independent of the features, and the mean square of the
    normalized features is at most $1$. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.initial_logit_bound

/-! ## Desideratum 2: upper bounds -/

attribute [blueprint "def:training-budget" (title := /-- Training budget -/)
  (statement := /-- After $k$ steps with base rates $\eta_0, \eta_1, \dots$, the number
    \[ \rho_k = K_\beta \sum_{j < k} |\eta_j|, \qquad
       K_\beta = \frac{1}{\sqrt{1 - \beta_2}\, \bigl(1 - \beta_1 / \sqrt{\beta_2}\bigr)} . \] -/)]
  JaxHPLean.Transformer.BranchSignal.trainingBudget
attribute [blueprint "lem:training-budget" (title := /-- Every weight stays within the budget -/)
  (statement := /-- Train with \cref{def:transformer-train} and zero weight decay, with positive
    $\epsilon$, $0 \le \beta_1 < \sqrt{\beta_2}$ and $0 < \beta_2 < 1$, on any data and with any
    rates. After $k$ steps every weight is within $\rho_k$ (\cref{def:training-budget}) times its
    CompleteP learning-rate factor of its initial value. -/)
  (proof := /-- Add \cref{lem:adamw-displacement} over the steps. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.train_parameter_budget
attribute [blueprint "lem:gaussian-operator" (title := /-- Operator norm of a Gaussian matrix -/)
  (statement := /-- An $n \times n$ matrix with independent entries $\mathcal N(0, u)$, $u > 0$, has
    Euclidean operator norm larger than $8 \sqrt{n u}$ with probability at most $(5/8)^n$. -/)
  (proof := /-- At most $5^n$ points on the sphere of radius two decide the norm, and each of them
    fails with probability at most $8^{-n}$ by a bound on exponential moments. -/)
  (latexEnv := "lemma")] JaxHPLean.GaussianMatrix.operator_tail
attribute [blueprint "def:causal-cap" (title := /-- Explicit bound for attention -/)
  (statement := /-- For a budget $\rho$, a bound $C$ on operator norms, $T$ positions and $h$ heads,
    let $D = 1 + N_0 (1 + 2 \rho) + 2C$, $K = C + \rho D$ and $E = h D (K + C)$. The bound is
    \[ M(\rho, C) = \rho\, (1 + N_0 T K) + C T \bigl(\rho D + 2 \min(\rho E, 1)\, C\bigr) . \]
    It does not depend on the depth or on the head dimension. It grows with $\rho$ and with $T$,
    and the minimum keeps it bounded when the number of heads grows. -/)]
  JaxHPLean.Transformer.BranchSignal.causalMovementCap
attribute [blueprint "lem:causal-perturbation" (title :=
    /-- A small change of the weights of an attention branch -/)
  (statement := /-- Let the old weights have gains $1$ and zero biases and shifts, let the four
    projection matrices of one attention branch have operator norm at most $C$, and let every weight
    move by at most $\rho$ times its CompleteP learning-rate factor. Then, on every fixed input
    stream and at every position, the unscaled output of the branch changes by at most $M(\rho, C)$
    (\cref{def:causal-cap}) in root mean square. Nothing here is random. -/)
  (proof := /-- Queries, keys and values change by at most $\rho D$ in root mean square, with the
    $D$ of \cref{def:causal-cap}. Each softmax weight changes by at most twice the largest change of
    a visible score, and by at most $2$. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.causal_perturbation_upper
attribute [blueprint "def:attention-movement" (title :=
    /-- Movement of an attention branch in training -/)
  (statement := /-- The root mean square, over the channels at one position, of the change of the
    stream after one attention branch (\cref{def:residual-branch}) when its weights go from their
    initial values to their values after $k$ steps of training with zero weight decay. Both outputs
    are computed on the same incoming stream, so the number leaves out what earlier layers
    changed. -/)]
  JaxHPLean.Transformer.BranchSignal.trainedAttentionMovement
attribute [blueprint "lem:resample-observed" (title :=
    /-- Resampling a Gaussian matrix behind two observations -/)
  (statement := /-- Let $A_1, A_2, A_3$ be independent matrices with independent entries
    $\mathcal N(0, v)$, let $x$ be a vector and $q$ a measurable function. From them one builds a
    matrix $W$ that keeps the product of $A_1$ with $x$, and whose transposed product with
    $q(A_1 x)$ does not use $A_3$. The lemma says that $W$ again has independent entries
    $\mathcal N(0, v)$. -/)
  (latexEnv := "lemma")] JaxHPLean.GaussianMatrix.refreshObserved_preserves
attribute [blueprint "lem:hidden-adjoint" (title :=
    /-- The backward signal of an MLP is spread out -/)
  (statement := /-- For one token and any target, let $q$ be the vector of loss gradients in the
    $4N$ hidden preactivations of one MLP. There are constants $K_4$ and $C$, which depend only on
    the base model and $v$, such that for every shape, layer, token and target the inequality
    $\frac{1}{4N} \sum_j q_j^4 \le K_4 \bigl(\frac{1}{4N} \sum_j q_j^2\bigr)^2$ fails with
    probability at most $C/(4N)$ under \cref{def:transformer-law}. -/)
  (proof := /-- Given the forward pass, $q$ is a combination of the cubes of the rectified
    preactivations and of the rectified preactivations times an independent Gaussian vector. The
    bound is proved for all combinations of the two at once, so the coefficients can be random. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.gaussian_hidden_adjoint
attribute [blueprint "lem:norm-moment" (title :=
    /-- The learned input normalization spreads over the hidden units -/)
  (statement := /-- For one token and any target, let $\Delta z$ be the change of the normalized
    input of one MLP that the first step at base rate $1$ makes through the gains and shifts, and
    let $U$ be the initial up matrix. There are constants $J$ and $C$, which depend only on the base
    model, $v$ and the two $\epsilon$, such that for every shape, layer, token and target the root
    mean square over the hidden units of $(U \Delta z)_j^2$ is larger than $J$ with probability at
    most $C/N$ under \cref{def:transformer-law}. -/)
  (proof := /-- $\Delta z$ depends on $U$. By \cref{lem:resample-observed}, $U$ can be replaced by a
    matrix built from three independent ones such that $\Delta z$ uses only the first two.
    \cref{lem:hidden-adjoint} bounds the part that the first two determine, and the third gives a
    Gaussian rest. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.gaussian_singleton_norm_moment
attribute [blueprint "lem:mlp-rate-bounds" (title :=
    /-- Change and remainder of an MLP, deterministic -/)
  (statement := /-- For one token, initial gains $1$ and zero initial biases and shifts, and a step
    of size $0 < \eta \le 1$ in which every weight moves by at most $\eta$ times its CompleteP
    learning-rate factor, suppose the initial matrices of one MLP have bounded operator norm and the
    root mean squares of the squared preactivations and of the squared entries of $U \Delta z /
    \eta$ are bounded, where $\Delta z$ is the change of the normalized input. Then the unscaled
    output of the MLP changes by at most a constant times $\eta$, and its Taylor remainder is at
    most a constant times $\eta^2$, both in root mean square. The constants are explicit in these
    bounds and in $N_0$, and nothing here is random. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.mlp_norm_rate_bounds

/-! ## Desideratum 2: the gradient that reaches a branch -/

attribute [blueprint "def:scaled-bias-grad" (title := /-- Scaled loss gradient at a branch -/)
  (statement := /-- For a binary shape, one token and target class $0$, the number
    $G_i = d\, N\, \partial\,\mathrm{loss} / \partial b_i$ for each channel $i$, where $b$ is the
    output bias of the branch. The output bias adds to the unscaled branch output, so $G$ is also
    the scaled loss gradient in that output. -/)]
  JaxHPLean.Transformer.BranchSignal.scaledBiasGrad
attribute [blueprint "def:bias-mass" (title := /-- Gradient mass of a branch -/)
  (statement := /-- $d \sum_i |\partial\,\mathrm{loss} / \partial b_i|$, summed over the output
    biases of one branch, for any batch. -/)]
  JaxHPLean.Transformer.biasMass
attribute [blueprint "def:margin-slope" (title := /-- First-order gain of the margin -/)
  (statement := /-- The margin is the logit of the target class $0$ minus the logit of class $1$ on
    the training token. The slope is its derivative at $a = 0$ along the path \cref{def:group-path}
    of one branch, from the initial weights to the weights of \cref{def:singleton-step}. -/)]
  JaxHPLean.Transformer.marginSlope
attribute [blueprint "lem:branch-chain" (title :=
    /-- The loss sees a branch through its output bias -/)
  (statement := /-- On one token with any target, change the weights of one branch along a path
    \cref{def:group-path}. The derivative of the loss at $a = 0$ is the sum over the channels of the
    tangent of the unscaled branch output times the loss gradient in the output bias. -/)
  (proof := /-- On one token, a change of the branch output can be reproduced exactly by a change of
    the output bias. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.loss_slope_at_branch
attribute [blueprint "lem:bias-mass-descent" (title := /-- Gradient mass gives descent -/)
  (statement := /-- For any batch, positive $\eta$ and $\epsilon$, and $\beta_1, \beta_2 < 1$, let
    $m$ be the mass \cref{def:bias-mass} of a branch. Along the first AdamW step of the weights of
    that branch alone, with zero weight decay, the loss decreases to first order at a rate of at
    least $\frac1d \cdot \frac{\eta m^2}{m + \epsilon N_0}$. -/)
  (proof := /-- By \cref{lem:adamw-first} every weight contributes a nonnegative amount to the
    descent. Keep only the output biases and use the Cauchy--Schwarz inequality. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.bias_mass_descent
attribute [blueprint "lem:jacobian-drift" (title := /-- Later layers almost copy a perturbation -/)
  (statement := /-- On one token, let $J$ be the derivative of the stream after the last layer in
    the output bias of one channel of one branch, and let $J_0 = e_i / d$ be what the skip
    connections alone would give. Under \cref{def:transformer-law}, the expected mean square of
    $J - J_0$ is at most $\bigl(e^{2 L_0^2 \kappa / L} - 1\bigr)$ times the mean square of $J_0$,
    where $\kappa = \max(K^2, 48 K^3)/\epsilon_{\mathrm{LN}}$ and $K = v N_0$. The factor does not
    depend on the width, the branch or the channel. -/)
  (proof := /-- Each later branch has weights that are independent of what reaches it, so it adds at
    most $\kappa / d^2$ times the mean square of the perturbation. There are at most $2L$ later
    branches. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.column_drift
attribute [blueprint "lem:gradient-drift" (title :=
    /-- Every branch sees nearly the gradient of the last MLP -/)
  (statement := /-- For each channel, the expected square of the difference between the scaled
    gradient \cref{def:scaled-bias-grad} of any given branch and that of the last MLP is at most
    $\frac{4 v N_0^2}{\epsilon_{\mathrm{LN}}} \bigl(e^{2 L_0^2 \kappa / L} - 1\bigr)$, with $\kappa$
    as in \cref{lem:jacobian-drift}. It tends to zero as the depth grows, uniformly in the
    width. -/)
  (proof := /-- \cref{lem:jacobian-drift} bounds the difference before the last LayerNorm, the
    LayerNorm increases it by at most a factor $1/\epsilon_{\mathrm{LN}}$ in mean square, and the
    two readout rows are independent of it. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.gradient_drift
attribute [blueprint "lem:final-gradient" (title :=
    /-- The gradient at the last MLP has a fixed scale -/)
  (statement := /-- For $v > 0$ there are numbers $p > 0$ and $a > 0$ such that, along every
    sequence of binary shapes whose width and depth tend to infinity, with probability tending to
    one at least a fraction $p$ of the channels of the last MLP have a scaled loss gradient $d\, N\,
    |\partial\,\mathrm{loss}/\partial b_i|$ of at least $a$. One token, target class $0$. -/)
  (proof := /-- The gradient is explicit in the centred difference of the two readout rows, and a
    fixed share of these Gaussian differences is large. \cref{lem:hidden-mean-square} and
    \cref{lem:initial-logit} bound the stream and the margin. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.FinalSignal.gaussian_gradient_scale
attribute [blueprint "lem:interior-signal" (title := /-- Every chosen branch receives a signal -/)
  (statement := /-- For $v > 0$, fixed positive $\eta$ and $\epsilon$ and fixed $\beta_1, \beta_2 <
    1$ there are $p, a, c > 0$ such that, along every sequence of binary shapes whose width and
    depth tend to infinity, and for a branch chosen for each shape before the draw, the following
    holds with probability tending to one. At least a fraction $p$ of the channels have $|G_i| \ge
    a$ (\cref{def:scaled-bias-grad}), and $d$ times the margin slope \cref{def:margin-slope} is
    at least $c$. -/)
  (proof := /-- \cref{lem:final-gradient} gives the signal at the last MLP,
    \cref{lem:gradient-drift} carries it to the chosen branch, and \cref{lem:bias-mass-descent}
    turns it into a slope. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.gaussian_interior_training
attribute [blueprint "lem:local-control" (title := /-- Gradient mass and size on one event -/)
  (statement := /-- For $v > 0$ there are $m > 0$ and $U > 0$ such that, along every sequence of
    binary shapes whose width and depth tend to infinity and for a branch chosen for each shape
    before the draw, with probability tending to one the gradient mass \cref{def:bias-mass} is at
    least $m$ and the mean square of $G$ (\cref{def:scaled-bias-grad}) is at most $U$. One token,
    target class $0$. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.gaussian_local_control
attribute [blueprint "lem:bounded-gradient" (title :=
    /-- The gradient is close to a bounded vector -/)
  (statement := /-- For $v > 0$ and every tolerance $t > 0$ there is a bound $H$ such that, along
    every sequence of binary shapes whose width and depth tend to infinity and for a branch chosen
    for each shape before the draw, with probability tending to one some vector with all entries at
    most $H$ in absolute value is within $t$ of $G$ (\cref{def:scaled-bias-grad}) in root mean
    square. So a few large entries cannot carry the gradient. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.gaussian_bounded_approximation
attribute [blueprint "lem:sparse-gradient" (title :=
    /-- The gradient is nearly orthogonal to few columns -/)
  (statement := /-- For $v > 0$ and $t > 0$ there is an explicit fraction $p > 0$ such that, along
    every sequence of binary shapes whose width and depth tend to infinity and for an MLP chosen for
    each shape before the draw, the following holds with probability tending to one. Every
    combination $z$ of at most $p N$ vectors, each a column of the initial down matrix or a
    coordinate vector, satisfies $|\sum_i z_i G_i| \le t \sqrt N\, \|z\|$, with $G$ as in
    \cref{def:scaled-bias-grad}. The vectors and the coefficients can be chosen after the draw. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.gaussian_sparse_axes_gradient

/-! ## Desideratum 2: two-sided bounds at the first step -/

attribute [blueprint "def:local-change" (title := /-- Local change of the stream -/)
  (statement := /-- For a binary shape and one branch: the change, at each channel, of the stream
    after that branch (\cref{def:residual-branch}) when the weights of the branch go from their
    initial values to those of \cref{def:singleton-step}. The incoming stream stays at its initial
    value. -/)]
  JaxHPLean.Transformer.BranchSignal.localChange
attribute [blueprint "def:coordinate-fraction" (title :=
    /-- Share of channels that move at the right scale -/)
  (statement := /-- The fraction of the $N$ channels whose local change (\cref{def:local-change})
    is, in absolute value, between $\eta\, \mathrm{lo}/d$ and $\eta\, \mathrm{hi}/d$, for given
    numbers $\mathrm{lo}$ and $\mathrm{hi}$. -/)]
  JaxHPLean.Transformer.BranchSignal.coordinateFraction
attribute [blueprint "lem:band-of-mean" (title := /-- From averages to a share of coordinates -/)
  (statement := /-- Let $\eta, a, M > 0$ and let a vector $x$ satisfy $\frac1n \sum_i |x_i| \ge \eta
    a$ and $\mathrm{rms}(x) \le \eta M$. Then at least a fraction $a^2/(8 M^2)$ of its coordinates
    satisfy $\eta a/4 \le |x_i| \le 4 \eta M^2/a$. -/)
  (proof := /-- The coordinates below the band add at most $\eta a/4$ to the mean of $|x_i|$, and
    those above it add at most $\eta a/4$ because of the bound on the mean square. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.band_of_mean
attribute [blueprint "lem:attention-remainder" (title :=
    /-- Taylor remainder of an attention branch -/)
  (statement := /-- For $v > 0$, positive $\epsilon$, $\beta_1, \beta_2 < 1$ and $0 < \eta \le 1$,
    the Taylor remainder (\cref{def:remainder}) of the unscaled output of one attention branch along
    \cref{def:singleton-step} is at most a constant times $\eta^2$ in root mean square, outside an
    event of probability at most $2 \cdot 2^{-N}$. The constant depends only on $N_0$ and $v$. -/)
  (proof := /-- On one token the softmax has one term, so the output is a polynomial of degree three
    along the step. Its terms of degree two and three are bounded with the action of the initial
    matrices on all sign vectors. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.attention_error_tail
attribute [blueprint "lem:attention-scale" (title :=
    /-- Size of the movement of an attention branch -/)
  (statement := /-- For $v > 0$ and positive $\epsilon$ there are $\mathrm{lo}, \mathrm{hi}, w > 0$
    such that at every fixed rate $0 < \eta \le w$ and all fixed $\beta_1, \beta_2 < 1$, along every
    sequence of binary shapes whose width and depth tend to infinity and for a layer chosen for each
    shape before the draw, with probability tending to one the root mean square of the local change
    \cref{def:local-change} of the attention branch, times $d$, lies between $\eta\, \mathrm{lo}$
    and $\eta\, \mathrm{hi}$. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.gaussian_attention_scale
attribute [blueprint "lem:mlp-sparse-remainder" (title :=
    /-- Taylor remainder of an MLP: few columns and a small rest -/)
  (statement := /-- For one token, initial gains $1$ and zero initial biases and shifts, and a step
    of size $0 < \eta \le 1$ in which every weight moves by at most $\eta$ times its CompleteP
    learning-rate factor, let $C$ bound the operator norms of the eight $N \times N$ slices of the
    initial up and down matrices of one MLP, and let $K = 1 + 3 N_0 + 2 C$. For every $\rho > 0$,
    the Taylor remainder (\cref{def:remainder}) of the unscaled output is a combination of at most
    $4 N (\eta K)^2 / \rho^2$ columns of the initial down matrix plus a rest of root mean square at
    most $4 C \rho K \eta$ plus a constant times $\eta^2$. Nothing here is random. -/)
  (proof := /-- The columns are those of the hidden units whose preactivation moves by more than
    $\rho$. By the bound on the mean square of this movement there are few of them. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.mlp_sparse_remainder
attribute [blueprint "lem:mlp-masked-movement" (title :=
    /-- An MLP moves outside every small set of channels -/)
  (statement := /-- For $v > 0$ and positive $\epsilon$ there are $p, c, w > 0$ such that, along
    every sequence of binary shapes whose width and depth tend to infinity and for an MLP chosen for
    each shape before the draw, the following holds with probability tending to one, for all rates
    $0 < \eta \le w$ and all $\beta_1, \beta_2 < 1$ at once. Set the change of the unscaled MLP
    output along \cref{def:singleton-step} to zero on any set of at most $p N$ channels. Then its
    root mean square over all channels is still at least $c \eta$. -/)
  (proof := /-- By \cref{lem:local-control} and \cref{lem:bias-mass-descent} the tangent has a
    signed product of order $\eta$ with the loss gradient. Large changes of the hidden units act
    through few columns of the down matrix (\cref{lem:mlp-sparse-remainder}), and by
    \cref{lem:sparse-gradient} the gradient is nearly orthogonal to those and to the removed
    channels. So the rest of the change must carry the product. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.gaussian_mlp_masked_movement
attribute [blueprint "def:share" (title := /-- Share of events that occur -/)
  (statement := /-- For finitely many events on one probability space, the fraction of them that
    occur on a given draw. -/)]
  JaxHPLean.Transformer.BranchSignal.share
attribute [blueprint "lem:share-limit" (title := /-- From one chosen event to most of them -/)
  (statement := /-- For each $k$ let there be a nonempty finite family of measurable events. If the
    probability of the event with index $j_k$ tends to zero for every sequence of indices $j_k$,
    then for every $\delta > 0$ the probability that the share \cref{def:share} is at least $\delta$
    tends to zero. The events can depend on each other in any way. -/)
  (proof := /-- Take for $j_k$ the most likely event of each family. The mean of the share is at
    most its probability, and Markov's inequality gives the rest. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.share_limit

/-! ## Desideratum 3: the bilinear block and whole branches at finite size -/

attribute [blueprint "def:bilinear-ratio" (title := /-- Relative remainder of the bilinear block -/)
  (statement := /-- For the scalar block $1 + a u v$ from $u = v = 1$, take one AdamW step of $u$
    and $v$ with rate $\eta$, with $a \epsilon$ in the place of AdamW's $\epsilon$, zero decay and
    the loss $-(1 + a u v)$. The number is the Taylor remainder of the block along the step, divided
    by its tangent. -/)]
  JaxHPLean.CompleteP.remainderRatio
attribute [blueprint "lem:margin-gradient" (title :=
    /-- Output biases reach every pair of logits -/)
  (statement := /-- For $v > 0$ and at least two channels, for any token sequence, any position, any
    output bias of any branch and any two different tokens of the vocabulary, the derivative of the
    difference of their logits in that bias is almost surely not zero under
    \cref{def:transformer-law}. -/)
  (proof := /-- A fresh Gaussian output row of each later branch almost surely does not cancel a
    nonzero difference between two channels. LayerNorm keeps such a difference, and the readout row
    is independent of it. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.gaussian_margin_gradient
attribute [blueprint "lem:generic-rate" (title :=
    /-- At almost every rate the margin is not linear -/)
  (statement := /-- Let the new weights be a continuous function of the initial weights, let $\mu$
    be a finite measure on the initial weights, and take the path \cref{def:group-path} of one
    branch and the difference $f(a)$ of two logits along it. For almost every real $a$, and then for
    $\mu$-almost every initial weights, $f'(0) \ne 0$ implies $f(a) \ne f(0) + a f'(0)$. -/)
  (proof := /-- For each choice of active hidden units the network is an analytic formula in $a$,
    and the last LayerNorm bounds it on the whole line. A bounded analytic function meets a line
    that is not constant only at isolated points. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.ae_group_margin_remainder

/-! ## Desideratum 3: the last MLP, measured at the logits -/

attribute [blueprint "def:final-logits" (title := /-- The logits along the step of the last MLP -/)
  (statement := /-- For a binary shape: the two logits on the training token along the path
    \cref{def:group-path} of the last MLP, with its LayerNorm, from the initial weights to those of
    \cref{def:singleton-step}. All other weights stay at their initial values. -/)]
  JaxHPLean.Transformer.BranchSignal.finalStepLogits
attribute [blueprint "def:final-data" (title := /-- Facts about the last MLP on one draw -/)
  (statement := /-- For a number $m$: the gains are $1$ and the biases and shifts are $0$; the
    gradient mass \cref{def:bias-mass} of the last MLP is at least $m$; the eight $N \times N$
    slices of its matrices have operator norm at most $8 \sqrt{v N_0}$; the average eighth power of
    its hidden preactivations is at most an explicit constant, which depends only on $v N_0$; and
    the root mean square of each readout row, times the gains of the last LayerNorm, is at most
    $\sqrt{2v}$. -/)]
  JaxHPLean.Transformer.BranchSignal.FinalData
attribute [blueprint "lem:final-data" (title := /-- What is typical at the last MLP -/)
  (statement := /-- For $v > 0$ there is $m > 0$ such that, along every sequence of binary shapes
    whose width and depth tend to infinity, the facts \cref{def:final-data} hold with probability
    tending to one. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.final_data_law
attribute [blueprint "lem:final-logit-projection" (title :=
    /-- The logit remainder is a projection of the MLP remainder -/)
  (statement := /-- For any change of the weights of the last MLP and any token of the vocabulary,
    let $R$ be the Taylor remainder of its logit, $S$ the Taylor remainder of the unscaled MLP
    output, and $\Delta$ the change of that output. Let $A$ be the derivative, at the last stream
    of the old weights, of
    $x \mapsto \frac1N \sum_i w_i\, \mathrm{LN}(x)_i$ with unit gains and zero shifts. Then
    \[ |d\, R - N_0\, A(S)| \le \frac{3 N_0\, \mathrm{rms}(w)}{\epsilon_{\mathrm{LN}}} \cdot
       \frac{\mathrm{rms}(\Delta)^2}{d}, \]
    where $w$ is the readout row times the gains of the last LayerNorm. Nothing here is random. -/)
  (proof := /-- A Taylor bound of second order for the last LayerNorm, applied to the change of the
    stream, which is $\Delta/d$. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.final_mlp_logit_projection
attribute [blueprint "def:projected-error" (title :=
    /-- MLP remainder seen by the initial readout -/)
  (statement := /-- For each of the two logits: $N_0$ times the derivative, at the initial last
    stream, of the normalized readout of that logit, the function $\frac1N \sum_i w_i\,
    \mathrm{LN}(x)_i$ with unit gains and zero shifts, applied to the Taylor remainder
    (\cref{def:remainder}) of the unscaled output of the last MLP along \cref{def:singleton-step}.
    -/)]
  JaxHPLean.Transformer.BranchSignal.projectedFinalError

/-! ## Desideratum 3: lazy cases -/

attribute [blueprint "def:final-bias-logits" (title :=
    /-- The logits along the step of the last output biases -/)
  (statement := /-- For a binary shape: the two logits on the training token when only the output
    biases of the last MLP move, along the segment from their initial values to those of
    \cref{def:singleton-step}. -/)]
  JaxHPLean.Transformer.BranchSignal.finalBiasLogits
attribute [blueprint "lem:final-bias-control" (title :=
    /-- The last output biases have a remainder of order rate over depth -/)
  (statement := /-- For $v > 0$ and positive $\epsilon$ there are $c, K > 0$ such that, along every
    sequence of binary shapes whose width and depth tend to infinity, the following holds with
    probability tending to one, for all rates $\eta > 0$ and all $\beta_1, \beta_2 < 1$ at once.
    Along \cref{def:final-bias-logits} the logits differ from their linearization somewhere on the
    line through the segment, $d$ times the tangent is at least $c \eta$, and the remainder is at
    most $K \eta / d$ times the tangent, in root mean square over the two logits. -/)
  (proof := /-- The biases enter the stream linearly, so the MLP output has no remainder, and in
    \cref{lem:final-logit-projection} only the term with the factor $1/d$ is left. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.gaussian_final_bias_control
attribute [blueprint "def:near-match" (title := /-- A batch that nearly matches the prediction -/)
  (statement := /-- For a binary shape, repeat one token $B$ times and give class $1$ to $\lfloor B
    q \rfloor - 1$ of the copies and class $0$ to the rest, where $q$ is the initial probability of
    class $1$. The condition asks that both classes occur, and that for every branch, along the
    first AdamW step of its weights on this batch, the two logits differ from their linearization
    somewhere on the line through the step, the margin has a positive tangent, and the remainder is
    less than $\delta$ times the tangent in root mean square. -/)]
  JaxHPLean.Transformer.BranchSignal.nearMatchResponse

/-! ## Desideratum 3: the weights of the last MLP -/

attribute [blueprint "def:weight-step" (title :=
    /-- Output of the last MLP along the step of its weights -/)
  (statement := /-- For a binary shape: the unscaled output of the last MLP, on its initial incoming
    stream, when both matrices and both biases move along the segment to the weights of
    \cref{def:singleton-step}. Its input LayerNorm keeps its initial gains and shifts. -/)]
  JaxHPLean.Transformer.BranchSignal.weightStepBranch
attribute [blueprint "def:unit-term" (title := /-- Term of one hidden unit -/)
  (statement := /-- With $y_+ = \max(y, 0)$,
    \[ \tau(y, T, \kappa, s) = \kappa \bigl((y + s)_+^2 - y_+^2 - 2 y_+ s\bigr) +
       T \bigl((y + s)_+^2 - y_+^2\bigr) . \] -/)]
  JaxHPLean.Transformer.BranchSignal.unitRem
attribute [blueprint "lem:unit-lower" (title := /-- Lower bound for the term of one hidden unit -/)
  (statement := /-- In \cref{def:unit-term}, if $T \ge 0$, $\kappa s \ge 0$, and $s = 0$ whenever $y
    \le 0$, then $\tau(y, T, \kappa, s)$ is at least $\kappa s^2 + 2 T y_+ s$, plus $T s^2$ if
    $\kappa > 0$. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.unitRem_lower
attribute [blueprint "lem:weight-dot" (title :=
    /-- The dot product of the remainder and the loss gradient -/)
  (statement := /-- For one token with any target and the MLP of any layer, let $g$ be the loss
    gradient in the output biases and $S$ the Taylor remainder of the unscaled MLP output along the
    first AdamW step of both matrices and both biases, with the input LayerNorm fixed and zero
    weight decay. Then $-\sum_i g_i S_i$ is exactly a sum over the hidden units $j$ of the terms
    $\tau(y_j, T_j, \kappa_j, s_j)$ of \cref{def:unit-term}. Here $y_j$ is the preactivation, $s_j$
    its change in the step, $-\kappa_j$ the loss gradient in the output of unit $j$, and $-T_j$ the
    dot product of $g$ with the change of column $j$ of the down matrix. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.weight_step_dot
attribute [blueprint "def:remainder-dot" (title := /-- The negative dot product -/)
  (statement := /-- The sum over the hidden units of the terms \cref{def:unit-term}, with the
    preactivations, movements and gradients of the first AdamW step of one MLP on one token. -/)]
  JaxHPLean.Transformer.BranchSignal.remainderDot
attribute [blueprint "lem:unit-sum" (title := /-- The sum over the hidden units concentrates -/)
  (statement := /-- Let $T_j \ge 0$, let the backward signals $\kappa_j$ be independent $\mathcal
    N(0, q)$, up to one common sign, and let $s_j$ be the AdamW movement of the preactivation $y_j$
    as a function of $\kappa_j$. Add up $\kappa_j s_j^2 + 2 T_j (y_j)_+ s_j$, plus $T_j s_j^2$ if
    $\kappa_j > 0$, over the hidden units. If $M > 0$ is at most $\sum_j \frac{T_j \eta^2\, q
    (y_j)_+^2}{2 (24\, q (y_j)_+^2 + e^2)}$, with $e$ the $\epsilon$ of AdamW in raw coordinates,
    then this sum is below $M/2$ with probability at most an explicit sum of squares divided by
    $(M/2)^2$. -/)
  (proof := /-- The first two parts are odd in $\kappa_j$ and have mean zero. The third part is
    nonnegative, and its mean is at least the given term. Chebyshev's inequality does the rest. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.unit_sum_tail
attribute [blueprint "def:weight-data" (title := /-- Good statistics of one draw -/)
  (statement := /-- Six conditions on one draw, one MLP and one token, with given numbers
    $m, V, \Lambda, \tau_0, h, q_0$. Let $g$ be the loss gradient in the output biases of the MLP,
    $a_j = \max(y_j, 0)^2$ the hidden activations, $-\kappa_j$ the loss gradient in $a_j$, $-T_j$
    the product of $g$ with the first AdamW change of column $j$ of the down matrix, $e$ the
    $\epsilon$ of AdamW in raw coordinates, and $q = \frac{v N_0}{N} \sum_i g_i^2$.

    The conditions are: $\sum_j \frac{T_j \eta^2 q a_j}{2 (24 q a_j + e^2)} \ge m$; an explicit sum
    of squares, which later bounds a variance, is at most $V$; an explicit sum that bounds the
    effect of adding a small multiple of $a$ to $\kappa$ is at most $\Lambda$; $|\sum_j a_j
    \kappa_j| \le \frac{\tau_0}{2} \sum_j a_j^2$; $\sum_j a_j^2 \ge h$; and $q \le q_0$. -/)]
  JaxHPLean.Transformer.BranchSignal.WeightData
attribute [blueprint "lem:weight-law" (title :=
    /-- The negative dot product is large on good draws -/)
  (statement := /-- For one token with any target and the MLP of any layer, let $\eta \ge 0$,
    $\epsilon > 0$, let $m, \tau_0, h$ be positive, $V, q_0 \ge 0$ and $\tau_0 \Lambda \le m/4$.
    Under \cref{def:transformer-law}, the probability that the conditions \cref{def:weight-data}
    hold but the negative dot product \cref{def:remainder-dot} is below $m/4$ is at most
    $\frac{V}{(m/2)^2} + \frac{4 q_0}{\tau_0^2 h}$. -/)
  (proof := /-- Resample the down matrix but keep its product with the hidden activations. The loss
    gradient in the output biases does not change, and the backward signals become independent
    Gaussians plus one multiple of the activations. \cref{lem:unit-lower} and \cref{lem:unit-sum}
    handle the Gaussian part, and the conditions keep the multiple small. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.weight_dot_law
attribute [blueprint "lem:weight-data" (title := /-- The two assumptions give good statistics -/)
  (statement := /-- On one draw, suppose that the facts \cref{def:final-data} hold at the last MLP,
    that the mean square of \cref{def:scaled-bias-grad} is bounded, that the average fourth power
    of the rectified preactivations is at least $c_4 > 0$, and that the loss gradient is nearly
    orthogonal to the MLP output, with a tolerance proportional to $\eta$. Then, for
    $0 < \eta \le 1$, the conditions \cref{def:weight-data} hold with explicit numbers, where $m$ is
    a constant times $\eta^3/d$. Nothing here is random. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.weight_data_of_final

/-! ## The second condition on the draw is typical -/

attribute [blueprint "def:decoupled" (title :=
    /-- The loss gradient is decoupled from the MLP output -/)
  (statement := /-- A condition on the draw, for one token with target class $0$, with a tolerance
    $\delta$: the depth ratio times the dot product of the loss gradient at the unscaled output of
    the last MLP with that output is at most $\delta$ in absolute value. -/)]
  JaxHPLean.Transformer.BranchSignal.Decoupled
attribute [blueprint "lem:decoupled-law" (title := /-- Decoupling is typical -/)
  (statement := /-- For $v > 0$ and every fixed $\delta > 0$, along every sequence of binary shapes
    whose width and depth tend to infinity, the condition \cref{def:decoupled} with tolerance
    $\delta$ holds with probability tending to one. -/)
  (proof := /-- The dot product is bounded by the covariance of the readout contrast with the MLP
    output and by the initial margin. The readout is independent of the rest of the network, so the
    covariance is small, and the initial margin is small. -/)
  (latexEnv := "lemma")] JaxHPLean.Transformer.BranchSignal.decoupled_law

/-! ## Constrained layers -/

attribute [blueprint "def:rk-run" (title := /-- Runge–Kutta training -/)
  (statement := /-- $t$ steps of an explicit Runge--Kutta method, where step $t$ follows the
    field $G_t$. -/)] JaxHPLean.RungeKutta.run
attribute [blueprint "def:coordinate-field" (title :=
    /-- Training field with one rate per weight -/)
  (statement := /-- For each weight: minus its rate times the derivative of the loss in that weight,
    all other weights held fixed. Where the derivative does not exist Lean's value is $0$. -/)]
  JaxHPLean.Constrained.field
attribute [blueprint "def:tie" (title := /-- Tying weights along orbits -/)
  (statement := /-- The linear map that gives every weight the value of the free parameter of its
    orbit under the group action. -/)] JaxHPLean.Constrained.tie
attribute [blueprint "def:orbit-size" (title := /-- Orbit size -/)
  (statement := /-- The number of weights in an orbit, that is, how many weights share one
    parameter. -/)] JaxHPLean.Constrained.mult

