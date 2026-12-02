# Optimal Stopping and Priority-Fee Control Model

## 1. Model description

We consider a finite-horizon problem over blocks $n=0,\ldots,N$. The objective is to minimize the expected transaction cost, subject to a deadline.

The transaction can operate in two different regimes:

1. **Inactive regime:** the transaction has not yet been submitted. At each block, we can either wait or enter the market by submitting the transaction.
2. **Active regime:** the transaction has already been submitted and is pending in the mempool. It cannot be withdrawn costlessly, but its priority fee can be increased. The priority fee is constrained to be nondecreasing.

We denote by $S_n$ the observable state of the system at block $n$, taking values in a Borel subset of $\mathbb R^3$. The state contains the relevant information about the blockchain conditions.

Let $B_n$ denote the base fee at block $n$, and let $M$ be the penalty associated with failure to include the transaction by the deadline.

We assume that the priority fee belongs to the compact interval $[0,M]$, since choosing a priority fee larger than $M$ cannot be optimal.

For a given priority fee $p$, let
$$
I_{n+1}(S_{n+1},p)\in\{0,1\}
$$
be the indicator that the transaction is included in block $n+1$.

The joint conditional distribution of $(S_{n+1},I_{n+1})$, given the current state $S_n=s$ and the priority fee $p$, is described by a transition kernel
$$
Q_n(ds',di\mid s,p).
$$

The objective is to minimize the expected total cost, including the cost of inclusion or the terminal penalty.

## 2. Active regime: priority-fee control

Let
$$
U_n(s,p)
$$
denote the minimum expected future cost at block $n$, conditional on the transaction already being pending in the mempool, with current state $S_n=s$ and current priority fee $p$.

At each block, we can choose a new priority fee $q\geq p$. In particular, choosing $q=p$ corresponds to keeping the existing priority fee unchanged.

The Bellman equation is
$$
\boxed{
\begin{aligned}
U_n(s,p)
=
\inf_{q\in[p,M]}
\mathbb E\bigg[
&I_{n+1}(S_{n+1},q)
(B_{n+1}+q)
\\
&+(1-I_{n+1}(S_{n+1},q))
U_{n+1}(S_{n+1},q)
\;\big|\;S_n=s
\bigg].
\end{aligned}
}
$$

Equivalently, using the joint transition kernel,
$$
\boxed{
\begin{aligned}
U_n(s,p)
=
\inf_{q\in[p,M]}
\int
\big[
&i(B(s')+q)
\\
&+(1-i)U_{n+1}(s',q)
\big]
Q_n(ds',di\mid s,q).
\end{aligned}
}
$$

The interpretation is as follows:

- If the transaction is included in block $n+1$, we pay the base fee plus the chosen priority fee.
- If the transaction is not included, it remains pending in the mempool, with the updated priority fee $q$, and we continue from the next block.

The constraint $q\geq p$ guarantees that the priority fee is nondecreasing throughout the lifetime of the pending transaction.

Importantly, the decision $q$ is made before observing the next state and the inclusion outcome.

## 3. Inactive regime: optimal stopping

Let
$$
C_n(s)
$$
denote the minimum expected future cost at block $n$, conditional on the transaction not having been submitted yet and on the current state being $S_n=s$.

There are two possible decisions:

- **Wait:** do not submit the transaction and retain the possibility of entering the market at a later block.
- **Enter:** submit the transaction immediately, with initial priority fee zero.

The corresponding Bellman equation is
$$
\boxed{
C_n(s)
=
\min\left\{
\mathbb E[C_{n+1}(S_{n+1})\mid S_n=s],
U_n(s,0)
\right\}.
}
$$

The first term represents the expected cost of waiting, while the second represents the expected cost of entering the market immediately and subsequently managing the priority fee.

Once the transaction enters the active regime, it cannot return to the inactive regime.

## 4. Terminal conditions

At the end of the horizon, if the transaction has not been included, the penalty $M$ is incurred, independently of whether the transaction was ever submitted.

Thus, the terminal conditions are
$$
\boxed{
C_{N+1}(s)=M,
\qquad
U_{N+1}(s,p)=M.
}
$$

## 5. Remark on the conditional inclusion probability

For a fixed priority fee $p$, define
$$
\mathbb E_n[I_{n+1}(p)]
:=
\mathbb E[
I_{n+1}(S_{n+1},p)\mid S_n
].
$$

This quantity represents the probability of being included in block $n+1$, given the priority fee chosen and the state process evolving from the current (old) block $n$.

By the tower property of conditional expectation, the inclusion-cost component can be expressed using the conditional inclusion probability. In particular since $B_n$ is a predictable process,
$$
\begin{aligned}
&\mathbb E_n[
I_{n+1}(p)(B_{n+1}+p)
]
\\
&\qquad =
\mathbb E_n[
I_{n+1}(p)
](B_{n+1}+p).
\end{aligned}
$$

However, for the continuation component such a simplification is not possible since $S_n$ is not predictable,
$$
\mathbb E_n[
(1-I_{n+1}(p))U_{n+1}(S_{n+1},p)
],
$$
the marginal conditional inclusion probability alone is generally insufficient. We need the joint conditional law of $I_{n+1}$ and $S_{n+1}$, since inclusion and the next state need not be conditionally independent.

Consequently, estimating the continuation term requires modelling their joint distribution, or equivalently the conditional inclusion probability given both the current and next states:
$$
\mathbb P(
I_{n+1}=1
\mid S_n=s,S_{n+1}=s',p
).
$$
Indeed by conditioning
$$
Q_n(ds',di\mid s,p)=P(I_{n+1}=i\mid S_n=s,S_{n+1}=s',p)\mu_{S_{n+1}\mid S_n=s,p}(ds')
$$
This distinction is important when constructing the statistical estimation procedure: the marginal inclusion probability may suffice for the inclusion-cost component after applying the tower property, whereas the continuation component requires the dependence structure between inclusion and the next state.

# Statistical Calibration and Existence of an Optimal Policy

## 1. Existence theorem

We aim to establish existence of an optimal Markov feedback policy for the finite-horizon stopping-control problem.

The main result we wish to use is the standard finite-horizon dynamic programming existence theorem for Markov decision processes.

Let $E$ be the state space and let $Q_n(ds',di\mid s,q)$ denote the joint conditional transition kernel of the next state and the inclusion indicator, given the current state $s$ and chosen priority fee $q$.

The active-regime Bellman equation is
$$
U_n(s,p)=\inf_{q\in[p,M]}G_n(s,p,q),
$$
where
$$
G_n(s,p,q)=
\int
\left[
i(B(s')+q)+(1-i)U_{n+1}(s',q)
\right]Q_n(ds',di\mid s,q).
$$

A convenient set of sufficient conditions for existence of an optimal Markov policy is:

1. The state space $E$ is a Borel subset of a Polish space.
2. The admissible action correspondence $A(p)=[p,M]$ is nonempty, compact and has a closed graph.
3. The joint transition kernel $Q_n$ is weakly continuous in $(s,q)$.
4. The one-step cost is bounded and continuous.
5. The terminal cost is bounded and Borel measurable.

Under these assumptions, backward induction gives continuous value functions, and the minimum is attained at every stage. Moreover, there exists a Borel-measurable optimal selector
$$
q_n^*(s,p)\in\operatorname*{argmin}_{q\in[p,M]}G_n(s,p,q).
$$

The inactive-regime problem involves only two possible decisions (wait or enter), so an optimal stopping rule can also be obtained by backward induction.

The main objective of the statistical calibration is therefore to construct a transition kernel satisfying these regularity assumptions, or at least weaker conditions ensuring lower semicontinuity of the Bellman objective and existence of measurable minimizers.

## 2. Calibration strategy: separate state dynamics and inclusion

Write the observable blockchain state as
$$
Z_n=(B_n,X_n),
$$
where $B_n$ is the base fee and $X_n\in[0,1]$ is block fullness.

The base fee evolves deterministically:
$$
B_{n+1}=F(B_n,X_n),
$$
Thus, the stochastic component of the state transition is essentially the evolution of $X_n$.

We propose a two-step calibration procedure.

**Step 1: Estimate the conditional distribution of the next state.**

Estimate
$$
\mu_n(dx'\mid z)
=
\mathbb P(X_{n+1}\in dx'\mid Z_n=z).
$$

NOTE: Since $B_{n+1}$ is deterministically dependant upon $Z_n$ by conditioning on $Z_n$ we also condition on $B_{n+1}$ (so we condition wrt all the information we have at step $n$).
Together with the deterministic base-fee update, this determines the conditional distribution of $Z_{n+1}$.

**Step 2: Estimate the conditional inclusion probability.**

For a chosen priority fee $p$, estimate
$$
\pi_n(z,x',p)
=
\mathbb P(I_{n+1}=1\mid Z_n=z,X_{n+1}=x',p).
$$

The joint transition kernel is then
$$
\boxed{
Q_n(dx',di\mid z,p)
=
\mu_n(dx'\mid z)
\pi_n(z,x',p)^i
(1-\pi_n(z,x',p))^{1-i}.
}
$$

This decomposition does not assume independence between inclusion and the next state: the inclusion probability explicitly depends on $X_{n+1}$.

It does assume that the transition law of block fullness is unaffected by the priority fee of our individual transaction.

The resulting active-regime Bellman equation becomes
$$
\boxed{
\begin{aligned}
U_n(z,p)=\inf_{q\in[p,M]}
\int \big[
&\pi_n(z,x',q)(B_{n+1}+q)
\\
&+(1-\pi_n(z,x',q))U_{n+1}(z',q)
\big]\mu_n(dx'\mid z),
\end{aligned}
}
$$
where $z'=(B_{n+1},x')$.

## 3. Candidate models for the fullness dynamics

We consider four possible specifications for the conditional distribution of $X_{n+1}$.

### 3.1 Logistic autoregressive model

Transform fullness using
$$
Y_n=\operatorname{logit}(X_n)
=\log\frac{X_n}{1-X_n}.
$$

Then specify
$$
Y_{n+1}
=
a+bY_n+c\log B_n+\sigma\varepsilon_{n+1},
$$
where $\varepsilon_{n+1}$ is an innovation, initially assumed Gaussian.

Recover fullness through
$$
X_{n+1}=\frac{1}{1+e^{-Y_{n+1}}}.
$$

**Pros**
- Simple and computationally inexpensive.
- Automatically respects the boundedness of fullness.
- Provides a convenient parametric conditional distribution.

**Cons**
- May fail to capture multimodality and nonlinear dependencies.
- Gaussian innovations may underestimate extreme congestion events.
- Requires special treatment of observations exactly equal to zero or one.

### 3.2 Beta autoregressive model

Directly model fullness through
$$
X_{n+1}\mid Z_n=z
\sim \operatorname{Beta}(\alpha(z),\beta(z)).
$$

For example, parameterize
$$
\begin{aligned}
\log\alpha(z)&=a_0+a_1X_n+a_2\log B_n,\\
\log\beta(z)&=b_0+b_1X_n+b_2\log B_n.
\end{aligned}
$$

**Pros**
- Naturally models a bounded random variable.
- Allows the conditional mean and variance to depend on the current state.
- Provides a smooth conditional distribution under continuous parameterizations.

**Cons**
- Cannot represent multimodal distributions.
- Does not assign positive probability to exactly zero or one.
- May be insufficient for heavy-tailed or highly asymmetric conditional distributions.

A zero/one-inflated beta model can be used if boundary observations are frequent.

### 3.3 Heavy-tailed autoregressive model

Use the logistic transformation and replace Gaussian innovations with Student-$t$ innovations:
$$
Y_{n+1}
=
a+bY_n+c\log B_n+\sigma\varepsilon_{n+1},
\qquad
\varepsilon_{n+1}\sim t_\nu.
$$

Then
$$
X_{n+1}=\frac{1}{1+e^{-Y_{n+1}}}.
$$

**Pros**
- Captures unusually large congestion shocks.
- More robust to extreme observations than Gaussian autoregression.
- Preserves boundedness after transformation.

**Cons**
- Requires estimation of the degrees of freedom $\nu$.
- May be unnecessarily flexible if the conditional tails are not particularly heavy.
- Does not automatically capture multimodality.

### 3.4 Empirical conditional transition distribution

Estimate the conditional distribution nonparametrically using historical observations:
$$
\widehat\mu(dx'\mid z)
=
\frac{
\sum_{k=1}^{m}w_k(z)\delta_{X_{k+1}}(dx')
}{
\sum_{k=1}^{m}w_k(z)
},
$$
where $w_k(z)$ are kernel or nearest-neighbour weights.

**Pros**
- Does not impose a parametric distribution.
- Naturally captures asymmetry, multimodality and empirical tail behaviour.
- Provides a useful benchmark for parametric models.

**Cons**
- Suffers from the curse of dimensionality.
- May perform poorly in rarely observed states.
- Does not automatically guarantee continuity of the estimated transition kernel.

A discretized Markov chain can also be constructed by partitioning $[0,1]$ into intervals and estimating transition probabilities between them. This is particularly useful as a computational approximation, although discretization errors must be assessed.

## 4. Candidate models for the inclusion mechanism

We consider two alternative specifications.

### 4.1 Probabilistic inclusion: sigmoid model

Introduce a state-dependent competitive priority-fee threshold $h(z,x')$ and define
$$
\boxed{
\pi(z,x',p)
=
\frac{1}{
1+\exp\left(-\frac{p-h(z,x')}{\tau}\right)
},
\qquad \tau>0.
}
$$

The inclusion indicator is conditionally Bernoulli:
$$
I_{n+1}\mid(z,x',p)
\sim\operatorname{Bernoulli}(\pi(z,x',p)).
$$

For example, the threshold can be parameterized as
$$
h(z,x')
=
\beta_0+\beta_1x'
+\beta_2\log B_{n+1}
+\beta_3X_n.
$$

Here $\tau$ controls the smoothness of the inclusion probability around the estimated threshold.

**Pros**
- Smooth dependence on the priority fee.
- Convenient statistical estimation using logistic regression.
- Naturally compatible with weak continuity assumptions for the existence theorem.
- Allows uncertainty in inclusion outcomes.

**Cons**
- The sigmoid is an approximation to the actual inclusion mechanism.
- Requires calibration of the threshold and temperature parameter.
- May not adequately capture sharp inclusion boundaries.

### 4.2 Deterministic inclusion boundary

Alternatively, define
$$
\boxed{
I_{n+1}
=
\mathbf 1_{\{p\geq h(z,x')\}}.
}
$$

In this specification, inclusion is deterministic conditional on the next state and chosen priority fee.

**Pros**
- Simple structural interpretation.
- Directly represents a competitive inclusion threshold.
- Avoids introducing an additional Bernoulli random variable.

**Cons**
- The inclusion indicator is discontinuous in the priority fee.
- The Bellman objective need not be continuous.
- Existence of an optimal policy requires additional regularity arguments.

However, if the conditional distribution of $X_{n+1}$ is sufficiently regular and the threshold boundary has probability zero, integration over the next-state distribution can restore continuity of the expected Bellman objective.

Thus, the deterministic specification should not be excluded a priori.

## 5. Criteria for model selection

The objective is not simply to maximize the predictive accuracy of the state process. The primary goal is to obtain a better transaction-cost reduction through the optimal policy.

Model selection should therefore be conducted at two levels.

### 5.1 Statistical validation

For the fullness dynamics, compare:
- Out-of-sample log-likelihood.
- Continuous Ranked Probability Score (CRPS).
- Conditional quantile coverage.
- Calibration of extreme congestion events.
- Stability across different time periods.

For the inclusion mechanism, compare:
- Log-loss.
- Brier score.
- Reliability diagrams.
- Calibration around the competitive inclusion threshold.
- Performance across different congestion levels.

### 5.2 Economic validation

For each candidate model:

1. Estimate the conditional transition distribution and inclusion mechanism using training data.
2. Solve the corresponding Bellman equations.
3. Obtain the optimal stopping and priority-fee policies.
4. Evaluate the policies on a separate chronological test dataset.
5. Compare their realized transaction costs against fixed-fee and simpler fee-adjustment strategies.

The main performance indicators should be:
$$
\begin{aligned}
&\text{Expected total transaction cost},\\
&\text{Expected priority fee paid},\\
&\text{Probability of missing the deadline},\\
&\text{Expected number of blocks until inclusion},\\
&\text{Expected number of priority-fee increases}.
\end{aligned}
$$

The final model should be selected primarily according to its out-of-sample economic performance, subject to satisfactory statistical calibration.

In particular, a model with slightly worse state-prediction accuracy may still produce a substantially better optimal policy.

**Important:** Counterfactual policy evaluation must avoid look-ahead bias. At each simulated decision, only information available at that block can be used. Historical block outcomes can be used to evaluate a policy only under an appropriate assumption that the individual transaction does not materially alter the block dynamics or the competing transactions' inclusion outcomes.