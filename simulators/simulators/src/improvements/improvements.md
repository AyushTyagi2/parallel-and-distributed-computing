# IMPROVEMENTS.md — Future Directions and Research Proposals

> Research proposal document for ML-Assisted HPC Communication Simulation  
> Evidence-driven recommendations based on empirical findings

---

## Overview

This document analyzes the limitations of the current approach and proposes concrete improvements grounded in what was learned from the data. The findings are organized from strongest evidence to more speculative directions.

---

## 1. Why Static Models Fail

Static simulators (LogGOP, SimGrid) parameterize communication with a small set of constants calibrated on a reference platform. The empirical evidence from this project shows these models fail in three distinct, measurable ways.

### 1.1 Systematic Underprediction Across the Board

LogGOP predicts communication times of 1–2 ms for ring-Allreduce on CDAC at small message sizes. The measured actual times are 60–80 ms — a factor of ~40×. This isn't noise: it's a systematic failure of the latency parameter `L`, which in the LogGOP formulation is tuned for a different network fabric.

CDAC cluster errors (MAPE):  
- LogGOP: **90.7%** overall; 95.0% at ≤64KB; 83.6% at ≥256KB  
- SimGrid: **121.3%** overall; 79.1% at ≤64KB; **191.5%** at ≥256KB

The direction of SimGrid errors flips between small and large messages (underpredicts at small, overpredicts at large), confirming that both the latency and bandwidth parameters are mis-calibrated for this cluster.

### 1.2 PPN Amplification Is Unmodeled

On LitePie, LogGOP MAPE grows monotonically with ppn:

| ppn | LogGOP MAPE | SimGrid MAPE |
|-----|-------------|--------------|
| 1   | 166.7%      | 198.4%       |
| 2   | 337.0%      | 264.5%       |
| 4   | 541.2%      | 325.2%       |

At ppn=4 with 10 nodes, there are 40 total ranks. Of these, 4 are on each node and communicate via shared memory rather than the network. The effective collective operation is a hybrid of intra-node and inter-node transfers — a combination that neither LogGOP nor SimGrid models in its default parameterization. This is a structural modeling failure, not a calibration failure: no choice of `L` and `BW` parameters will fix it.

### 1.3 Bandwidth Saturation at Large Messages

At 4MB messages on CDAC, SimGrid overpredicts actual time by 325–570% (relative error of 3.2–4.7×). SimGrid assumes the full rated network bandwidth is available per operation. In reality, large collective operations saturate shared network resources: multiple simultaneous ring-allreduce segments, HOL blocking, and RDMA registration overhead reduce effective bandwidth well below the rated link speed. This effect grows with message size and is not captured by any fixed `BW` parameter.

---

## 2. Why Errors Are Learnable

Despite being large, the simulator errors are not random. They exhibit clear structure that makes them learnable by ML.

### 2.1 Regime-Structured Residuals

The signed relative error `r = (predicted - actual) / actual` shows a clear pattern:
- At small messages (≤64KB): both simulators are negative (they underpredict, actual is much larger)
- At large messages (≥256KB): LogGOP is still negative; SimGrid flips to positive (overpredicts)
- The transition point is consistent across node counts

This means the residual is a smooth, structured function of message size — precisely the kind of function that tree models learn efficiently.

### 2.2 PPN-Conditional Patterns

LogGOP residuals at ppn=2 are roughly 2× larger than at ppn=1, and at ppn=4 roughly 3× larger. This near-linear amplification in log-space suggests that `tasks_per_node` enters the residual multiplicatively — a form that XGBoost can capture with interaction features.

### 2.3 Threshold Effects

The bandwidth-latency transition creates a natural threshold near 256KB where the slope of the `time vs. message_size` curve changes abruptly. Tree models implement threshold logic natively through their split structure. This is one reason XGBoost works so well on this data despite its simplicity: the data's dominant structure is threshold-based, and trees are universal threshold learners.

---

## 3. Why XGBoost Helped

XGBoost achieved MAPE of 4.0% on CDAC and 9.6% on LitePie, compared to 90–540% for static simulators. Several properties explain this:

### 3.1 Non-Linear Threshold Handling

The latency-to-bandwidth transition at ~256KB is a discontinuity in the first derivative of communication time with respect to message size. Gradient boosted trees handle such discontinuities naturally by splitting on `message_size_bytes` at the transition point. Neural networks would require careful architecture choices to represent the same structure; XGBoost finds it automatically.

### 3.2 Interaction Modeling Without Feature Engineering

The interaction between `tasks_per_node` and `message_size_bytes` (large messages at high ppn are especially mispredicted by LogGOP) is captured through tree splits that condition on both variables simultaneously. No explicit interaction features needed to be engineered.

### 3.3 Tabular Data Suitability

HPC timing data is inherently tabular: small, structured, heterogeneous feature types (integer node counts, byte counts, float timing), with strong feature interactions and threshold effects. This is the canonical setting where gradient boosted trees outperform neural networks — a finding well-supported in the ML literature (Chen & Guestrin, 2016; Grinsztajn et al., 2022).

### 3.4 Low Inference Cost

A trained XGBoost model with 200 trees makes predictions in microseconds. This is essential for runtime use in job schedulers, which may query communication time estimates thousands of times per scheduling cycle.

---

## 4. Why Extrapolation Failed

This section describes the most important limitation discovered during the project.

### 4.1 The Fundamental Problem: Partition-Based Prediction

Decision trees partition the feature space into non-overlapping rectangular regions. Within each leaf, the prediction is a constant (in regression trees) or a constant additive update (in boosted trees). This architecture is excellent for interpolation — predicting within the convex hull of the training data — but breaks down at the boundary.

For a node count `n` not seen during training:
1. The query falls in the leaf defined by the nearest training split boundary
2. The leaf was fit to training data at `n ≤ 12`, not to `n = 14` or `n = 16`
3. The model returns the leaf's constant prediction, which does not grow with `n`
4. Result: predictions **plateau** rather than continuing the physical scaling trend

### 4.2 Measured Impact

Proper train/test split results (XGBoost trained **only** on train nodes, evaluated on held-out test nodes):

**CDAC** — Train: n ∈ {6, 8, 10, 12} → Test: n ∈ {14, 16}

| Model | MAPE (train) | MAPE (TEST) | RMSE train (ms) | RMSE test (ms) |
|-------|-------------|------------|-----------------|----------------|
| LogGOP | 89.6% | 92.9% | 78.61 | 98.83 |
| SimGrid | 121.8% | 120.3% | 244.00 | 311.54 |
| XGBoost | **3.9%** | **8.1%** | 2.15 | 13.41 |

**LitePie** — Train: n ∈ {6, 8} → Test: n = 10

| Model | MAPE (train) | MAPE (TEST) | RMSE train (ms) | RMSE test (ms) |
|-------|-------------|------------|-----------------|----------------|
| LogGOP | 306.5% | 431.7% | 54.69 | 75.29 |
| SimGrid | 210.6% | 367.1% | 139.98 | 220.68 |
| XGBoost | **11.0%** | **110.4%** | 0.91 | 5.58 |

**Key findings from proper evaluation:**

The CDAC result is encouraging: 8.1% on test nodes vs 3.9% on train — a modest degradation, still 11× better than LogGOP. However, LitePie tells a different and more alarming story: 110.4% MAPE on n=10 vs 11.0% on n ∈ {6, 8}. This 10× degradation reveals severe extrapolation failure driven by the PPN interaction:

- At n=10 with ppn=4, total_ranks=40 — a configuration the model has never seen at this scale
- The model cannot distinguish the qualitatively different intra/inter-node topology at 10 nodes
- This confirms the structural warning in Section 4.3: more training data at intermediate points will not resolve this

While 8.1% on CDAC (test) is still far better than the static simulators (>90%), the LitePie result shows the model **must not** be deployed on unseen node × ppn combinations without OOD detection.

### 4.3 Why More Data Doesn't Fix This

Adding more training data at intermediate node counts will not solve extrapolation. Trees will simply build finer partitions between the training points — but the leaf at the highest training node count still cannot predict growth beyond it. The only architectures that intrinsically extrapolate are those that encode a continuous functional form: linear models, polynomial regression, Gaussian processes with appropriate kernels, and neural networks with appropriate inductive biases.

### 4.4 Practical Implication

Any deployment of XGBoost (or any tree model) for communication time prediction must:
- Monitor whether inference queries fall outside the training distribution
- Apply distributional shift detection on the feature vector
- Fall back to an analytical model when out-of-distribution

The LitePie result (110% test MAPE vs 11% train MAPE) is particularly important: it demonstrates that even a small extrapolation step in node count — from n=8 to n=10 — can cause an order-of-magnitude degradation when combined with multi-ppn configurations. In practice, this means OOD detection is **not optional** but a hard deployment requirement.

---

## 5. Proposed Hybrid Architecture

### 5.1 Architecture Definition

```
predicted_time(msg, n, ppn) =
    t_analytical(msg, n, ppn)     # physics-based extrapolation
    +
    ML_residual(msg, n, ppn)      # data-driven calibration
```

Where `t_analytical` is a bandwidth-latency model:

```
t_analytical = (2 * (n-1) / n) * (L + msg / BW_eff(n, ppn))
```

with `L` (latency), `BW_eff` (effective bandwidth, possibly a learned function of n and ppn), and ring-allreduce topology factor `2*(n-1)/n`.

`ML_residual` is trained on:

```
r = t_actual - t_analytical
```

### 5.2 Why This Is Better

The key insight is that **residuals are easier to extrapolate than raw times**. If the analytical model captures the dominant scaling trend, the residuals are:
- Smaller in magnitude (reducing the difficulty of the regression problem)
- Smoother in functional form (reducing overfitting risk)
- Closer to zero at points outside the training distribution (better extrapolation by fallback to the analytical component)

Even if the ML residual component fails to extrapolate (due to its tree-based nature), the hybrid prediction degrades gracefully to the analytical model rather than plateauing at an incorrect value.

### 5.3 Physics-Informed Residual Learning

Further improvement: train the ML component to learn a physically-interpretable representation of the residual. Possible approaches:

**Bandwidth correction factor.** Model the residual as `BW_rated * delta_BW(n, ppn, msg)` where `delta_BW` is an ML-predicted efficiency factor in [0, 1]. This enforces physical plausibility (no negative bandwidth corrections) and may generalize better.

**Regime indicator features.** Explicitly add features for communication regime:
```python
is_latency_bound = (msg <= latency_bw_threshold(n, ppn))
eager_rendezvous = (msg <= MPI_RENDEZVOUS_THRESHOLD)
bandwidth_saturation = (msg / (n * ppn) > per_link_threshold)
```

### 5.4 Monotonicity Constraints

Communication time should be monotonically non-decreasing in message size (for fixed n, ppn), and monotonically non-decreasing in n and ppn (for fixed msg). Standard XGBoost does not enforce this.

XGBoost supports monotonicity constraints via the `monotone_constraints` parameter. Applying this would prevent physically implausible predictions where increasing message size is predicted to *decrease* communication time, which currently occurs at individual data points due to measurement noise.

---

## 6. Better Feature Engineering

The current feature set (`message_size_bytes, nodes, tasks_per_node, total_ranks`) is minimal. The following additions would improve both accuracy and interpretability.

### 6.1 Bandwidth-Threshold Features

```python
# Empirically-determined threshold where bandwidth effects dominate
BW_THRESHOLD = 262144  # 256KB on CDAC

features['is_bandwidth_bound'] = (msg >= BW_THRESHOLD).astype(int)
features['bw_regime_fraction'] = msg / BW_THRESHOLD  # continuous version
```

This explicitly encodes the regime information rather than requiring the model to learn the threshold from scratch.

### 6.2 Per-Rank Message Size

In a ring-allreduce, each rank sends and receives `msg / total_ranks` bytes per step. This per-rank volume is a better predictor of network utilization than raw message size:

```python
features['msg_per_rank'] = msg / total_ranks
```

### 6.3 Eager/Rendezvous Protocol Flag

Most MPI implementations switch from "eager" (small message, sender pushes) to "rendezvous" (receiver pull) protocol at a message size threshold (typically 64KB–128KB for InfiniBand). This switch introduces additional latency:

```python
MPI_RENDEZVOUS_THRESHOLD = 65536
features['uses_rendezvous'] = (msg >= MPI_RENDEZVOUS_THRESHOLD).astype(int)
```

### 6.4 Node-Local Rank Fraction

At ppn > 1, the fraction of communication that stays intra-node changes the effective topology:

```python
features['intranode_fraction'] = (tasks_per_node - 1) / total_ranks
features['internode_fraction'] = 1 - features['intranode_fraction']
```

---

## 7. Validation Methodology

The current validation setup (single train-test split by node count) captures the most important failure mode but has limitations.

### 7.1 Required Validation Protocols

**Held-out message sizes.** Train on msg ≤ 1MB, test on 4MB. Evaluates bandwidth-saturation extrapolation. More stringent than held-out node counts because 4MB is the regime where simulators fail most severely.

**Cross-cluster validation.** Train on CDAC, evaluate on LitePie (or vice versa). The most demanding test of generalization — different hardware, network, and PPN configurations. A model that passes this test would be truly cluster-agnostic.

**Held-out PPN configurations.** Train on ppn ∈ {1, 2}, test on ppn=4. Evaluates whether the model can extrapolate to denser packing without having seen it.

### 7.2 Leakage Prevention

A subtle but important issue: the `total_ranks` feature is computed as `nodes * tasks_per_node`. It is therefore perfectly collinear with those two features. Including it does not add information, but it may create the illusion that the model "knows" the rank count independently. In a deployment where rank count differs from training (e.g., non-rectangular node configurations), this could cause silent failures.

Recommendation: either exclude `total_ranks` or use it as the primary feature and derive `nodes` and `tasks_per_node` from it.

### 7.3 Leave-One-Configuration-Out

A more conservative validation than simple train-test split:

```python
for holdout_n in node_counts:
    train = data[data.nodes != holdout_n]
    test  = data[data.nodes == holdout_n]
    model.fit(train[feats], train['time_actual'])
    errors.append(evaluate(model, test))
```

This gives a less optimistic estimate of deployment performance.

---

## 8. Future Directions

### 8.1 Gaussian Processes

Gaussian Processes (GPs) with a kernel designed for communication physics would naturally:
- Encode smoothness assumptions (communication time is smooth in message size)
- Provide uncertainty quantification (useful for scheduler risk modeling)
- Extrapolate via the covariance structure rather than constant leaf values

A Matérn kernel with ARD (automatic relevance determination) and a linear trend component for the bandwidth regime is a natural starting point.

### 8.2 Symbolic Regression

Symbolic regression (e.g., PySR) attempts to discover the functional form of the mapping from features to communication time. Applied to the residuals of an analytical model, it might recover interpretable corrections like:

```
residual ≈ 0.023 * log(ppn) * sqrt(msg / 1e6)
```

Such expressions are directly interpretable by systems engineers and can be verified against physical intuition.

### 8.3 Online Learning and Adaptive Calibration

Communication times drift over time due to network congestion, hardware aging, and workload changes. A production system should update its model periodically using recent measurements. Online learning approaches:

- Incremental XGBoost (adding new trees without retraining from scratch)
- Sliding-window retraining (use only the last N days of measurements)
- Bayesian updating of GP parameters

### 8.4 Scheduler-Aware Adaptation

The ultimate deployment of this system is inside an HPC job scheduler (SLURM, PBS, LSF). The scheduler can:
- Log predicted vs. actual communication times for each completed job
- Use these as training data for model updates
- Provide uncertainty-aware scheduling (prefer lower-risk job placements when predictions are uncertain)

This creates a closed feedback loop that continuously improves prediction accuracy as the system runs.

### 8.5 Topology-Aware Routing Features

The current model has no topology features. On real clusters, the network path between nodes depends on the switch fabric and routing algorithm. Two jobs with the same node count may have very different communication performance depending on whether their nodes span a single ToR switch or multiple spine switches.

Adding topology-aware features (number of switch hops, shared links with other active jobs, topology type) would substantially improve accuracy for large-scale jobs and would enable the model to predict contention effects.

---

## Summary of Recommended Actions

| Priority | Action | Expected Impact |
|----------|--------|----------------|
| High | Implement hybrid analytical + ML residual model | Better extrapolation, graceful degradation |
| High | Add monotonicity constraints to XGBoost | Physically plausible predictions |
| High | Implement out-of-distribution detection | Prevent silent failures in deployment |
| Medium | Add regime-indicator features (BW threshold, eager/rendezvous) | Improved accuracy in transition region |
| Medium | Leave-one-configuration-out validation | More honest performance estimates |
| Medium | Cross-cluster validation (CDAC ↔ LitePie) | Generalization assessment |
| Low | Explore Gaussian Processes with physics kernel | Uncertainty quantification |
| Low | Symbolic regression on residuals | Interpretable correction expressions |
| Low | Online learning with scheduler feedback loop | Continuous adaptation to drift |

---

*All recommendations are grounded in empirical findings from the CDAC and LitePie datasets. No improvements are proposed without specific evidence motivating them.*