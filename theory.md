# Mathematical Theory: PINN for Enzyme Kinetics

## 1. Michaelis-Menten Enzyme Kinetics

### 1.1 The Reaction Scheme

Consider a simple enzymatic reaction:

$$
E + S \xrightarrow{k_1} ES \xrightarrow{k_{cat}} E + P
$$

Where:
- $E$ = Enzyme
- $S$ = Substrate
- $ES$ = Enzyme-Substrate complex
- $P$ = Product
- $k_1$ = Forward rate constant
- $k_{cat}$ = Catalytic rate constant (turnover number)

### 1.2 The Michaelis-Menten Equation

Under the quasi-steady-state approximation (QSSA), the rate of product formation is:

$$
\frac{d[P]}{dt} = V_{max} \frac{[S]}{K_m + [S]}
$$

Where:
- $V_{max} = k_{cat}[E_0]$ is the maximum reaction velocity
- $K_m = \frac{k_{-1} + k_{cat}}{k_1}$ is the Michaelis constant
- $[E_0]$ is the total enzyme concentration

### 1.3 The Governing ODE System

For our digital twin, we'll track substrate $[S](t)$ and product $[P](t)$:

$$
\begin{aligned}
\frac{d[S]}{dt} &= -\frac{V_{max} [S]}{K_m + [S]} \\
\frac{d[P]}{dt} &= \frac{V_{max} [S]}{K_m + [S]}
\end{aligned}
$$

With initial conditions:
$$
[S](0) = S_0, \quad [P](0) = 0
$$

---

## 2. Physics-Informed Neural Network (PINN) Formulation

### 2.1 The Neural Network Approximation

We use a neural network $\mathcal{N}_\theta$ parameterized by weights $\theta$ to approximate the solution:

$$
\begin{aligned}
\hat{S}(t) &= \mathcal{N}_\theta^{(S)}(t) \\
\hat{P}(t) &= \mathcal{N}_\theta^{(P)}(t)
\end{aligned}
$$

### 2.2 Automatic Differentiation for Time Derivatives

The key insight is using **automatic differentiation** to compute $\frac{d\hat{S}}{dt}$ and $\frac{d\hat{P}}{dt}$ directly from the network:

$$
\frac{d\hat{S}}{dt} = \frac{\partial \mathcal{N}_\theta^{(S)}}{\partial t}
$$

This is computed via the **chain rule** through backpropagation:

$$
\frac{\partial \mathcal{N}_\theta^{(S)}}{\partial t} = \sum_{i} \frac{\partial \mathcal{N}_\theta^{(S)}}{\partial w_i} \frac{\partial w_i}{\partial t}
$$

In PyTorch, this is done automatically using `torch.autograd.grad()`.

---

## 3. The Loss Function: Data + Physics

### 3.1 Data Loss (Measurement Fidelity)

Measures how well predictions match experimental observations at times $\{t_i\}_{i=1}^N$:

$$
\mathcal{L}_{data} = \frac{1}{N} \sum_{i=1}^N \left[ \left(\hat{S}(t_i) - S_{obs,i}\right)^2 + \left(\hat{P}(t_i) - P_{obs,i}\right)^2 \right]
$$

This is a standard **Mean Squared Error (MSE)** loss.

### 3.2 Physics Loss (ODE Residual)

Enforces that the network satisfies the governing equations at collocation points $\{t_j\}_{j=1}^M$:

$$
\mathcal{L}_{physics} = \frac{1}{M} \sum_{j=1}^M \left[ \mathcal{R}_S(t_j)^2 + \mathcal{R}_P(t_j)^2 \right]
$$

Where the **residuals** are:

$$
\begin{aligned}
\mathcal{R}_S(t) &= \frac{d\hat{S}}{dt} + \frac{V_{max} \hat{S}}{K_m + \hat{S}} \\
\mathcal{R}_P(t) &= \frac{d\hat{P}}{dt} - \frac{V_{max} \hat{S}}{K_m + \hat{S}}
\end{aligned}
$$

**Interpretation**: If the network perfectly satisfies the ODE, these residuals are zero.

### 3.3 Initial Condition Loss

Enforces boundary conditions:

$$
\mathcal{L}_{IC} = \left(\hat{S}(0) - S_0\right)^2 + \left(\hat{P}(0) - 0\right)^2
$$

### 3.4 Total Loss

$$
\mathcal{L}_{total} = \lambda_{data} \mathcal{L}_{data} + \lambda_{physics} \mathcal{L}_{physics} + \lambda_{IC} \mathcal{L}_{IC}
$$

Where $\lambda_i$ are hyperparameters balancing different constraints.

---

## 4. The Inverse Problem: Parameter Discovery

### 4.1 Problem Statement

**Forward Problem**: Given $V_{max}$ and $K_m$, predict $S(t)$ and $P(t)$.

**Inverse Problem**: Given noisy measurements $\{S_{obs,i}, P_{obs,i}\}$, estimate $\theta = \{V_{max}, K_m\}$.

### 4.2 PINN Approach

We **jointly optimize** both:
1. Network weights $\mathbf{w}$ (to approximate solutions)
2. Physical parameters $\theta = \{V_{max}, K_m\}$ (to discover kinetics)

The optimization problem:

$$
\min_{\mathbf{w}, \theta} \quad \mathcal{L}_{total}(\mathbf{w}, \theta)
$$

This is solved via gradient descent:

$$
\begin{aligned}
\mathbf{w}^{(k+1)} &= \mathbf{w}^{(k)} - \eta \nabla_{\mathbf{w}} \mathcal{L} \\
\theta^{(k+1)} &= \theta^{(k)} - \eta \nabla_{\theta} \mathcal{L}
\end{aligned}
$$

### 4.3 Gradient Computation via Chain Rule

For parameter $V_{max}$:

$$
\frac{\partial \mathcal{L}_{physics}}{\partial V_{max}} = \frac{2}{M} \sum_{j=1}^M \mathcal{R}_S(t_j) \frac{\partial \mathcal{R}_S}{\partial V_{max}}
$$

Where:

$$
\frac{\partial \mathcal{R}_S}{\partial V_{max}} = \frac{\hat{S}}{K_m + \hat{S}}
$$

This gradient is computed automatically by PyTorch's autograd system!

---

## 5. Mathematical Foundations

### 5.1 Universal Approximation Theorem

Neural networks with sufficient width can approximate any continuous function $f: \mathbb{R}^n \to \mathbb{R}^m$ to arbitrary precision.

For our case:
$$
\exists \mathcal{N}_\theta : \mathbb{R} \to \mathbb{R}^2 \text{ such that } \|\mathcal{N}_\theta(t) - [S(t), P(t)]^T\| < \epsilon
$$

### 5.2 Automatic Differentiation Mathematics

Given a composition of functions $f = f_L \circ f_{L-1} \circ \cdots \circ f_1$, the chain rule gives:

$$
\frac{\partial f}{\partial x} = \frac{\partial f_L}{\partial f_{L-1}} \cdot \frac{\partial f_{L-1}}{\partial f_{L-2}} \cdots \frac{\partial f_1}{\partial x}
$$

For time derivatives of network output:

$$
\frac{\partial}{\partial t} \mathcal{N}(t) = \sum_l \frac{\partial \mathcal{N}}{\partial h_l} \frac{\partial h_l}{\partial t}
$$

Where $h_l$ are hidden layer activations.

### 5.3 The Jacobian Matrix

For multi-output networks, we compute the **Jacobian**:

$$
J = \begin{bmatrix}
\frac{\partial \hat{S}}{\partial t} \\
\frac{\partial \hat{P}}{\partial t}
\end{bmatrix}
$$

Each row requires a backward pass through the computational graph.

---

## 6. Why This Works: The Digital Twin Concept

A **mechanistic digital twin** differs from pure data-driven models:

1. **Interpretability**: Parameters $V_{max}, K_m$ have physical meaning
2. **Extrapolation**: Physics constraints enable prediction beyond training data
3. **Data Efficiency**: Prior knowledge (ODEs) reduces data requirements
4. **Uncertainty Quantification**: Parameter distributions reflect epistemic uncertainty

### 6.1 Comparison to Traditional Numerical Methods

| Method | Pros | Cons |
|--------|------|------|
| **ODE Solver** (Runge-Kutta) | Fast, deterministic | Requires known parameters |
| **Curve Fitting** | Simple | Doesn't enforce physics |
| **PINN** | Discovers parameters + satisfies physics | Requires careful tuning |

---

## 7. Key Calculus Concepts Used

1. **Chain Rule**: For automatic differentiation through network layers
2. **Partial Derivatives**: Computing $\frac{\partial \mathcal{L}}{\partial \theta}$ for parameter updates
3. **Gradient Descent**: Optimization in high-dimensional space $\mathbb{R}^{|\mathbf{w}| + |\theta|}$
4. **Residual Minimization**: Setting $\mathcal{R}(t) \approx 0$ via $L^2$ norm minimization

---

## 8. Summary

This PINN framework transforms enzyme kinetics from a **forward modeling problem** into a **parameter estimation problem** by:

1. Parameterizing solutions as neural networks
2. Enforcing physical laws through differentiable residuals
3. Optimizing jointly over function space and parameter space
4. Leveraging automatic differentiation to compute complex gradients

The result is a **differentiable physics engine** that learns from sparse, noisy data while respecting fundamental biochemical principles.
