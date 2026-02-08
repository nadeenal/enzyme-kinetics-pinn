# Mathematical Walkthrough: Automatic Differentiation in PINNs

## Overview for Math Students

This document explains the **calculus** and **linear algebra** machinery that makes Physics-Informed Neural Networks work. As a 2nd-year math student, you'll recognize concepts from multivariable calculus and linear algebra, but seeing them applied to neural networks reveals their true power.

---

## 1. The Neural Network as a Composite Function

### 1.1 Function Composition

A neural network with $L$ layers is a **composition of functions**:

$$
f(t) = f_L \circ f_{L-1} \circ \cdots \circ f_2 \circ f_1(t)
$$

For our enzyme kinetics PINN with 3 hidden layers:

$$
\begin{aligned}
h_1 &= \tanh(W_1 t + b_1) \\
h_2 &= \tanh(W_2 h_1 + b_2) \\
h_3 &= \tanh(W_3 h_2 + b_3) \\
[S, P] &= W_4 h_3 + b_4
\end{aligned}
$$

Where:
- $W_i \in \mathbb{R}^{n_i \times n_{i-1}}$ are weight matrices
- $b_i \in \mathbb{R}^{n_i}$ are bias vectors
- $\tanh$ is the activation function (applied element-wise)

### 1.2 Why This Matters

To compute $\frac{\partial S}{\partial t}$, we need to differentiate through **all** these compositions. This is where the **chain rule** becomes essential.

---

## 2. The Multivariable Chain Rule

### 2.1 Single Variable Case (Review)

For $f(g(t))$, we have:
$$
\frac{df}{dt} = \frac{df}{dg} \cdot \frac{dg}{dt}
$$

### 2.2 Multivariable Extension

For $f(x_1, x_2, \ldots, x_n)$ where each $x_i = x_i(t)$:

$$
\frac{df}{dt} = \sum_{i=1}^n \frac{\partial f}{\partial x_i} \frac{dx_i}{dt}
$$

**Example**: If $S = f(h_1, h_2, h_3)$ and each $h_i$ depends on $t$:

$$
\frac{dS}{dt} = \frac{\partial S}{\partial h_1}\frac{dh_1}{dt} + \frac{\partial S}{\partial h_2}\frac{dh_2}{dt} + \frac{\partial S}{\partial h_3}\frac{dh_3}{dt}
$$

### 2.3 Matrix Form

For vector-valued functions $\mathbf{h} = f(\mathbf{x})$, the chain rule uses the **Jacobian matrix**:

$$
\frac{d\mathbf{h}}{dt} = J_f \cdot \frac{d\mathbf{x}}{dt}
$$

Where $J_f = \begin{bmatrix} \frac{\partial h_i}{\partial x_j} \end{bmatrix}$ is the Jacobian.

---

## 3. Automatic Differentiation: The Computational Graph

### 3.1 Forward Mode vs. Reverse Mode

**Forward mode**: Compute $\frac{df}{dt}$ by propagating derivatives forward through the graph.

**Reverse mode** (Backpropagation): Start from output $f$ and work backwards.

For neural networks, **reverse mode is exponentially more efficient** because:
- **Forward mode**: $O(n \cdot m)$ operations for $n$ inputs, $m$ outputs
- **Reverse mode**: $O(n + m)$ operations

### 3.2 The Computational Graph

For $S(t) = W_4 \tanh(W_3 \tanh(W_2 \tanh(W_1 t + b_1) + b_2) + b_3) + b_4$:

```
t → [W₁t + b₁] → tanh → [W₂h₁ + b₂] → tanh → [W₃h₂ + b₃] → tanh → [W₄h₃ + b₄] → S
```

Each arrow represents a differentiable operation.

### 3.3 Computing dS/dt via Backpropagation

Let's trace the gradient backwards:

$$
\frac{\partial S}{\partial t} = \frac{\partial S}{\partial h_3} \cdot \frac{\partial h_3}{\partial h_2} \cdot \frac{\partial h_2}{\partial h_1} \cdot \frac{\partial h_1}{\partial t}
$$

**Step-by-step**:

1. $\frac{\partial S}{\partial h_3} = W_4$ (derivative of linear layer)

2. $\frac{\partial h_3}{\partial h_2} = \text{diag}(\text{sech}^2(W_3 h_2 + b_3)) \cdot W_3$ (derivative of $\tanh$)

3. $\frac{\partial h_2}{\partial h_1} = \text{diag}(\text{sech}^2(W_2 h_1 + b_2)) \cdot W_2$

4. $\frac{\partial h_1}{\partial t} = \text{diag}(\text{sech}^2(W_1 t + b_1)) \cdot W_1$

**Final result** (matrix multiplication):
$$
\frac{\partial S}{\partial t} = W_4 \cdot \text{diag}(\text{sech}^2(\cdot)) \cdot W_3 \cdot \text{diag}(\text{sech}^2(\cdot)) \cdot W_2 \cdot \text{diag}(\text{sech}^2(\cdot)) \cdot W_1
$$

This is a **product of matrices** - pure linear algebra!

---

## 4. The Jacobian Matrix in PINNs

### 4.1 Definition

For our network $\mathbf{f}: \mathbb{R} \to \mathbb{R}^2$ (input $t$, output $[S, P]$), the Jacobian is:

$$
J = \begin{bmatrix}
\frac{\partial S}{\partial t} \\
\frac{\partial P}{\partial t}
\end{bmatrix} \in \mathbb{R}^{2 \times 1}
$$

### 4.2 Computing in PyTorch

```python
t = torch.tensor([[0.5]], requires_grad=True)
output = model(t)  # Shape: (1, 2)

S = output[:, 0:1]  # Extract S
P = output[:, 1:2]  # Extract P

# Compute Jacobian entries
dS_dt = torch.autograd.grad(S, t, grad_outputs=torch.ones_like(S), create_graph=True)[0]
dP_dt = torch.autograd.grad(P, t, grad_outputs=torch.ones_like(P), create_graph=True)[0]
```

**What `create_graph=True` does**: Allows us to take **second derivatives** (needed for higher-order PDEs).

### 4.3 The Math Behind `torch.autograd.grad()`

When we call `torch.autograd.grad(S, t)`, PyTorch:

1. Constructs the computational graph from $t$ to $S$
2. Applies the chain rule backwards:
   $$\frac{\partial S}{\partial t} = \sum_{\text{paths } p} \prod_{e \in p} \frac{\partial}{\partial e}$$
3. Accumulates gradients using the **sum rule**:
   $$\frac{\partial}{\partial t}(f + g) = \frac{\partial f}{\partial t} + \frac{\partial g}{\partial t}$$

---

## 5. The Physics Residual: A Functional Analysis Perspective

### 5.1 The ODE as an Operator

The Michaelis-Menten ODE defines an **operator** $\mathcal{L}$:

$$
\mathcal{L}[S] = \frac{dS}{dt} + \frac{V_{max} S}{K_m + S}
$$

For the **exact solution** $S^*(t)$, we have $\mathcal{L}[S^*] = 0$.

### 5.2 Residual Minimization

The PINN approximates $S^*$ with $\hat{S}(t)$. The **residual** measures the error:

$$
\mathcal{R}(t) = \mathcal{L}[\hat{S}](t) = \frac{d\hat{S}}{dt} + \frac{V_{max} \hat{S}}{K_m + \hat{S}}
$$

We minimize the $L^2$ norm:
$$
\|\mathcal{R}\|_2^2 = \int_0^T \mathcal{R}(t)^2 \, dt \approx \frac{1}{M} \sum_{j=1}^M \mathcal{R}(t_j)^2
$$

**Key insight**: This transforms an **infinite-dimensional problem** (finding a function) into a **finite-dimensional optimization** (minimizing a scalar loss).

---

## 6. Gradient Descent in Parameter Space

### 6.1 The Loss Landscape

Our total loss is a function of:
- Network weights $\theta = \{W_1, b_1, W_2, b_2, \ldots\}$ (typically 1000s of parameters)
- Physical parameters $\phi = \{V_{max}, K_m\}$

Total parameter space: $\mathbb{R}^{|\theta| + |\phi|}$ (could be 10,000+ dimensions!)

### 6.2 The Gradient Vector

For parameter $p$, the gradient is:

$$
\nabla_p \mathcal{L} = \frac{\partial \mathcal{L}_{total}}{\partial p}
$$

**Expanded**:
$$
\frac{\partial \mathcal{L}_{total}}{\partial V_{max}} = \lambda_{data} \frac{\partial \mathcal{L}_{data}}{\partial V_{max}} + \lambda_{physics} \frac{\partial \mathcal{L}_{physics}}{\partial V_{max}}
$$

### 6.3 Computing $\frac{\partial \mathcal{L}_{physics}}{\partial V_{max}}$

Recall:
$$
\mathcal{L}_{physics} = \frac{1}{M} \sum_{j=1}^M \left( \frac{d\hat{S}}{dt} + \frac{V_{max} \hat{S}}{K_m + \hat{S}} \right)^2
$$

By the **chain rule**:
$$
\frac{\partial \mathcal{L}_{physics}}{\partial V_{max}} = \frac{2}{M} \sum_{j=1}^M \mathcal{R}_j \cdot \frac{\partial \mathcal{R}_j}{\partial V_{max}}
$$

Where:
$$
\frac{\partial \mathcal{R}_j}{\partial V_{max}} = \frac{\hat{S}_j}{K_m + \hat{S}_j}
$$

**PyTorch computes this automatically** via the computational graph!

### 6.4 Update Rule

Gradient descent:
$$
V_{max}^{(k+1)} = V_{max}^{(k)} - \eta \frac{\partial \mathcal{L}}{\partial V_{max}}
$$

With **Adam optimizer**, we use adaptive learning rates:
$$
V_{max}^{(k+1)} = V_{max}^{(k)} - \eta \frac{\hat{m}_k}{\sqrt{\hat{v}_k} + \epsilon}
$$

Where $\hat{m}_k$ and $\hat{v}_k$ are **exponential moving averages** of gradients.

---

## 7. Linear Algebra Operations in Each Training Step

### 7.1 Forward Pass (Matrix Multiplications)

For a batch of $B$ time points:

```
t          ∈ R^(B×1)
h₁ = W₁t   ∈ R^(B×32)    [Matrix mult: (B×1) @ (1×32) = (B×32)]
a₁ = tanh  ∈ R^(B×32)    [Element-wise]
h₂ = W₂a₁  ∈ R^(B×32)    [Matrix mult: (B×32) @ (32×32) = (B×32)]
...
output     ∈ R^(B×2)
```

**Total operations**: $O(B \cdot d^2)$ where $d$ is hidden dimension.

### 7.2 Backward Pass (Jacobian-Vector Products)

For each parameter $w$, we compute:
$$
\frac{\partial \mathcal{L}}{\partial w} = \left( \frac{\partial \mathcal{L}}{\partial \text{output}} \right)^T \cdot \frac{\partial \text{output}}{\partial w}
$$

This is a **vector-Jacobian product** (VJP), efficiently computed via backprop.

### 7.3 Second-Order Derivatives (for Physics Loss)

To compute $\frac{d\hat{S}}{dt}$, we differentiate the output w.r.t. input:
$$
\frac{\partial \hat{S}}{\partial t} = \sum_i \frac{\partial \hat{S}}{\partial w_i} \frac{\partial w_i}{\partial t}
$$

Then to compute $\frac{\partial \mathcal{L}}{\partial w}$ where $\mathcal{L}$ depends on $\frac{d\hat{S}}{dt}$, we need:
$$
\frac{\partial}{\partial w}\left(\frac{d\hat{S}}{dt}\right) = \frac{\partial^2 \hat{S}}{\partial w \partial t}
$$

This is a **second-order mixed derivative** (Hessian-like structure).

**PyTorch's `create_graph=True`** builds a computational graph for the gradient itself, enabling these higher-order derivatives.

---

## 8. Why This Works: Universal Approximation + Regularization

### 8.1 Universal Approximation Theorem

**Theorem**: A neural network with one hidden layer of sufficient width can approximate any continuous function $f: [a,b] \to \mathbb{R}$ to arbitrary precision.

**Proof sketch**: Linear combinations of sigmoids can approximate any function via Fourier-like expansions.

For our PINN:
$$
\exists \, \theta : \|\mathcal{N}_\theta(t) - S^*(t)\| < \epsilon \quad \forall \epsilon > 0
$$

### 8.2 Physics as Regularization

The physics loss acts as a **regularizer**:
$$
\min_\theta \quad \mathcal{L}_{data}(\theta) + \lambda \mathcal{L}_{physics}(\theta)
$$

This is analogous to **Tikhonov regularization** in inverse problems:
$$
\min_x \quad \|Ax - b\|^2 + \lambda \|x\|^2
$$

**Effect**: Restricts the solution space to functions that satisfy the ODE, improving generalization.

---

## 9. Numerical Example: Tracing One Gradient

Let's trace $\frac{\partial \mathcal{L}}{\partial V_{max}}$ for a single collocation point.

**Given**:
- $t = 5.0$
- $\hat{S}(5) = 0.8$ (network prediction)
- $\frac{d\hat{S}}{dt}|_{t=5} = -0.15$ (autodiff result)
- $V_{max} = 1.2$, $K_m = 0.5$

**Step 1**: Compute residual
$$
\mathcal{R} = -0.15 + \frac{1.2 \times 0.8}{0.5 + 0.8} = -0.15 + 0.738 = 0.588
$$

**Step 2**: Compute $\frac{\partial \mathcal{R}}{\partial V_{max}}$
$$
\frac{\partial}{\partial V_{max}}\left(\frac{V_{max} \hat{S}}{K_m + \hat{S}}\right) = \frac{\hat{S}}{K_m + \hat{S}} = \frac{0.8}{1.3} = 0.615
$$

**Step 3**: Gradient of physics loss
$$
\frac{\partial \mathcal{L}_{physics}}{\partial V_{max}} = 2 \mathcal{R} \cdot \frac{\partial \mathcal{R}}{\partial V_{max}} = 2 \times 0.588 \times 0.615 = 0.723
$$

**Step 4**: Update $V_{max}$
$$
V_{max}^{new} = 1.2 - 0.001 \times 0.723 = 1.199
$$

This brings $V_{max}$ closer to reducing the residual!

---

## 10. Summary: The Mathematical Machinery

### Key Calculus Concepts
1. **Multivariable Chain Rule**: Propagates derivatives through compositions
2. **Partial Derivatives**: Isolates effect of individual parameters
3. **Gradient**: Direction of steepest ascent in loss landscape
4. **Jacobian**: Derivative of vector-valued functions

### Key Linear Algebra Concepts
1. **Matrix Multiplication**: Forward pass through layers
2. **Vector-Jacobian Products**: Efficient backpropagation
3. **Eigenvalues of Hessian**: Determine convergence properties
4. **Functional Spaces**: $L^2$ norms measure function distance

### The PINN Loop (One Iteration)
```
1. Forward pass:      t → [matrix mults] → S(t), P(t)
2. Autodiff:          S(t) → [chain rule] → dS/dt
3. Residual:          R = dS/dt - f(S, V_max, K_m)
4. Loss:              L = ||S - data||² + ||R||²
5. Backward pass:     L → [chain rule] → ∇_θ L, ∇_V_max L, ∇_K_m L
6. Update:            θ ← θ - η∇_θ L
                      V_max ← V_max - η∇_V_max L
```

**All driven by automatic differentiation!**

---

## 11. Further Reading

### For Deeper Math
- **Multivariable Calculus**: Stewart, "Calculus: Early Transcendentals"
- **Linear Algebra**: Strang, "Introduction to Linear Algebra"
- **Optimization**: Boyd & Vandenberghe, "Convex Optimization"
- **Functional Analysis**: Kreyszig, "Introductory Functional Analysis"

### For Neural Networks
- **Automatic Differentiation**: Baydin et al., "Automatic Differentiation in ML: A Survey"
- **Backpropagation**: Nielsen, "Neural Networks and Deep Learning" (online book)
- **PINNs**: Raissi et al., "Physics-Informed Neural Networks" (original paper)

---

**Congratulations!** You now understand the mathematical foundations of PINNs. The key insight is that **automatic differentiation** transforms calculus from hand computations into efficient computer algorithms, enabling us to solve complex inverse problems in science and engineering.
