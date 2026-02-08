# Quick Start Guide for Students

## 🎯 What You'll Learn

By completing this project, you'll understand:

1. **How neural networks are just function approximators** (universal approximation theorem)
2. **How automatic differentiation works** (the math behind PyTorch)
3. **How to solve differential equations with ML** (PINNs vs. traditional methods)
4. **How to discover physical parameters from data** (inverse problems)
5. **Why physics constraints matter** (regularization and extrapolation)

---

## 📋 Prerequisites

### Math Knowledge Needed
- ✅ Calculus I & II (derivatives, chain rule, integration)
- ✅ Linear Algebra (matrices, matrix multiplication)
- ✅ Differential Equations (basic ODEs)
- 🟡 Multivariable Calculus (helpful but not required)

### Programming Skills
- ✅ Basic Python (functions, loops, arrays)
- 🟡 NumPy (helpful but you'll learn)
- 🟡 PyTorch (we'll teach you)

---

## 🚀 Step-by-Step Workflow

### Step 0: Environment Setup

```bash
# Create a virtual environment (recommended)
python -m venv pinn_env
source pinn_env/bin/activate  # On Windows: pinn_env\Scripts\activate

# Install packages
cd enzyme_kinetics_pinn
pip install -r requirements.txt
```

**Troubleshooting**:
- If PyTorch installation fails, visit https://pytorch.org for platform-specific instructions
- On M1/M2 Macs, use: `pip install torch torchvision`

---

### Step 1: Understand the Theory (30 minutes)

**Read** `docs/theory.md` to understand:
- What is enzyme kinetics?
- What is the Michaelis-Menten equation?
- What is a Physics-Informed Neural Network?
- What is the inverse problem we're solving?

**Key equation to remember**:
$$
\frac{dS}{dt} = -\frac{V_{max} S}{K_m + S}
$$

**Question to answer**: "Why can't we just use a black-box neural network without physics?"

---

### Step 2: Generate Synthetic Data (5 minutes)

```bash
cd src
python data_gen.py
```

**What this does**:
1. Solves the Michaelis-Menten ODE numerically (using SciPy's `solve_ivp`)
2. Adds 5% Gaussian noise to simulate measurement error
3. Saves data to `data/enzyme_kinetics_data.npz`
4. Creates visualization at `data/synthetic_data.png`

**Look at the plot!** You should see:
- Substrate concentration **decreasing** over time
- Product concentration **increasing** over time
- Noise around the true curves (this is what real experiments look like)

**Exercise**: Change `noise_level=0.05` to `noise_level=0.2` and re-run. How does the plot change?

---

### Step 3: Explore the PINN Model (20 minutes)

**Open** `src/model.py` and find these key sections:

#### 3.1 Network Architecture (line ~50)
```python
def __init__(self, hidden_layers=[32, 32, 32]):
```
This creates a 3-layer network: `Input(1) → Hidden(32) → Hidden(32) → Hidden(32) → Output(2)`

**Mathematical view**:
$$
S(t) = W_4 \tanh(W_3 \tanh(W_2 \tanh(W_1 t + b_1) + b_2) + b_3) + b_4
$$

**Exercise**: Draw this as a computational graph on paper.

#### 3.2 Automatic Differentiation (line ~100)
```python
def compute_time_derivatives(self, t):
    dS_dt = torch.autograd.grad(S, t, ...)
```

**This is the magic!** PyTorch automatically computes $\frac{\partial S}{\partial t}$ using the chain rule.

**Exercise**: On paper, compute $\frac{d}{dt}\tanh(2t + 1)$ using the chain rule. Then see how PyTorch does it automatically.

#### 3.3 Physics Residual (line ~140)
```python
def physics_residual(self, t):
    residual_S = dS_dt + self.V_max * S / (self.K_m + S)
```

**Explanation**: If $S(t)$ perfectly satisfies the ODE, then:
$$
\frac{dS}{dt} + \frac{V_{max} S}{K_m + S} = 0
$$

The residual measures how much we **violate** this equation.

**Test the model**:
```bash
python model.py
```
You should see output confirming the model works!

---

### Step 4: Train the PINN (10-15 minutes)

```bash
python train.py
```

**What you'll see** (every 500 epochs):
```
Epoch   500 | Loss: 0.023456 | V_max: 0.9823 (1.77% err) | K_m: 0.4912 (1.76% err)
Epoch  1000 | Loss: 0.012345 | V_max: 0.9956 (0.44% err) | K_m: 0.4987 (0.26% err)
...
```

**Watch**:
- Loss decreasing (model getting better)
- V_max approaching 1.0 (true value)
- K_m approaching 0.5 (true value)

**Training time**: ~2-3 minutes on CPU, ~30 seconds on GPU

**After training**, check `results/pinn_results.png` for:
1. **Top left**: Substrate prediction (should match noisy data well)
2. **Top middle**: Product prediction
3. **Top right**: Loss curves (should decrease smoothly)
4. **Bottom left**: V_max convergence (should approach horizontal line)
5. **Bottom middle**: K_m convergence
6. **Bottom right**: Physics residuals (should be near zero)

---

### Step 5: Deep Dive into Mathematics (1-2 hours)

**Read** `docs/MATHEMATICAL_WALKTHROUGH.md` to understand:

#### 5.1 The Chain Rule in Action
How does PyTorch compute $\frac{\partial S}{\partial t}$ through multiple layers?

**Answer**: By recursively applying:
$$
\frac{df}{dt} = \frac{df}{dg} \cdot \frac{dg}{dt}
$$

#### 5.2 The Jacobian Matrix
For multi-output networks, derivatives form a matrix:
$$
J = \begin{bmatrix}
\frac{\partial S}{\partial t} \\
\frac{\partial P}{\partial t}
\end{bmatrix}
$$

#### 5.3 Gradient Descent Geometry
Parameters live in high-dimensional space $\mathbb{R}^n$. We're navigating a **loss landscape** to find the minimum.

**Visualization**: The loss surface is like a mountain range, and we're using the gradient to walk downhill.

---

## 🧪 Experiments to Try

### Experiment 1: More Noise
In `data_gen.py`, change:
```python
noise_level=0.05  →  noise_level=0.15
```
**Question**: How does parameter discovery accuracy change?

### Experiment 2: Fewer Data Points
Change:
```python
n_samples=50  →  n_samples=10
```
**Question**: Can the PINN still learn with sparse data? Why might this work?

### Experiment 3: Different True Parameters
Change:
```python
V_max_true=1.0  →  V_max_true=2.5
K_m_true=0.5    →  K_m_true=1.2
```
**Question**: Does the PINN still converge? Check the final errors.

### Experiment 4: Network Architecture
In `train.py`, change:
```python
hidden_layers=[32, 32, 32]  →  hidden_layers=[64, 64]
```
**Question**: Deeper vs. wider networks - which learns faster?

### Experiment 5: Loss Weights
In `train.py`, change:
```python
lambda_physics=0.1  →  lambda_physics=1.0
```
**Question**: How does increasing physics constraint affect:
- Convergence speed?
- Final parameter accuracy?
- Ability to extrapolate beyond training data?

### Experiment 6: Different Optimizer
Try replacing Adam with SGD:
```python
optimizer = optim.SGD(model.parameters(), lr=0.01)
```
**Question**: How does convergence differ? Why is Adam better for this problem?

---

## 🎓 Learning Checkpoints

### After Step 2 (Data Generation), you should be able to:
- [ ] Explain what the Michaelis-Menten equation describes
- [ ] Identify what makes data "noisy"
- [ ] Understand why we need synthetic data for testing

### After Step 3 (Model Exploration), you should be able to:
- [ ] Draw a computational graph for a simple neural network
- [ ] Explain what `torch.autograd.grad()` does
- [ ] Write out the residual equation for substrate

### After Step 4 (Training), you should be able to:
- [ ] Interpret training loss curves
- [ ] Recognize parameter convergence
- [ ] Explain the difference between data loss and physics loss

### After Step 5 (Math Deep Dive), you should be able to:
- [ ] Apply the chain rule to multi-layer compositions
- [ ] Compute a simple Jacobian matrix by hand
- [ ] Explain why automatic differentiation is efficient

---

## 🐛 Common Issues & Solutions

### Issue 1: "No module named 'torch'"
**Solution**: Install PyTorch:
```bash
pip install torch
```

### Issue 2: "CUDA out of memory"
**Solution**: Your GPU ran out of memory. Use CPU instead:
```python
device = 'cpu'  # Change this in train.py
```

### Issue 3: Training loss explodes (NaN)
**Solution**: Reduce learning rate:
```python
learning_rate=1e-3  →  learning_rate=1e-4
```

### Issue 4: Parameters don't converge to true values
**Solutions to try**:
1. Train longer (increase `n_epochs`)
2. Increase physics loss weight (`lambda_physics`)
3. Add more collocation points (`n_collocation`)
4. Check data quality (plot the noisy data)

### Issue 5: Physics residuals stay large
**Solution**: This means the network isn't satisfying the ODE well. Try:
```python
lambda_physics=0.1  →  lambda_physics=1.0  # Enforce physics more strongly
```

---

## 📚 Next Steps: Advanced Topics

Once you've mastered this project, try:

### 1. More Complex Kinetics
Implement **competitive inhibition**:
$$
\frac{dS}{dt} = -\frac{V_{max} S}{K_m(1 + I/K_i) + S}
$$
Add inhibitor concentration $I$ as a third parameter to discover.

### 2. Multiple Reactions
Create a reaction network:
$$
S \rightarrow I \rightarrow P
$$
(substrate → intermediate → product)

### 3. Spatial Diffusion
Extend to 1D diffusion-reaction:
$$
\frac{\partial S}{\partial t} = D\frac{\partial^2 S}{\partial x^2} - \frac{V_{max} S}{K_m + S}
$$

### 4. Uncertainty Quantification
Implement **Bayesian PINNs** to get error bars on discovered parameters.

### 5. Real Experimental Data
Apply your PINN to actual lab measurements! Check repositories like:
- BRENDA enzyme database
- MetaCyc metabolic pathways

---

## 📖 Recommended Reading Path

### Week 1: Foundations
1. Review calculus chain rule (Khan Academy: Multivariable Calculus)
2. Learn NumPy basics (NumPy quickstart tutorial)
3. Read `docs/theory.md` sections 1-3

### Week 2: Neural Networks
1. Watch 3Blue1Brown's "Neural Networks" series on YouTube
2. PyTorch tutorial: "60 Minute Blitz"
3. Read `docs/theory.md` sections 4-6

### Week 3: PINNs
1. Read the original PINN paper (Raissi et al., 2019)
2. Complete this project end-to-end
3. Read `docs/MATHEMATICAL_WALKTHROUGH.md`

### Week 4: Extensions
1. Implement one of the advanced topics above
2. Write a short report comparing PINN vs. traditional curve fitting
3. Present your findings!

---

## 🏆 Success Criteria

You've successfully mastered this project when you can:

1. ✅ **Explain to a friend** how automatic differentiation works
2. ✅ **Modify the code** to solve a different ODE (e.g., exponential decay)
3. ✅ **Debug issues** when training doesn't converge
4. ✅ **Interpret results** and know when the model is overfitting
5. ✅ **Connect the math** between your calculus class and the code

---

## 💡 Final Tips

1. **Don't skip the theory!** The math makes the code make sense.
2. **Experiment fearlessly.** Breaking things teaches you how they work.
3. **Visualize everything.** Plot before and after each step.
4. **Ask "why?"** Why this loss function? Why this architecture?
5. **Compare methods.** How does PINN differ from curve fitting?

**Remember**: This project isn't just about writing code - it's about understanding how modern ML techniques can incorporate domain knowledge (physics) to solve scientific problems more effectively than either pure ML or pure numerical methods alone.

---

## 📞 Getting Help

If stuck:
1. Check the `# Comments` in the code
2. Re-read the relevant section in `docs/theory.md`
3. Try the corresponding exercise in `docs/MATHEMATICAL_WALKTHROUGH.md`
4. Debug step-by-step using `print()` statements
5. Compare your output plots with expected results

**Good luck, and enjoy building your digital twin!** 🚀🧬
