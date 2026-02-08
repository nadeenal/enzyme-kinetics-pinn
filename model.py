"""
model.py
--------
Physics-Informed Neural Network for Enzyme Kinetics.

This module implements:
1. A neural network to approximate C(t) = [S(t), P(t)]
2. Automatic differentiation for computing dC/dt
3. Physics residual computation based on Michaelis-Menten ODEs
4. Learnable kinetic parameters (V_max, K_m)

Mathematical Foundation:
    Network: N_θ : R → R²
    Output: [S(t), P(t)] = N_θ(t)
    
    Physics residual:
        R_S = dS/dt + V_max * S / (K_m + S)
        R_P = dP/dt - V_max * S / (K_m + S)
"""

import torch
import torch.nn as nn
import numpy as np


class EnzymeKineticsPINN(nn.Module):
    """
    Physics-Informed Neural Network for Michaelis-Menten kinetics.
    
    Architecture:
        Input: time t (scalar)
        Hidden layers: Fully connected with tanh activation
        Output: [S(t), P(t)] (2D vector)
    
    Learnable Parameters:
        - Network weights (for function approximation)
        - V_max, K_m (kinetic constants to be discovered)
    """
    
    def __init__(self, hidden_layers=[32, 32, 32], activation=nn.Tanh()):
        """
        Initialize PINN.
        
        Parameters
        ----------
        hidden_layers : list of int
            Number of neurons in each hidden layer
        activation : nn.Module
            Activation function (default: Tanh for smoothness)
        """
        super(EnzymeKineticsPINN, self).__init__()
        
        # Build network architecture
        layers = []
        input_dim = 1  # time t
        
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(activation)
            input_dim = hidden_dim
        
        # Output layer: [S, P]
        layers.append(nn.Linear(input_dim, 2))
        
        self.network = nn.Sequential(*layers)
        
        # Learnable kinetic parameters (initialized with reasonable guesses)
        # We use log-space to ensure positivity: V_max = exp(log_V_max)
        self.log_V_max = nn.Parameter(torch.tensor(0.0))  # exp(0) = 1.0
        self.log_K_m = nn.Parameter(torch.tensor(-0.69))  # exp(-0.69) ≈ 0.5
        
        # Initialize network weights using Xavier initialization
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Xavier/Glorot initialization for better convergence."""
        for m in self.network.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0.0)
    
    @property
    def V_max(self):
        """Get V_max parameter (always positive via exp transform)."""
        return torch.exp(self.log_V_max)
    
    @property
    def K_m(self):
        """Get K_m parameter (always positive via exp transform)."""
        return torch.exp(self.log_K_m)
    
    def forward(self, t):
        """
        Forward pass: compute [S(t), P(t)].
        
        Parameters
        ----------
        t : torch.Tensor
            Time points, shape (N, 1)
        
        Returns
        -------
        output : torch.Tensor
            Concentrations [S, P], shape (N, 2)
        """
        # Ensure t has correct shape
        if t.dim() == 1:
            t = t.unsqueeze(1)
        
        # Network prediction
        output = self.network(t)
        
        return output
    
    def compute_time_derivatives(self, t):
        """
        Compute dS/dt and dP/dt using automatic differentiation.
        
        This is the KEY operation in PINNs:
        We compute ∂N_θ/∂t via the chain rule through all network layers.
        
        Parameters
        ----------
        t : torch.Tensor
            Time points, shape (N, 1), requires_grad=True
        
        Returns
        -------
        dS_dt : torch.Tensor
            Time derivative of S, shape (N, 1)
        dP_dt : torch.Tensor
            Time derivative of P, shape (N, 1)
        
        Mathematical Details:
        --------------------
        For a network f(t; θ) = f_L ∘ f_{L-1} ∘ ... ∘ f_1(t),
        the derivative is computed via the chain rule:
        
            df/dt = (∂f_L/∂f_{L-1}) · (∂f_{L-1}/∂f_{L-2}) · ... · (∂f_1/∂t)
        
        PyTorch's autograd computes this automatically using reverse-mode AD.
        """
        # Forward pass
        concentrations = self.forward(t)
        S = concentrations[:, 0:1]
        P = concentrations[:, 1:2]
        
        # Compute gradients using autograd
        # grad_outputs=torch.ones_like(S) is the "seed" for backprop
        dS_dt = torch.autograd.grad(
            outputs=S,
            inputs=t,
            grad_outputs=torch.ones_like(S),
            create_graph=True,  # Needed for higher-order derivatives
            retain_graph=True
        )[0]
        
        dP_dt = torch.autograd.grad(
            outputs=P,
            inputs=t,
            grad_outputs=torch.ones_like(P),
            create_graph=True,
            retain_graph=True
        )[0]
        
        return dS_dt, dP_dt
    
    def physics_residual(self, t):
        """
        Compute physics-based residuals (ODE violations).
        
        The residuals measure how much the network violates the ODEs:
            R_S = dS/dt + V_max * S / (K_m + S)  [should be 0]
            R_P = dP/dt - V_max * S / (K_m + S)  [should be 0]
        
        Parameters
        ----------
        t : torch.Tensor
            Collocation points for physics enforcement
        
        Returns
        -------
        residual_S : torch.Tensor
            ODE residual for substrate equation
        residual_P : torch.Tensor
            ODE residual for product equation
        
        Linear Algebra Perspective:
        --------------------------
        This computes the residual vector R(t) ∈ R² for each time t:
            R(t) = [R_S(t), R_P(t)]^T
        
        The PINN training minimizes ||R(t)||² over collocation points.
        """
        # Get current concentrations
        concentrations = self.forward(t)
        S = concentrations[:, 0:1]
        P = concentrations[:, 1:2]
        
        # Get time derivatives via automatic differentiation
        dS_dt, dP_dt = self.compute_time_derivatives(t)
        
        # Michaelis-Menten reaction rate
        # v = V_max * S / (K_m + S)
        reaction_rate = self.V_max * S / (self.K_m + S)
        
        # Compute residuals (ODE RHS - LHS)
        # Substrate: dS/dt = -v  =>  R_S = dS/dt + v
        residual_S = dS_dt + reaction_rate
        
        # Product: dP/dt = v  =>  R_P = dP/dt - v
        residual_P = dP_dt - reaction_rate
        
        return residual_S, residual_P
    
    def get_parameters_dict(self):
        """
        Get current parameter values as dictionary.
        
        Returns
        -------
        params : dict
            Current V_max and K_m values
        """
        return {
            'V_max': self.V_max.item(),
            'K_m': self.K_m.item()
        }


class PINNLoss(nn.Module):
    """
    Combined loss function for PINN training.
    
    Total Loss = λ_data * L_data + λ_physics * L_physics + λ_IC * L_IC
    
    Components:
    -----------
    1. Data Loss: MSE between predictions and measurements
    2. Physics Loss: MSE of ODE residuals at collocation points
    3. Initial Condition Loss: Enforce S(0) = S0, P(0) = 0
    """
    
    def __init__(self, lambda_data=1.0, lambda_physics=1.0, lambda_ic=10.0):
        """
        Initialize loss function.
        
        Parameters
        ----------
        lambda_data : float
            Weight for data fidelity term
        lambda_physics : float
            Weight for physics constraint term
        lambda_ic : float
            Weight for initial condition term
        """
        super(PINNLoss, self).__init__()
        self.lambda_data = lambda_data
        self.lambda_physics = lambda_physics
        self.lambda_ic = lambda_ic
        
        self.mse = nn.MSELoss()
    
    def data_loss(self, predictions, targets):
        """
        Data fidelity loss: ||pred - obs||²
        
        This is standard supervised learning loss.
        """
        S_pred, P_pred = predictions[:, 0], predictions[:, 1]
        S_obs, P_obs = targets[:, 0], targets[:, 1]
        
        loss = self.mse(S_pred, S_obs) + self.mse(P_pred, P_obs)
        return loss
    
    def physics_loss(self, residuals):
        """
        Physics constraint loss: ||R(t)||²
        
        Minimizing this enforces the ODE at collocation points.
        """
        residual_S, residual_P = residuals
        
        # Mean squared residual
        loss = torch.mean(residual_S**2) + torch.mean(residual_P**2)
        return loss
    
    def initial_condition_loss(self, model, t0, S0):
        """
        Initial condition loss: ||C(0) - C₀||²
        
        Parameters
        ----------
        model : EnzymeKineticsPINN
            PINN model
        t0 : torch.Tensor
            Initial time (typically 0)
        S0 : float
            Initial substrate concentration
        """
        t0_tensor = torch.tensor([[t0]], requires_grad=True, dtype=torch.float32)
        
        concentrations = model(t0_tensor)
        S_initial = concentrations[0, 0]
        P_initial = concentrations[0, 1]
        
        loss = (S_initial - S0)**2 + P_initial**2
        return loss
    
    def forward(self, model, t_data, targets, t_physics, S0):
        """
        Compute total loss.
        
        Parameters
        ----------
        model : EnzymeKineticsPINN
            PINN model
        t_data : torch.Tensor
            Time points with measurements
        targets : torch.Tensor
            Observed concentrations [S_obs, P_obs]
        t_physics : torch.Tensor
            Collocation points for physics enforcement
        S0 : float
            Initial substrate concentration
        
        Returns
        -------
        total_loss : torch.Tensor
            Weighted sum of all loss components
        loss_dict : dict
            Individual loss components for logging
        """
        # 1. Data loss
        predictions = model(t_data)
        L_data = self.data_loss(predictions, targets)
        
        # 2. Physics loss
        residuals = model.physics_residual(t_physics)
        L_physics = self.physics_loss(residuals)
        
        # 3. Initial condition loss
        L_ic = self.initial_condition_loss(model, t0=0.0, S0=S0)
        
        # Total weighted loss
        total_loss = (
            self.lambda_data * L_data +
            self.lambda_physics * L_physics +
            self.lambda_ic * L_ic
        )
        
        # Return components for logging
        loss_dict = {
            'total': total_loss.item(),
            'data': L_data.item(),
            'physics': L_physics.item(),
            'ic': L_ic.item()
        }
        
        return total_loss, loss_dict


if __name__ == "__main__":
    # Quick test of the model
    print("="*60)
    print("Testing PINN Model")
    print("="*60)
    
    # Create model
    model = EnzymeKineticsPINN(hidden_layers=[32, 32, 32])
    
    print(f"\nModel architecture:")
    print(model)
    
    print(f"\nInitial parameters:")
    print(f"  V_max = {model.V_max.item():.4f}")
    print(f"  K_m = {model.K_m.item():.4f}")
    
    # Test forward pass
    t_test = torch.linspace(0, 10, 20).unsqueeze(1).requires_grad_(True)
    concentrations = model(t_test)
    
    print(f"\nForward pass test:")
    print(f"  Input shape: {t_test.shape}")
    print(f"  Output shape: {concentrations.shape}")
    
    # Test gradient computation
    dS_dt, dP_dt = model.compute_time_derivatives(t_test)
    print(f"\nAutomatic differentiation test:")
    print(f"  dS/dt shape: {dS_dt.shape}")
    print(f"  dP/dt shape: {dP_dt.shape}")
    
    # Test residual computation
    residual_S, residual_P = model.physics_residual(t_test)
    print(f"\nPhysics residual test:")
    print(f"  R_S mean: {residual_S.mean().item():.6f}")
    print(f"  R_P mean: {residual_P.mean().item():.6f}")
    
    print("\n✓ Model tests passed!")
