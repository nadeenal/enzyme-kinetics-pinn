"""
train.py
--------
Training loop for PINN-based parameter discovery in enzyme kinetics.

This script:
1. Loads noisy synthetic data
2. Trains the PINN to simultaneously:
   - Fit the data (minimize data loss)
   - Satisfy the ODE (minimize physics loss)
   - Discover kinetic parameters V_max and K_m
3. Visualizes results and parameter convergence

Optimization Strategy:
    - Joint optimization over network weights θ and parameters {V_max, K_m}
    - Adam optimizer with learning rate scheduling
    - Early stopping based on validation loss
"""

import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent))

from model import EnzymeKineticsPINN, PINNLoss


class PINNTrainer:
    """
    Trainer class for enzyme kinetics PINN.
    
    Handles:
    - Data loading and preprocessing
    - Training loop with logging
    - Visualization of results
    - Parameter discovery tracking
    """
    
    def __init__(
        self,
        model,
        loss_fn,
        learning_rate=1e-3,
        n_collocation=100,
        device='cpu'
    ):
        """
        Initialize trainer.
        
        Parameters
        ----------
        model : EnzymeKineticsPINN
            PINN model
        loss_fn : PINNLoss
            Combined loss function
        learning_rate : float
            Initial learning rate for Adam
        n_collocation : int
            Number of collocation points for physics loss
        device : str
            Device for training ('cpu' or 'cuda')
        """
        self.model = model.to(device)
        self.loss_fn = loss_fn
        self.device = device
        self.n_collocation = n_collocation
        
        # Optimizer for both network weights AND physical parameters
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # Learning rate scheduler (reduce on plateau)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=500,
            verbose=True
        )
        
        # Training history
        self.history = {
            'loss': [],
            'data_loss': [],
            'physics_loss': [],
            'ic_loss': [],
            'V_max': [],
            'K_m': []
        }
    
    def prepare_data(self, data_path):
        """
        Load and prepare training data.
        
        Parameters
        ----------
        data_path : str
            Path to .npz data file
        
        Returns
        -------
        data_dict : dict
            Prepared tensors for training
        """
        # Load data
        data = np.load(data_path)
        
        # Extract data
        t = data['t']
        S_noisy = data['S_noisy']
        P_noisy = data['P_noisy']
        S0 = float(data['S0'])
        
        # Store true parameters for comparison
        self.V_max_true = float(data['V_max_true'])
        self.K_m_true = float(data['K_m_true'])
        
        # Convert to tensors
        t_data = torch.tensor(t, dtype=torch.float32).unsqueeze(1)
        targets = torch.stack([
            torch.tensor(S_noisy, dtype=torch.float32),
            torch.tensor(P_noisy, dtype=torch.float32)
        ], dim=1)
        
        # Generate collocation points for physics loss
        # These are uniformly distributed over the time domain
        t_min, t_max = t.min(), t.max()
        t_physics = torch.linspace(
            t_min, t_max, self.n_collocation
        ).unsqueeze(1).requires_grad_(True)
        
        data_dict = {
            't_data': t_data.to(self.device),
            'targets': targets.to(self.device),
            't_physics': t_physics.to(self.device),
            'S0': S0,
            't_numpy': t,
            'S_clean': data['S_clean'],
            'P_clean': data['P_clean']
        }
        
        print(f"✓ Data loaded from {data_path}")
        print(f"  Training samples: {len(t)}")
        print(f"  Collocation points: {self.n_collocation}")
        print(f"  True parameters: V_max={self.V_max_true:.4f}, K_m={self.K_m_true:.4f}")
        
        return data_dict
    
    def train_epoch(self, data_dict):
        """
        Perform one training epoch.
        
        Parameters
        ----------
        data_dict : dict
            Training data
        
        Returns
        -------
        loss_dict : dict
            Loss components for this epoch
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        # Compute loss
        total_loss, loss_dict = self.loss_fn(
            model=self.model,
            t_data=data_dict['t_data'],
            targets=data_dict['targets'],
            t_physics=data_dict['t_physics'],
            S0=data_dict['S0']
        )
        
        # Backpropagation
        total_loss.backward()
        
        # Update parameters (both network weights AND V_max, K_m!)
        self.optimizer.step()
        
        return loss_dict
    
    def train(self, data_dict, n_epochs=5000, print_every=500):
        """
        Main training loop.
        
        Parameters
        ----------
        data_dict : dict
            Training data
        n_epochs : int
            Number of training epochs
        print_every : int
            Print frequency
        """
        print("\n" + "="*60)
        print("TRAINING STARTED")
        print("="*60)
        
        for epoch in range(n_epochs):
            # Train one epoch
            loss_dict = self.train_epoch(data_dict)
            
            # Get current parameters
            params = self.model.get_parameters_dict()
            
            # Log history
            self.history['loss'].append(loss_dict['total'])
            self.history['data_loss'].append(loss_dict['data'])
            self.history['physics_loss'].append(loss_dict['physics'])
            self.history['ic_loss'].append(loss_dict['ic'])
            self.history['V_max'].append(params['V_max'])
            self.history['K_m'].append(params['K_m'])
            
            # Update learning rate
            self.scheduler.step(loss_dict['total'])
            
            # Print progress
            if (epoch + 1) % print_every == 0:
                V_max_err = abs(params['V_max'] - self.V_max_true) / self.V_max_true * 100
                K_m_err = abs(params['K_m'] - self.K_m_true) / self.K_m_true * 100
                
                print(f"Epoch {epoch+1:5d} | "
                      f"Loss: {loss_dict['total']:.6f} | "
                      f"V_max: {params['V_max']:.4f} ({V_max_err:.2f}% err) | "
                      f"K_m: {params['K_m']:.4f} ({K_m_err:.2f}% err)")
        
        print("\n" + "="*60)
        print("TRAINING COMPLETE")
        print("="*60)
        
        # Final results
        final_params = self.model.get_parameters_dict()
        print(f"\nDiscovered Parameters:")
        print(f"  V_max = {final_params['V_max']:.6f} (true: {self.V_max_true:.6f})")
        print(f"  K_m   = {final_params['K_m']:.6f} (true: {self.K_m_true:.6f})")
        
        V_max_err = abs(final_params['V_max'] - self.V_max_true) / self.V_max_true * 100
        K_m_err = abs(final_params['K_m'] - self.K_m_true) / self.K_m_true * 100
        
        print(f"\nRelative Errors:")
        print(f"  V_max: {V_max_err:.2f}%")
        print(f"  K_m:   {K_m_err:.2f}%")
    
    def plot_results(self, data_dict, save_dir='results'):
        """
        Visualize training results.
        
        Creates four subplots:
        1. Predicted vs true concentrations
        2. Training loss curves
        3. Parameter convergence
        4. Physics residuals
        """
        Path(save_dir).mkdir(exist_ok=True)
        
        self.model.eval()
        
        # Generate fine-grained predictions
        t_test = torch.linspace(
            data_dict['t_numpy'].min(),
            data_dict['t_numpy'].max(),
            200
        ).unsqueeze(1).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(t_test).cpu().numpy()
        
        t_test_np = t_test.cpu().numpy().flatten()
        S_pred = predictions[:, 0]
        P_pred = predictions[:, 1]
        
        # Create figure
        fig = plt.figure(figsize=(16, 10))
        
        # ============ Subplot 1: Concentrations ============
        ax1 = plt.subplot(2, 3, 1)
        ax1.plot(data_dict['t_numpy'], data_dict['S_clean'], 'b-', 
                 label='True S(t)', linewidth=2)
        ax1.scatter(data_dict['t_numpy'], data_dict['targets'][:, 0].cpu(), 
                    c='blue', s=30, alpha=0.6, label='Noisy data')
        ax1.plot(t_test_np, S_pred, 'b--', label='PINN prediction', linewidth=2)
        ax1.set_xlabel('Time', fontsize=12)
        ax1.set_ylabel('Substrate [S]', fontsize=12)
        ax1.set_title('Substrate Concentration', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2 = plt.subplot(2, 3, 2)
        ax2.plot(data_dict['t_numpy'], data_dict['P_clean'], 'r-', 
                 label='True P(t)', linewidth=2)
        ax2.scatter(data_dict['t_numpy'], data_dict['targets'][:, 1].cpu(), 
                    c='red', s=30, alpha=0.6, label='Noisy data')
        ax2.plot(t_test_np, P_pred, 'r--', label='PINN prediction', linewidth=2)
        ax2.set_xlabel('Time', fontsize=12)
        ax2.set_ylabel('Product [P]', fontsize=12)
        ax2.set_title('Product Concentration', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # ============ Subplot 2: Loss Curves ============
        ax3 = plt.subplot(2, 3, 3)
        ax3.semilogy(self.history['loss'], 'k-', label='Total Loss', linewidth=2)
        ax3.semilogy(self.history['data_loss'], 'b-', label='Data Loss', alpha=0.7)
        ax3.semilogy(self.history['physics_loss'], 'r-', label='Physics Loss', alpha=0.7)
        ax3.semilogy(self.history['ic_loss'], 'g-', label='IC Loss', alpha=0.7)
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.set_ylabel('Loss (log scale)', fontsize=12)
        ax3.set_title('Training Loss Decomposition', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # ============ Subplot 3: Parameter Convergence ============
        ax4 = plt.subplot(2, 3, 4)
        ax4.plot(self.history['V_max'], 'b-', label='Learned $V_{max}$', linewidth=2)
        ax4.axhline(self.V_max_true, color='b', linestyle='--', 
                    label='True $V_{max}$', linewidth=2)
        ax4.set_xlabel('Epoch', fontsize=12)
        ax4.set_ylabel('$V_{max}$', fontsize=12)
        ax4.set_title('$V_{max}$ Discovery', fontsize=14, fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        ax5 = plt.subplot(2, 3, 5)
        ax5.plot(self.history['K_m'], 'r-', label='Learned $K_m$', linewidth=2)
        ax5.axhline(self.K_m_true, color='r', linestyle='--', 
                    label='True $K_m$', linewidth=2)
        ax5.set_xlabel('Epoch', fontsize=12)
        ax5.set_ylabel('$K_m$', fontsize=12)
        ax5.set_title('$K_m$ Discovery', fontsize=14, fontweight='bold')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # ============ Subplot 4: Physics Residuals ============
        ax6 = plt.subplot(2, 3, 6)
        
        t_physics = torch.linspace(
            data_dict['t_numpy'].min(),
            data_dict['t_numpy'].max(),
            100
        ).unsqueeze(1).requires_grad_(True).to(self.device)
        
        with torch.no_grad():
            residual_S, residual_P = self.model.physics_residual(t_physics)
        
        t_phys_np = t_physics.detach().cpu().numpy().flatten()
        res_S_np = residual_S.detach().cpu().numpy().flatten()
        res_P_np = residual_P.detach().cpu().numpy().flatten()
        
        ax6.plot(t_phys_np, res_S_np, 'b-', label='$R_S$ (Substrate)', linewidth=2)
        ax6.plot(t_phys_np, res_P_np, 'r-', label='$R_P$ (Product)', linewidth=2)
        ax6.axhline(0, color='k', linestyle='--', alpha=0.5)
        ax6.set_xlabel('Time', fontsize=12)
        ax6.set_ylabel('Residual', fontsize=12)
        ax6.set_title('Physics Residuals (ODE Violations)', fontsize=14, fontweight='bold')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plot_path = Path(save_dir) / 'pinn_results.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"✓ Results saved to {plot_path}")
        
        plt.show()


def main():
    """Main execution function."""
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Device configuration
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Initialize model
    model = EnzymeKineticsPINN(
        hidden_layers=[32, 32, 32],
        activation=torch.nn.Tanh()
    )
    
    # Initialize loss function
    loss_fn = PINNLoss(
        lambda_data=1.0,      # Weight for data fidelity
        lambda_physics=0.1,   # Weight for physics constraints
        lambda_ic=10.0        # Weight for initial conditions
    )
    
    # Initialize trainer
    trainer = PINNTrainer(
        model=model,
        loss_fn=loss_fn,
        learning_rate=1e-3,
        n_collocation=100,
        device=device
    )
    
    # Load data
    data_path = Path(__file__).parent.parent / 'data' / 'enzyme_kinetics_data.npz'
    data_dict = trainer.prepare_data(str(data_path))
    
    # Train
    trainer.train(
        data_dict=data_dict,
        n_epochs=5000,
        print_every=500
    )
    
    # Visualize results
    results_dir = Path(__file__).parent.parent / 'results'
    trainer.plot_results(data_dict, save_dir=str(results_dir))
    
    # Save trained model
    model_path = results_dir / 'pinn_model.pt'
    torch.save(model.state_dict(), model_path)
    print(f"✓ Model saved to {model_path}")


if __name__ == "__main__":
    main()
