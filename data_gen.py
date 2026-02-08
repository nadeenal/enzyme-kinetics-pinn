"""
data_gen.py
-----------
Generate synthetic noisy enzyme kinetics data using Michaelis-Menten ODEs.

This script:
1. Solves the MM ODE system numerically using SciPy
2. Adds realistic Gaussian noise to simulate experimental error
3. Saves data for PINN training

Mathematical Model:
    dS/dt = -V_max * S / (K_m + S)
    dP/dt = V_max * S / (K_m + S)
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import os


class EnzymeKineticsSimulator:
    """
    Simulates enzyme kinetics using the Michaelis-Menten model.
    
    Parameters
    ----------
    V_max : float
        Maximum reaction velocity (concentration/time)
    K_m : float
        Michaelis constant (concentration)
    """
    
    def __init__(self, V_max=1.0, K_m=0.5):
        self.V_max = V_max
        self.K_m = K_m
        
    def michaelis_menten_ode(self, t, y):
        """
        Michaelis-Menten ODE system.
        
        Parameters
        ----------
        t : float
            Time point
        y : array_like
            State vector [S, P]
            
        Returns
        -------
        dydt : array_like
            Time derivatives [dS/dt, dP/dt]
        """
        S, P = y
        
        # Reaction rate (Michaelis-Menten equation)
        v = self.V_max * S / (self.K_m + S)
        
        dS_dt = -v
        dP_dt = v
        
        return [dS_dt, dP_dt]
    
    def simulate(self, S0, t_span, t_eval):
        """
        Solve the ODE system numerically.
        
        Parameters
        ----------
        S0 : float
            Initial substrate concentration
        t_span : tuple
            Time interval (t_start, t_end)
        t_eval : array_like
            Time points for evaluation
            
        Returns
        -------
        solution : OdeResult
            SciPy solution object
        """
        # Initial conditions: [S(0), P(0)]
        y0 = [S0, 0.0]
        
        # Solve using Runge-Kutta method (RK45)
        solution = solve_ivp(
            fun=self.michaelis_menten_ode,
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method='RK45',
            rtol=1e-8,
            atol=1e-10
        )
        
        return solution


def add_noise(data, noise_level=0.05):
    """
    Add Gaussian noise to simulate experimental measurement error.
    
    Parameters
    ----------
    data : array_like
        Clean data
    noise_level : float
        Standard deviation as fraction of mean
        
    Returns
    -------
    noisy_data : array_like
        Data with added noise
    """
    noise = np.random.normal(0, noise_level * np.mean(data), size=data.shape)
    noisy_data = data + noise
    
    # Ensure non-negative concentrations
    noisy_data = np.maximum(noisy_data, 0.0)
    
    return noisy_data


def generate_training_data(
    V_max_true=1.0,
    K_m_true=0.5,
    S0=2.0,
    t_end=10.0,
    n_samples=50,
    noise_level=0.05,
    save_dir='data'
):
    """
    Generate complete training dataset.
    
    Parameters
    ----------
    V_max_true : float
        True V_max value
    K_m_true : float
        True K_m value
    S0 : float
        Initial substrate concentration
    t_end : float
        Final time
    n_samples : int
        Number of measurement points
    noise_level : float
        Noise level (std as fraction of mean)
    save_dir : str
        Directory to save data
        
    Returns
    -------
    data : dict
        Dictionary containing all generated data
    """
    # Initialize simulator with true parameters
    simulator = EnzymeKineticsSimulator(V_max=V_max_true, K_m=K_m_true)
    
    # Time points
    t_eval = np.linspace(0, t_end, n_samples)
    
    # Solve ODE
    solution = simulator.simulate(S0=S0, t_span=(0, t_end), t_eval=t_eval)
    
    # Extract clean data
    t_data = solution.t
    S_clean = solution.y[0]
    P_clean = solution.y[1]
    
    # Add noise to simulate experimental measurements
    S_noisy = add_noise(S_clean, noise_level)
    P_noisy = add_noise(P_clean, noise_level)
    
    # Package data
    data = {
        't': t_data,
        'S_clean': S_clean,
        'P_clean': P_clean,
        'S_noisy': S_noisy,
        'P_noisy': P_noisy,
        'V_max_true': V_max_true,
        'K_m_true': K_m_true,
        'S0': S0
    }
    
    # Save data
    os.makedirs(save_dir, exist_ok=True)
    np.savez(
        os.path.join(save_dir, 'enzyme_kinetics_data.npz'),
        **data
    )
    
    print(f"✓ Data generated and saved to {save_dir}/enzyme_kinetics_data.npz")
    print(f"  True parameters: V_max = {V_max_true}, K_m = {K_m_true}")
    print(f"  Number of samples: {n_samples}")
    print(f"  Noise level: {noise_level * 100}%")
    
    return data


def plot_data(data, save_dir='data'):
    """
    Visualize generated data.
    
    Parameters
    ----------
    data : dict
        Data dictionary
    save_dir : str
        Directory to save plots
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Substrate plot
    axes[0].plot(data['t'], data['S_clean'], 'b-', label='True S(t)', linewidth=2)
    axes[0].scatter(data['t'], data['S_noisy'], c='blue', s=30, 
                    alpha=0.6, label='Noisy measurements')
    axes[0].set_xlabel('Time', fontsize=12)
    axes[0].set_ylabel('Substrate Concentration [S]', fontsize=12)
    axes[0].set_title('Substrate Depletion', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Product plot
    axes[1].plot(data['t'], data['P_clean'], 'r-', label='True P(t)', linewidth=2)
    axes[1].scatter(data['t'], data['P_noisy'], c='red', s=30, 
                    alpha=0.6, label='Noisy measurements')
    axes[1].set_xlabel('Time', fontsize=12)
    axes[1].set_ylabel('Product Concentration [P]', fontsize=12)
    axes[1].set_title('Product Formation', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plot_path = os.path.join(save_dir, 'synthetic_data.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"✓ Plot saved to {plot_path}")
    
    plt.show()


if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Ground truth parameters
    V_MAX_TRUE = 1.0
    K_M_TRUE = 0.5
    S0 = 2.0
    
    # Generate data
    data = generate_training_data(
        V_max_true=V_MAX_TRUE,
        K_m_true=K_M_TRUE,
        S0=S0,
        t_end=10.0,
        n_samples=50,
        noise_level=0.05,  # 5% noise
        save_dir='data'
    )
    
    # Visualize
    plot_data(data, save_dir='data')
    
    print("\n" + "="*60)
    print("DATA GENERATION COMPLETE")
    print("="*60)
    print("\nNext steps:")
    print("1. Check data/synthetic_data.png for visualization")
    print("2. Run train.py to train the PINN and discover parameters")
