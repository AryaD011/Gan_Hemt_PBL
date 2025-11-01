import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

print("Starting optimization task...")

# --- 1. THE MODEL FUNCTION TO BE OPTIMIZED ---
# This is a simplified version of your simulation.
# 'curve_fit' requires the x-data (Vds) as the first argument,
# and all parameters you want to "find" as the next arguments.

def model_to_fit(Vds, P1, ALPHA, LAMBDA):
    """
    This is the model for curve_fit.
    We "know" the fixed values (like T, Vgs, Vth, I_pk)
    but we "pretend" we don't know P1, ALPHA, and LAMBDA.
    """
    
    # --- Fixed Parameters (from our simulation) ---
    # We must use the 25°C values, since we are fitting 25°C data
    T = 25.0
    Vgs = -2.0
    
    # Calculate 25C-specific values
    T_kelvin = T + 273.15
    T_ref_kelvin = 25.0 + 273.15
    mu_exp = 1.5
    mobility_factor = (T_kelvin / T_ref_kelvin) ** -mu_exp
    I_pk = 0.9 * mobility_factor
    Vth = -3.5 + (-0.0015 * (T_kelvin - T_ref_kelvin))
    
    # Other fixed parameters from the model
    P2 = 0.05
    P3 = 1.8

    # --- Angelov Equations (using the parameters to be found) ---
    Vgs_eff = Vgs - (Vth + P2 * Vds)
    
    # P1 is an argument we are "finding"
    Psi = P1 * Vgs_eff + P3 * (Vgs_eff ** 2)
    
    # ALPHA and LAMBDA are arguments we are "finding"
    Ids = I_pk * (1 + np.tanh(Psi)) * (1 + LAMBDA * Vds) * np.tanh(ALPHA * Vds)
    
    return Ids

# --- 2. LOAD YOUR "EXPERIMENTAL" DATA ---
try:
    data = pd.read_csv('gan_hemt_id_vds_data.csv')
except FileNotFoundError:
    print("ERROR: 'gan_hemt_id_vds_data.csv' not found.")
    print("Please run the 'generate_data.py' script first!")
    exit()

# Extract the X and Y data for our fit
# We will use the 25°C data as our "ground truth"
Vds_data = data['Vds (V)']
Ids_data_25C = data['Ids_T25C (A/mm)']

print("Successfully loaded 'gan_hemt_id_vds_data.csv'.")

# --- 3. RUN THE OPTIMIZATION (CURVE FITTING) ---

# Provide initial guesses for the parameters [P1, ALPHA, LAMBDA]
# This is where your "optimization" skill comes in!
initial_guesses = [2.0, 2.5, 0.01] 

print(f"Original parameters (our secret): P1=2.5, ALPHA=3.0, LAMBDA=0.04")
print(f"Our initial guess: P1={initial_guesses[0]}, ALPHA={initial_guesses[1]}, LAMBDA={initial_guesses[2]}")

# Run curve_fit
# It finds the optimal parameters to make model_to_fit(Vds_data, *popt)
# as close as possible to Ids_data_25C.
popt, pcov = curve_fit(model_to_fit, Vds_data, Ids_data_25C, p0=initial_guesses)

# 'popt' (optimal parameters) contains our results
optimized_P1 = popt[0]
optimized_ALPHA = popt[1]
optimized_LAMBDA = popt[2]

print("\n--- OPTIMIZATION COMPLETE ---")
print(f"Found P1:     {optimized_P1:.4f}")
print(f"Found ALPHA:  {optimized_ALPHA:.4f}")
print(f"Found LAMBDA: {optimized_LAMBDA:.4f}")

# --- 4. PLOT THE RESULTS ---
print("\nPlotting results for comparison...")

# Generate the "fitted" curve using the parameters we just found
Ids_fitted = model_to_fit(Vds_data, optimized_P1, optimized_ALPHA, optimized_LAMBDA)

plt.figure(figsize=(10, 7))
# Plot the original data as scatter points
plt.plot(Vds_data, Ids_data_25C, 'bo', label='"Real" Data (from CSV)')
# Plot the optimized model as a solid line
plt.plot(Vds_data, Ids_fitted, 'r-', label='Optimized Model Fit', linewidth=2)

plt.title('Optimization Result: Model Fit vs. Real Data (T=25°C)')
plt.xlabel('$V_{ds}$ (Volts)')
plt.ylabel('$I_d$ (A/mm)')
plt.legend()
plt.grid(True)
plt.show()

print("Script finished.")