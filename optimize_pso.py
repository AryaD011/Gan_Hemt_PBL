import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyswarm import pso # This is the ML algorithm
import os

print("Starting Particle Swarm Optimization (PSO)...")

# --- 1. DEFINE THE MODEL TO BE OPTIMIZED ---
# This is the *exact* function the PSO will be "tuning".
# It must match your data generation script.

# The first argument 'params' is a list of all the parameters 
# the PSO will try to guess.
def simulate_hemt(params, Vgs, Vds):
    
    # --- A. Unpack the parameters ---
    # The PSO will pass a list like [p1_guess, p2_guess, ...]
    # We must also include the "physics" parameters that the
    # ML algorithm needs to find.
    
    # Model Shape (5 params)
    P1, P2, P3, LAMBDA, ALPHA = params[0], params[1], params[2], params[3], params[4]
    
    # Device Physics (3 params)
    I_pk_ref, Vth_ref, mu_exp = params[5], params[6], params[7]

    # --- B. Run the Simulation (at 25°C) ---
    T_celsius = 25.0
    T_ref = 25.0
    T_kelvin = T_celsius + 273.15
    T_ref_kelvin = T_ref + 273.15
    
    mobility_factor = (T_kelvin / T_ref_kelvin) ** -mu_exp
    I_pk = I_pk_ref * mobility_factor
    Vth = Vth_ref
    
    Vgs_eff = Vgs - (Vth + P2 * Vds)
    Psi = P1 * Vgs_eff + P3 * (Vgs_eff ** 2)
    Ids = I_pk * (1 + np.tanh(Psi)) * (1 + LAMBDA * Vds) * np.tanh(ALPHA * Vds)
    
    return Ids

# --- 2. DEFINE THE "COST FUNCTION" (THE ERROR) ---
# This is the most important part for the ML algorithm.
# It tells the PSO "how good" its guess is.
# A lower number (lower error) is better.

# We load all the reference data *once* to make it fast
data_folder = "10_device_datasets"
reference_file = os.path.join(data_folder, "device_01_data.csv")
print(f"Loading reference data from: {reference_file}")

try:
    df_ref = pd.read_csv(reference_file)
except FileNotFoundError:
    print(f"ERROR: File not found. Did you run 'generate_10_datasets.py' first?")
    exit()

VDS_SWEEP = df_ref['Vds (V)'].values
VGS_STEPS = [-3.5, -3.0, -2.5, -2.0, -1.5]

# Create a "Ground Truth" data block
GROUND_TRUTH = []
for vgs in VGS_STEPS:
    GROUND_TRUTH.append(df_ref[f'Ids_Vgs{vgs}V (A/mm)'].values)
GROUND_TRUTH = np.array(GROUND_TRUTH)


def cost_function(params):
    """
    Takes a list of parameter guesses from the PSO and returns
    a single 'error' number.
    """
    
    total_error = 0
    
    # Loop over the 5 Vgs curves in our reference data
    for i, vgs in enumerate(VGS_STEPS):
        
        # 1. Get the "real" data for this curve
        real_ids = GROUND_TRUTH[i]
        
        # 2. Run our model with the PSO's "guess" parameters
        sim_ids = simulate_hemt(params, vgs, VDS_SWEEP)
        
        # 3. Calculate the error (Root Mean Squared Error)
        error = np.sqrt(np.mean((sim_ids - real_ids) ** 2))
        
        # 4. Add to the total error
        total_error += error
        
    # Return the final error for this guess
    return total_error

# --- 3. RUN THE PSO ALGORITHM ---

# We need to define the "search space" (boundaries) for each parameter.
# The algorithm will *only* look for answers inside these bounds.
# [P1, P2, P3, LAMBDA, ALPHA, I_pk_ref, Vth_ref, mu_exp]
lower_bounds = [1.0, 0.01, 1.0, 0.01, 1.0,  0.5, -5.0, 1.0]
upper_bounds = [5.0, 0.1,  3.0, 0.1,  5.0,  1.5, -2.0, 2.0]

print("Starting PSO... This may take 1-2 minutes.")

# pso(function_to_minimize, lower_bounds, upper_bounds)
# 'xopt' will be the best parameters it found
# 'fopt' will be the final error score
xopt, fopt = pso(cost_function, lower_bounds, upper_bounds, 
                 swarmsize=50, maxiter=100)

print("\n--- OPTIMIZATION COMPLETE ---")

# --- 4. SHOW THE RESULTS ---

# These are the "secret" values we wrote into the generation script
TRUE_PARAMS = [2.8, 0.04, 1.5, 0.06, 2.9] # P1, P2, P3, LAMBDA, ALPHA
# Note: We can't know the "true" physics (I_pk, Vth, mu_exp)
# because they were randomized for each file.

print("Original 'Model Shape' Parameters (Our Secret):")
print(f"  P1={TRUE_PARAMS[0]}, P2={TRUE_PARAMS[1]}, P3={TRUE_PARAMS[2]}, LAMBDA={TRUE_PARAMS[3]}, ALPHA={TRUE_PARAMS[4]}")
print("\nPSO 'Found' Parameters:")
print(f"  P1={xopt[0]:.4f}, P2={xopt[1]:.4f}, P3={xopt[2]:.4f}, LAMBDA={xopt[3]:.4f}, ALPHA={xopt[4]:.4f}")
print("\nPSO 'Found' Device Physics:")
print(f"  I_pk_ref={xopt[5]:.4f}, Vth_ref={xopt[6]:.4f}, mu_exp={xopt[7]:.4f}")
print(f"\nFinal Error (RMSE): {fopt:.6f}")


# --- 5. CREATE THE "OPTIMIZED PLOT" ---

print("Generating 'optimized plot'...")

plt.figure(figsize=(10, 7))

for i, vgs in enumerate(VGS_STEPS):
    # Get the "real" data
    real_ids = GROUND_TRUTH[i]
    
    # Run the model with the *optimized* parameters
    optimized_ids = simulate_hemt(xopt, vgs, VDS_SWEEP)
    
    # Plot real data as dots, optimized model as a line
    # We only plot the label once
    if i == 0:
        plt.plot(VDS_SWEEP, real_ids, 'o', color='blue', label='Reference Data (from CSV)')
        plt.plot(VDS_SWEEP, optimized_ids, '-', color='red', label='Optimized Model (PSO)')
    else:
        plt.plot(VDS_SWEEP, real_ids, 'o', color='blue')
        plt.plot(VDS_SWEEP, optimized_ids, '-', color='red')

plt.title(f'PSO Optimization Result for {reference_file}')
plt.xlabel('$V_{ds}$ (Volts)')
plt.ylabel('$I_d$ (A/mm)')
plt.legend()
plt.grid(True)
plt.show()

print("Script finished.")