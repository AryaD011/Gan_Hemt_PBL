import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skopt import gp_minimize  # This is the Bayesian ML algorithm
from skopt.space import Real   # To define the search boundaries
from skopt.utils import use_named_args
import os
import time

print("Starting Bayesian Optimization...")

# --- 1. DEFINE THE MODEL (Same as before) ---
def simulate_hemt(params, Vgs, Vds):
    # Unpack parameters
    P1, P2, P3, LAMBDA, ALPHA = params[0], params[1], params[2], params[3], params[4]
    I_pk_ref, Vth_ref, mu_exp = params[5], params[6], params[7]

    # Run Simulation (25°C)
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

# --- 2. DEFINE THE "COST FUNCTION" (Same as before) ---
data_folder = "10_device_datasets"
reference_file = os.path.join(data_folder, "device_02_data.csv")
print(f"Loading reference data from: {reference_file}")

try:
    df_ref = pd.read_csv(reference_file)
except FileNotFoundError:
    print(f"ERROR: File not found. Did you run 'generate_10_datasets.py' first?")
    exit()

VDS_SWEEP = df_ref['Vds (V)'].values
VGS_STEPS = [-3.5, -3.0, -2.5, -2.0, -1.5]

GROUND_TRUTH = []
for vgs in VGS_STEPS:
    GROUND_TRUTH.append(df_ref[f'Ids_Vgs{vgs}V (A/mm)'].values)
GROUND_TRUTH = np.array(GROUND_TRUTH)

# --- Define the Search Space for Bayesian ---
# We give each parameter a name and a range (low, high)
# [P1, P2, P3, LAMBDA, ALPHA, I_pk_ref, Vth_ref, mu_exp]
search_space = [
    Real(1.0, 5.0, name='P1'),
    Real(0.01, 0.1, name='P2'),
    Real(1.0, 3.0, name='P3'),
    Real(0.01, 0.1, name='LAMBDA'),
    Real(1.0, 5.0, name='ALPHA'),
    Real(0.5, 1.5, name='I_pk_ref'),
    Real(-5.0, -2.0, name='Vth_ref'),
    Real(1.0, 2.0, name='mu_exp')
]

# This is our cost function, but it's set up to
# receive the named parameters from the Bayesian optimizer
@use_named_args(dimensions=search_space)
def cost_function(**params):
    """
    Takes a dictionary of parameter guesses and returns a single 'error' number.
    """
    # Put params into the list format our model expects
    param_list = [
        params['P1'], params['P2'], params['P3'], 
        params['LAMBDA'], params['ALPHA'],
        params['I_pk_ref'], params['Vth_ref'], params['mu_exp']
    ]
    
    total_error = 0
    for i, vgs in enumerate(VGS_STEPS):
        real_ids = GROUND_TRUTH[i]
        sim_ids = simulate_hemt(param_list, vgs, VDS_SWEEP)
        error = np.sqrt(np.mean((sim_ids - real_ids) ** 2))
        total_error += error
        
    return total_error

# --- 3. RUN THE BAYESIAN ALGORITHM ---
print("Starting Bayesian Optimization... This may take 1-2 minutes.")
start_time = time.time()

# gp_minimize(function, search_space, number_of_calls)
# n_calls is the "budget" - how many smart guesses it's allowed to make.
# This is usually *much smaller* than the PSO (e.g., 100 calls vs. 50*100=5000)
bayesian_result = gp_minimize(cost_function, search_space, n_calls=100, 
                             random_state=123, n_initial_points=20)

end_time = time.time()
print(f"Bayesian Optimization finished in {(end_time - start_time):.2f} seconds.")
print("\n--- OPTIMIZATION COMPLETE ---")

# --- 4. SHOW THE RESULTS ---
xopt = bayesian_result.x       # The list of best parameters
fopt = bayesian_result.fun     # The final best error

TRUE_PARAMS = [2.8, 0.04, 1.5, 0.06, 2.9] # P1, P2, P3, LAMBDA, ALPHA

print("Original 'Model Shape' Parameters (Our Secret):")
print(f"  P1={TRUE_PARAMS[0]}, P2={TRUE_PARAMS[1]}, P3={TRUE_PARAMS[2]}, LAMBDA={TRUE_PARAMS[3]}, ALPHA={TRUE_PARAMS[4]}")
print("\nBayesian 'Found' Parameters:")
print(f"  P1={xopt[0]:.4f}, P2={xopt[1]:.4f}, P3={xopt[2]:.4f}, LAMBDA={xopt[3]:.4f}, ALPHA={xopt[4]:.4f}")
print("\nBayesian 'Found' Device Physics:")
print(f"  I_pk_ref={xopt[5]:.4f}, Vth_ref={xopt[6]:.4f}, mu_exp={xopt[7]:.4f}")
print(f"\nFinal Error (RMSE): {fopt:.6f}")

# --- 5. CREATE THE "OPTIMIZED PLOT" ---
print("Generating 'optimized plot'...")
plt.figure(figsize=(10, 7))

for i, vgs in enumerate(VGS_STEPS):
    real_ids = GROUND_TRUTH[i]
    optimized_ids = simulate_hemt(xopt, vgs, VDS_SWEEP)
    
    if i == 0:
        plt.plot(VDS_SWEEP, real_ids, 'o', color='blue', label='Reference Data (from CSV)')
        plt.plot(VDS_SWEEP, optimized_ids, '-', color='green', label='Optimized Model (Bayesian)')
    else:
        plt.plot(VDS_SWEEP, real_ids, 'o', color='blue')
        plt.plot(VDS_SWEEP, optimized_ids, '-', color='green')

plt.title(f'Bayesian Optimization Result for {reference_file}')
plt.xlabel('$V_{ds}$ (Volts)')
plt.ylabel('$I_d$ (A/mm)')
plt.legend()
plt.grid(True)
plt.show()

print("Script finished.")