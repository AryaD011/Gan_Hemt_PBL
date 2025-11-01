import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyswarm import pso # The ML algorithm
import os
import time

print("Starting FULL 10-DEVICE OPTIMIZATION...")
print("This will take 10-20 minutes. Please be patient.")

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

# --- 2. SETUP FOR THE 10-RUN LOOP ---
data_folder = "10_device_datasets"
VGS_STEPS = [-3.5, -3.0, -2.5, -2.0, -1.5]

# Get a list of all 10 dataset files
try:
    all_files = [f for f in os.listdir(data_folder) if f.endswith('.csv')]
    all_files.sort() # Ensure they are in order (device_01, device_02, etc.)
except FileNotFoundError:
    print(f"ERROR: Folder '{data_folder}' not found.")
    print("Please run 'generate_10_datasets.py' first!")
    exit()
    
# These are the search boundaries for the PSO
lower_bounds = [1.0, 0.01, 1.0, 0.01, 1.0,  0.5, -5.0, 1.0]
upper_bounds = [5.0, 0.1,  3.0, 0.1,  5.0,  1.5, -2.0, 2.0]

# We will store the results here
final_errors = []
device_names = []

start_time = time.time()

# --- 3. START THE MAIN LOOP ---
for i, file_name in enumerate(all_files):
    
    print(f"\n--- Optimizing Device {i+1}/{len(all_files)}: {file_name} ---")
    
    # --- Load this device's "ground truth" data ---
    file_path = os.path.join(data_folder, file_name)
    df_ref = pd.read_csv(file_path)
    
    VDS_SWEEP = df_ref['Vds (V)'].values
    GROUND_TRUTH = []
    for vgs in VGS_STEPS:
        GROUND_TRUTH.append(df_ref[f'Ids_Vgs{vgs}V (A/mm)'].values)
    GROUND_TRUTH = np.array(GROUND_TRUTH)

    # --- Define the Cost Function *for this device* ---
    # This (nested) function has access to this loop's GROUND_TRUTH
    def cost_function(params):
        total_error = 0
        for i, vgs in enumerate(VGS_STEPS):
            real_ids = GROUND_TRUTH[i]
            sim_ids = simulate_hemt(params, vgs, VDS_SWEEP)
            error = np.sqrt(np.mean((sim_ids - real_ids) ** 2))
            total_error += error
        return total_error

    # --- Run the PSO for this device ---
    # We use fewer iterations to make it run faster
    xopt, fopt = pso(cost_function, lower_bounds, upper_bounds, 
                     swarmsize=40, maxiter=80) 

    print(f"Device {i+1} complete. Final Error (RMSE): {fopt:.6f}")
    
    # --- Save the results ---
    final_errors.append(fopt)
    device_names.append(f"Device {i+1:02d}")

end_time = time.time()
print(f"\n--- All 10 optimizations complete! ---")
print(f"Total time taken: {(end_time - start_time) / 60:.2f} minutes")

# --- 4. CREATE THE "10-INTO-1 OPTIMIZED GRAPH" ---
print("Generating final '10-into-1' error graph...")

plt.figure(figsize=(12, 7))
plt.bar(device_names, final_errors, color='dodgerblue')
plt.title('Final Optimization Error (RMSE) Across All 10 Devices')
plt.xlabel('Device Dataset')
plt.ylabel('Final Error (RMSE)')
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout() # Adjusts plot to prevent labels overlapping

# Show the final graph
plt.show()

print("Script finished. You have successfully completed the project.")