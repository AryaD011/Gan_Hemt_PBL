import numpy as np
import pandas as pd
import os # To create a folder
import matplotlib.pyplot as plt  # <--- THIS IS THE MISSING LINE

print("Starting simulation to generate 10 unique device datasets...")

# --- 1. DEFINE THE CORE HEMT MODEL (This is our model to optimize) ---
# Note: P1, P2, P3, LAMBDA, ALPHA are the parameters we will
# try to "find" later using our ML algorithms.
def simulate_hemt(Vgs, Vds, 
                  I_pk_ref, Vth_ref, mu_exp,  # Device Physics (These change per device)
                  P1, P2, P3, LAMBDA, ALPHA): # Model Shape (These are fixed)
    
    # --- Base Parameters (Fixed at 25°C for this test) ---
    T_celsius = 25.0
    T_ref = 25.0
    T_kelvin = T_celsius + 273.15
    T_ref_kelvin = T_ref + 273.15

    # --- Temperature-Dependent Physics (using this device's unique values) ---
    mobility_factor = (T_kelvin / T_ref_kelvin) ** -mu_exp
    I_pk = I_pk_ref * mobility_factor
    Vth = Vth_ref # No temperature shift since we are only at 25C
    
    # --- Core Angelov Model Equations ---
    Vgs_eff = Vgs - (Vth + P2 * Vds)
    Psi = P1 * Vgs_eff + P3 * (Vgs_eff ** 2)
    Ids = I_pk * (1 + np.tanh(Psi)) * (1 + LAMBDA * Vds) * np.tanh(ALPHA * Vds)
    
    # Return simulated current
    return Ids

# --- 2. SETUP FOR GENERATING 10 "GROUND TRUTH" DATASETS ---

# We will create a sub-folder to keep them organized
output_folder = "10_device_datasets"
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Define the "True" model shape parameters.
# The ML algorithm will have to *find* these values.
# We make them slightly different from the old script.
TRUE_P1 = 2.8
TRUE_P2 = 0.04
TRUE_P3 = 1.5
TRUE_LAMBDA = 0.06
TRUE_ALPHA = 2.9

# Define the "knobs" for the simulation
vgs_steps = [-3.5, -3.0, -2.5, -2.0, -1.5] # 5 Vgs steps
vds_sweep = np.linspace(0, 10, 101) # 101 points from 0 to 10 V

# --- 3. LOOP AND GENERATE 10 UNIQUE DEVICE FILES ---

for i in range(1, 11): # Loop from 1 to 10
    
    print(f"Generating data for Device {i:02d}/10...")
    
    # --- Create a new "random" device ---
    # Each device has slightly different "secret" physics.
    # This simulates getting 10 different devices from 10 different papers.
    dev_I_pk_ref = np.random.uniform(0.8, 1.2)  # Random peak current
    dev_Vth_ref  = np.random.uniform(-4.0, -3.0) # Random threshold voltage
    dev_mu_exp   = np.random.uniform(1.4, 1.8)   # Random mobility exponent
    
    # --- This will hold the data for this one device ---
    device_data = {'Vds (V)': vds_sweep}
    
    # Loop through the 5 Vgs steps for this device
    for vgs in vgs_steps:
        # Run the simulation
        sim_ids = simulate_hemt(vgs, vds_sweep,
                                dev_I_pk_ref, dev_Vth_ref, dev_mu_exp, # This device's physics
                                TRUE_P1, TRUE_P2, TRUE_P3, TRUE_LAMBDA, TRUE_ALPHA) # The "True" model
        
        # Add some small random noise to make it realistic
        noise = np.random.normal(0, 0.005, size=sim_ids.shape)
        sim_ids_noisy = sim_ids + noise
        sim_ids_noisy[sim_ids_noisy < 0] = 0 # Current can't be negative
        
        # Create a unique column name
        col_name = f'Ids_Vgs{vgs}V (A/mm)'
        device_data[col_name] = sim_ids_noisy
        
    # --- Save this device's data to its own CSV file ---
    df_device = pd.DataFrame(device_data)
    file_name = os.path.join(output_folder, f"device_{i:02d}_data.csv")
    df_device.to_csv(file_name, index=False)

print("\nAll 10 device datasets generated!")
print(f"They are saved in the '{output_folder}' folder.")

# --- 4. PLOT THE FIRST DATASET AS AN EXAMPLE ---
print("Plotting 'device_01_data.csv' as an example...")

df_example = pd.read_csv(os.path.join(output_folder, "device_01_data.csv"))
plt.figure(figsize=(10, 7))

for vgs in vgs_steps:
    col_name = f'Ids_Vgs{vgs}V (A/mm)'
    plt.plot(vds_sweep, df_example[col_name], label=f'Vgs = {vgs}V')

plt.title('Example Dataset (Device 01)')
plt.xlabel('$V_{ds}$ (Volts)')
plt.ylabel('$I_d$ (A/mm)')
plt.legend()
plt.grid(True)
plt.show()

print("Script finished.")