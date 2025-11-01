import numpy as np
import matplotlib.pyplot as plt
import pandas as pd  # This library writes the CSV files

print("Starting GaN HEMT simulation...")

# --- 1. DEFINE THE CORE HEMT MODEL (Angelov-based) ---
# This is your "simulator"
def simulate_hemt(Vgs, Vds, T_celsius):
    """
    Simulates GaN HEMT I-V and RF parameters based on the Angelov model
    with temperature dependence.

    T_celsius: Ambient temperature in Celsius.
    """
    
    # --- A. Define Base Parameters (at T_ref) ---
    T_ref = 25.0       # Reference temperature in Celsius
    T_kelvin = T_celsius + 273.15
    T_ref_kelvin = T_ref + 273.15

    # --- B. Temperature-Dependent Physics ---
    # These equations model how performance degrades with heat.
    
    # 1. Mobility degradation (dominant effect)
    # Mobility decreases as T^-(mu_exp)
    mu_exp = 1.5 
    mobility_factor = (T_kelvin / T_ref_kelvin) ** -mu_exp
    
    # 2. Peak Transconductance (gm_pk) degradation
    # Directly affected by mobility
    gm_pk_ref = 0.4    # A/V (or S) per mm
    gm_pk = gm_pk_ref * mobility_factor

    # 3. Peak Current (I_pk) degradation
    # Also affected by mobility/velocity
    I_pk_ref = 0.9     # A/mm
    I_pk = I_pk_ref * mobility_factor
    
    # 4. Threshold Voltage (Vth) shift
    # Vth becomes more negative (device turns on earlier)
    Vth_ref = -3.5     # Volts
    Vth_slope = -0.0015 # V/Kelvin
    Vth = Vth_ref + (Vth_slope * (T_kelvin - T_ref_kelvin))

    # --- C. Core Angelov Model Equations ---
    
    # Model parameters (these are your "optimization" targets)
    P1 = 2.5           # Controls the "roundness" of the gm curve
    P2 = 0.05          # Controls the slope of gm
    P3 = 1.8           # Controls the shape of I-V curve
    LAMBDA = 0.04      # Channel length modulation (output slope)
    ALPHA = 3.0        # Saturation voltage parameter

    # Angelov model's internal voltage 'Psi'
    Vgs_eff = Vgs - (Vth + P2 * Vds)
    Psi = P1 * Vgs_eff + P3 * (Vgs_eff ** 2)
    
    # 1. Calculate Drain Current (Ids)
    Ids = I_pk * (1 + np.tanh(Psi)) * (1 + LAMBDA * Vds) * np.tanh(ALPHA * Vds)
    
    # --- D. Calculate RF Parameters (Frequency Dependence) ---
    
    # 2. Calculate Transconductance (gm)
    # This is the derivative of Ids with respect to Vgs
    gm_part1 = I_pk * (1 / np.cosh(Psi))**2 * (P1 + 2 * P3 * Vgs_eff)
    gm = gm_part1 * (1 + LAMBDA * Vds) * np.tanh(ALPHA * Vds)
    
    # 3. Calculate Capacitances (Cgs and Cgd)
    # Simplified model: Cgs is high when ON, Cgd is high in saturation
    Cgs = 0.8e-12 + 0.2e-12 * (1 + np.tanh(P1 * Vgs_eff)) # pF/mm
    Cgd = 0.05e-12 + 0.01e-12 * Vds # pF/mm

    # 4. Calculate Cutoff Frequency (fT)
    # fT = gm / (2 * pi * (Cgs + Cgd))
    fT_Hz = gm / (2 * np.pi * (Cgs + Cgd))
    # Handle potential division by zero if gm is 0 and avoid errors
    fT_GHz = np.nan_to_num(fT_Hz * 1e-9) 
    
    # Return all calculated values
    return {
        'Ids': Ids,
        'gm': gm,
        'fT_GHz': fT_GHz
    }

# --- 2. GENERATE DATA FOR CSV FILES ---

temperatures = [25, 75, 125] # Celsius

# --- Data 1: Id vs. Vds (Output Characteristics) ---
Vds_sweep = np.linspace(0, 10, 101) # 101 points from 0 to 10 V
Vgs_step = -2.0 # Fixed Gate Voltage
id_vds_data = {'Vds (V)': Vds_sweep} # Initialize dictionary for DataFrame

for T in temperatures:
    sim_data = simulate_hemt(Vgs_step, Vds_sweep, T)
    id_vds_data[f'Ids_T{T}C (A/mm)'] = sim_data['Ids']

# Create a DataFrame and save to CSV
df_id_vds = pd.DataFrame(id_vds_data)
df_id_vds.to_csv('gan_hemt_id_vds_data.csv', index=False)

print("Successfully generated 'gan_hemt_id_vds_data.csv'")


# --- Data 2: gm vs. Vgs and fT vs. Vgs (Transfer/RF) ---
Vgs_sweep = np.linspace(-5, 0, 101) # 101 points from -5 to 0 V
Vds_step = 5.0 # Fixed Drain Voltage
transfer_rf_data = {'Vgs (V)': Vgs_sweep} # Initialize dictionary

for T in temperatures:
    sim_data = simulate_hemt(Vgs_sweep, Vds_step, T)
    transfer_rf_data[f'gm_T{T}C (S/mm)'] = sim_data['gm']
    transfer_rf_data[f'fT_T{T}C (GHz)'] = sim_data['fT_GHz']

# Create a DataFrame and save to CSV
df_transfer_rf = pd.DataFrame(transfer_rf_data)
df_transfer_rf.to_csv('gan_hemt_transfer_rf_data.csv', index=False)

print("Successfully generated 'gan_hemt_transfer_rf_data.csv'")


# --- 3. PLOT THE DATA (Optional, for verification) ---

print("Plotting data for verification...")

# Plot 1: Id vs Vds
df_id_vds.plot(x='Vds (V)', figsize=(10, 7))
plt.title(f'GaN HEMT: $I_d$ vs. $V_{{ds}}$ at $V_{{gs}}$ = {Vgs_step} V')
plt.xlabel('$V_{ds}$ (Volts)')
plt.ylabel('$I_d$ (A/mm)')
plt.grid(True)
plt.show()

# Plot 2 & 3: gm and fT vs Vgs
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))
gm_cols = [col for col in df_transfer_rf.columns if 'gm' in col]
fT_cols = [col for col in df_transfer_rf.columns if 'fT' in col]

df_transfer_rf.plot(x='Vgs (V)', y=gm_cols, ax=ax1)
ax1.set_title(f'GaN HEMT: $g_m$ vs. $V_{{gs}}$ at $V_{{ds}}$ = {Vds_step} V')
ax1.set_xlabel('$V_{gs}$ (Volts)')
ax1.set_ylabel('$g_m$ (S/mm)')
ax1.grid(True)

df_transfer_rf.plot(x='Vgs (V)', y=fT_cols, ax=ax2)
ax2.set_title(f'GaN HEMT: $f_T$ vs. $V_{{gs}}$ at $V_{{ds}}$ = {Vds_step} V')
ax2.set_xlabel('$V_{gs}$ (Volts)')
ax2.set_ylabel('Cutoff Frequency $f_T$ (GHz)')
ax2.grid(True)

plt.tight_layout()
plt.show()

print("All tasks complete. Check your folder for the CSV files.")