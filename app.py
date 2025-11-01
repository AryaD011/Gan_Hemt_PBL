import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyswarm import pso  # Particle Swarm Optimization
from skopt import gp_minimize  # Bayesian Optimization
from skopt.space import Real   # To define the search boundaries
from skopt.utils import use_named_args # --- [FIXED] This is needed
import os
import time
import base64  # To create a download link for data

# --- 1. CORE SIMULATION MODEL (Global) ---
# This is our HEMT physics model
def simulate_hemt(params, Vgs, Vds):
    # Unpack parameters (8 total)
    P1, P2, P3, LAMBDA, ALPHA = params[0], params[1], params[2], params[3], params[4]
    I_pk_ref, Vth_ref, mu_exp = params[5], params[6], params[7]

    # Run Simulation (Fixed at 25°C for this project)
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

# --- 2. DATA GENERATION FUNCTION ---
# This function will be called by a button in the UI
def generate_10_datasets(progress_bar, status_text):
    output_folder = "10_device_datasets"
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # "True" model parameters that the ML must find
    TRUE_P1 = 2.8
    TRUE_P2 = 0.04
    TRUE_P3 = 1.5
    TRUE_LAMBDA = 0.06
    TRUE_ALPHA = 2.9
    
    vgs_steps = [-3.5, -3.0, -2.5, -2.0, -1.5]
    vds_sweep = np.linspace(0, 10, 101)

    for i in range(1, 11):
        status_text.text(f"Generating data for Device {i:02d}/10...")
        
        # Create a new "random" device
        dev_I_pk_ref = np.random.uniform(0.8, 1.2)
        dev_Vth_ref = np.random.uniform(-4.0, -3.0)
        dev_mu_exp = np.random.uniform(1.4, 1.8)
        
        device_data = {'Vds (V)': vds_sweep}
        
        for vgs in vgs_steps:
            sim_ids = simulate_hemt(
                [TRUE_P1, TRUE_P2, TRUE_P3, TRUE_LAMBDA, TRUE_ALPHA, 
                 dev_I_pk_ref, dev_Vth_ref, dev_mu_exp], 
                vgs, vds_sweep
            )
            noise = np.random.normal(0, 0.005, size=sim_ids.shape)
            sim_ids_noisy = np.maximum(0, sim_ids + noise)
            device_data[f'Ids_Vgs{vgs}V (A/mm)'] = sim_ids_noisy
            
        df_device = pd.DataFrame(device_data)
        file_name = os.path.join(output_folder, f"device_{i:02d}_data.csv")
        df_device.to_csv(file_name, index=False)
        
        # Update progress bar
        progress_bar.progress((i / 10))

    status_text.text("Data generation complete!")
    return output_folder

# --- 3. OPTIMIZATION COST FUNCTIONS ---

# Global settings for optimizers
DATA_FOLDER = "10_device_datasets"
VGS_STEPS = [-3.5, -3.0, -2.5, -2.0, -1.5]

# Search boundaries for all 8 parameters
# [P1, P2, P3, LAMBDA, ALPHA, I_pk_ref, Vth_ref, mu_exp]
LOWER_BOUNDS = [1.0, 0.01, 1.0, 0.01, 1.0,  0.5, -5.0, 1.0]
UPPER_BOUNDS = [5.0, 0.1,  3.0, 0.1,  5.0,  1.5, -2.0, 2.0]

# Search space for Bayesian (named)
SEARCH_SPACE = [
    Real(1.0, 5.0, name='P1'), Real(0.01, 0.1, name='P2'),
    Real(1.0, 3.0, name='P3'), Real(0.01, 0.1, name='LAMBDA'),
    Real(1.0, 5.0, name='ALPHA'), Real(0.5, 1.5, name='I_pk_ref'),
    Real(-5.0, -2.0, name='Vth_ref'), Real(1.0, 2.0, name='mu_exp')
]

# PSO Cost Function
def cost_function_pso(params, ground_truth, vds_sweep):
    total_error = 0
    for i, vgs in enumerate(VGS_STEPS):
        real_ids = ground_truth[i]
        sim_ids = simulate_hemt(params, vgs, vds_sweep)
        error = np.sqrt(np.mean((sim_ids - real_ids) ** 2))
        total_error += error
    return total_error

# --- 4. HELPER FUNCTIONS ---

@st.cache_data
def load_data(file_name):
    """Loads a single CSV dataset and prepares it."""
    file_path = os.path.join(DATA_FOLDER, file_name)
    if not os.path.exists(file_path):
        st.error(f"File not found: {file_path}")
        return None, None, None
    
    df_ref = pd.read_csv(file_path)
    vds_sweep = df_ref['Vds (V)'].values
    ground_truth = []
    for vgs in VGS_STEPS:
        ground_truth.append(df_ref[f'Ids_Vgs{vgs}V (A/mm)'].values)
    return df_ref, np.array(ground_truth), vds_sweep

def plot_optimized_graph(df_ref, vds_sweep, xopt, algo_name):
    """Creates the 'optimized plot' for a single run."""
    fig, ax = plt.subplots(figsize=(10, 7))
    color = 'red' if algo_name == 'PSO' else 'green'
    
    for i, vgs in enumerate(VGS_STEPS):
        real_ids = df_ref[f'Ids_Vgs{vgs}V (A/mm)'].values
        optimized_ids = simulate_hemt(xopt, vgs, vds_sweep)
        
        label_data = 'Reference Data' if i == 0 else None
        label_model = f'Optimized Model ({algo_name})' if i == 0 else None
        
        ax.plot(vds_sweep, real_ids, 'o', color='blue', label=label_data)
        ax.plot(vds_sweep, optimized_ids, '-', color=color, label=label_model)
    
    ax.set_title(f'{algo_name} Optimization Result')
    ax.set_xlabel('$V_{ds}$ (Volts)')
    ax.set_ylabel('$I_d$ (A/mm)')
    ax.legend()
    ax.grid(True)
    return fig

def params_to_dict(xopt):
    """Converts the parameter list to a nice dictionary for display."""
    names = ['P1', 'P2', 'P3', 'LAMBDA', 'ALPHA', 'I_pk_ref', 'Vth_ref', 'mu_exp']
    return {name: val for name, val in zip(names, xopt)}

def get_table_download_link(df, filename):
    """Generates a link to download a DataFrame as a CSV."""
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    return f'<a href="data:file/csv;base64,{b64}" download="{filename}">Download results as CSV</a>'

# --- 5. STREAMLIT UI PAGES ---

def page_home():
    # --- [FIXED] This image line is commented out ---
    # st.image("https://placehold.co/600x200/007BFF/FFFFFF?text=GaN+HEMT+Optimization", use_column_width=True)
    st.title("GaN HEMT Model Optimization Dashboard")
    st.markdown("""
    Welcome to the interactive dashboard for our GaN HEMT modeling project. 
    This app demonstrates a full workflow:
    1.  **Generate** 10 unique "virtual" device datasets.
    2.  **Optimize** the model parameters using ML (PSO & Bayesian).
    3.  **Benchmark** the algorithms against all 10 datasets.

    Use the sidebar to navigate between tasks.
    """)
    st.header("1. Generate Datasets")
    st.info("You must run this step first! This will create the `10_device_datasets` folder and files.")
    
    if st.button("Generate 10 Datasets (1-2 minutes)"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        start_time = time.time()
        
        generate_10_datasets(progress_bar, status_text)
        
        end_time = time.time()
        st.success(f"Successfully generated 10 datasets in {end_time - start_time:.2f} seconds.")
        st.balloons()
    
    if os.path.exists(DATA_FOLDER):
        st.success(f"Folder '{DATA_FOLDER}' already exists.")
        file_list = sorted([f for f in os.listdir(DATA_FOLDER) if f.endswith('.csv')])
        
        with st.expander("View generated files"):
            if not file_list:
                st.warning("No CSV files found in the folder.")
            for file_name in file_list:
                with st.expander(file_name):
                    try:
                        df_preview = pd.read_csv(os.path.join(DATA_FOLDER, file_name))
                        st.dataframe(df_preview)
                    except Exception as e:
                        st.error(f"Could not read file {file_name}: {e}")

def page_single_optimizer():
    st.header("2. Single Model Optimization")
    st.markdown("Test one of the datasets with either PSO or Bayesian optimization.")
    
    if not os.path.exists(DATA_FOLDER):
        st.error("Data folder not found! Please go to the 'Home' page and generate the datasets first.")
        return

    file_list = sorted([f for f in os.listdir(DATA_FOLDER) if f.endswith('.csv')])
    selected_file = st.selectbox("Select a Device Dataset:", file_list)
    
    algo_name = st.radio("Select Optimization Algorithm:", ("PSO", "Bayesian"))
    
    st.markdown("---")
    
    if st.button(f"Run {algo_name} Optimization (This takes 2-3 minutes)"):
        with st.spinner(f"Optimizing '{selected_file}' with {algo_name}..."):
            # Load the data
            df_ref, ground_truth, vds_sweep = load_data(selected_file)
            
            if df_ref is None: # Check if data loading failed
                st.error("Failed to load data. Aborting.")
                return

            start_time = time.time()
            
            if algo_name == "PSO":
                # PSO: pso(cost_function, lb, ub, args=(data_args...))
                xopt, fopt = pso(cost_function_pso, LOWER_BOUNDS, UPPER_BOUNDS, 
                                 args=(ground_truth, vds_sweep),
                                 swarmsize=50, maxiter=100)
            else:
                # Define Bayesian cost function LOCALLY
                @use_named_args(dimensions=SEARCH_SPACE)
                def cost_function_bayesian(**params):
                    param_list = [
                        params['P1'], params['P2'], params['P3'], 
                        params['LAMBDA'], params['ALPHA'],
                        params['I_pk_ref'], params['Vth_ref'], params['mu_exp']
                    ]
                    total_error = 0
                    for i, vgs in enumerate(VGS_STEPS):
                        real_ids = ground_truth[i] 
                        sim_ids = simulate_hemt(param_list, vgs, vds_sweep) 
                        error = np.sqrt(np.mean((sim_ids - real_ids) ** 2))
                        total_error += error
                    return total_error

                # Bayesian: gp_minimize(cost_function, search_space)
                result = gp_minimize(cost_function_bayesian, SEARCH_SPACE, n_calls=100,
                                     random_state=123, n_initial_points=20)
                xopt = result.x
                fopt = result.fun
            
            end_time = time.time()
        
        st.success(f"Optimization complete in {end_time - start_time:.2f} seconds.")
        
        # Display results
        st.subheader("Optimized Plot")
        fig = plot_optimized_graph(df_ref, vds_sweep, xopt, algo_name)
        st.pyplot(fig)
        
        st.subheader("Found Parameters")
        st.json(params_to_dict(xopt))
        
        st.subheader("Final Error")
        st.metric(label="Final Combined RMSE", value=f"{fopt:.6f}")

def page_full_benchmark():
    st.header("3. Full 10-Device Benchmark")
    st.markdown("""
    This is the "10-into-1 Graph". This will run **both** PSO and Bayesian 
    on **all 10 datasets** and compare their final error (RMSE).
    
    **Warning:** This is computationally intensive and will take **15-20 minutes** to run.
    """)
    
    if not os.path.exists(DATA_FOLDER):
        st.error("Data folder not found! Please go to the 'Home' page and generate the datasets first.")
        return

    if st.button("Run Full Benchmark (15-20 Minutes)"):
        if 'benchmark_results' in st.session_state:
            del st.session_state['benchmark_results'] # Clear old results
            
        st.info("Benchmark started. Please be patient and do not close this tab.")
        
        all_files = sorted([f for f in os.listdir(DATA_FOLDER) if f.endswith('.csv')])
        
        results_list = []
        
        # Setup progress indicators
        status_text = st.empty()
        progress_bar = st.progress(0)
        
        start_time_total = time.time()
        
        for i, file_name in enumerate(all_files):
            
            # --- Load Data ---
            df_ref, ground_truth, vds_sweep = load_data(file_name)
            
            if df_ref is None:
                st.warning(f"Skipping {file_name}, could not load.")
                continue

            # --- Run PSO ---
            status_text.text(f"Device {i+1}/10: Running PSO... ({file_name})")
            start_pso = time.time()
            xopt_pso, fopt_pso = pso(cost_function_pso, LOWER_BOUNDS, UPPER_BOUNDS, 
                                     args=(ground_truth, vds_sweep),
                                     swarmsize=40, maxiter=80) # Faster settings
            time_pso = time.time() - start_pso
            
            # --- Run Bayesian ---
            status_text.text(f"Device {i+1}/10: Running Bayesian... ({file_name})")
            
            # Define Bayesian cost function LOCALLY for the loop
            @use_named_args(dimensions=SEARCH_SPACE)
            def cost_function_bayesian_loop(**params):
                param_list = [
                    params['P1'], params['P2'], params['P3'], 
                    params['LAMBDA'], params['ALPHA'],
                    params['I_pk_ref'], params['Vth_ref'], params['mu_exp']
                ]
                total_error = 0
                for i_loop, vgs_loop in enumerate(VGS_STEPS):
                    real_ids = ground_truth[i_loop] 
                    sim_ids = simulate_hemt(param_list, vgs_loop, vds_sweep) 
                    error = np.sqrt(np.mean((sim_ids - real_ids) ** 2))
                    total_error += error
                return total_error
            
            start_bay = time.time()
            result_bay = gp_minimize(cost_function_bayesian_loop, SEARCH_SPACE, n_calls=80, # Faster settings
                                     random_state=123, n_initial_points=15)
            fopt_bay = result_bay.fun
            time_bay = time.time() - start_bay
            
            # --- Store results ---
            results_list.append({
                "Device": f"Device {i+1:02d}",
                "File": file_name,
                "PSO_Error (RMSE)": fopt_pso,
                "PSO_Time (s)": time_pso,
                "Bayesian_Error (RMSE)": fopt_bay,
                "Bayesian_Time (s)": time_bay
            })
            
            progress_bar.progress((i + 1) / len(all_files))

        end_time_total = time.time()
        status_text.success(f"Benchmark Complete! Total time: {(end_time_total - start_time_total) / 60:.2f} minutes")
        
        # Save results to session state
        st.session_state['benchmark_results'] = pd.DataFrame(results_list)

    # --- Display results (if they exist in session) ---
    if 'benchmark_results' in st.session_state:
        st.markdown("---")
        st.subheader("Benchmark Results")
        
        df_results = st.session_state['benchmark_results']
        
        # --- 1. The "10-into-1" Bar Chart (Error) ---
        st.markdown("#### Final Error (RMSE) Comparison")
        
        df_plot = df_results[['Device', 'PSO_Error (RMSE)', 'Bayesian_Error (RMSE)']]
        df_plot = df_plot.set_index('Device')
        
        fig, ax = plt.subplots(figsize=(12, 7))
        df_plot.plot(kind='bar', ax=ax)
        ax.set_title('Algorithm Error Comparison (RMSE) Across 10 Devices')
        ax.set_xlabel('Device Dataset')
        ax.set_ylabel('Final Error (RMSE) - Lower is Better')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        ax.legend(title="Algorithm")
        plt.tight_layout()
        st.pyplot(fig)
        
        # --- 2. Time Comparison Chart ---
        st.markdown("#### Optimization Time Comparison")
        
        df_time_plot = df_results[['Device', 'PSO_Time (s)', 'Bayesian_Time (s)']]
        df_time_plot = df_time_plot.set_index('Device')
        
        fig2, ax2 = plt.subplots(figsize=(12, 7))
        df_time_plot.plot(kind='bar', ax=ax2, color=['orange', 'purple'])
        ax2.set_title('Algorithm Time Comparison Across 10 Devices')
        ax2.set_xlabel('Device Dataset')
        ax2.set_ylabel('Time Taken (seconds) - Lower is Faster')
        ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')
        ax2.grid(axis='y', linestyle='--', alpha=0.7)
        ax2.legend(title="Algorithm")
        plt.tight_layout()
        st.pyplot(fig2)

        # --- 3. The Raw Data Table ---
        st.markdown("#### Raw Data Table")
        st.dataframe(df_results.style.format({
            "PSO_Error (RMSE)": "{:.6f}",
            "Bayesian_Error (RMSE)": "{:.6f}",
            "PSO_Time (s)": "{:.2f}",
            "Bayesian_Time (s)": "{:.2f}"
        }))
        
        # Add a download link
        st.markdown(get_table_download_link(df_results, "full_benchmark_results.csv"), unsafe_allow_html=True)

# --- Main App Navigation ---
def main():
    # --- [FIXED] This image line is commented out ---
    # st.sidebar.image("https.placehold.co/100x100/007BFF/FFFFFF?text=GaN", width=100)
    st.sidebar.title("Project Navigation")
    
    # Check if data exists to control page visibility
    data_exists = os.path.exists(DATA_FOLDER)
    
    page_options = ["Home"]
    if data_exists:
        page_options.extend(["Single Model Optimization", "Full Benchmark (10-into-1)"])
    else:
        st.sidebar.warning("Please generate datasets on the 'Home' page to unlock other pages.")

    page = st.sidebar.selectbox("Go to:", page_options)
    
    if page == "Home":
        page_home()
    elif page == "Single Model Optimization":
        page_single_optimizer()
    elif page == "Full Benchmark (10-into-1)":
        page_full_benchmark()

if __name__ == "__main__":
    main()