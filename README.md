GaN HEMT Optimization Project (Streamlit App)
Hey! This is the project we're working on. It's an interactive web app that simulates GaN HEMT transistors and uses ML algorithms (PSO and Bayesian) to optimize a model.

1. What to Install (Setup)
You only need to do this step once.

Open your terminal (like in VS Code).

Copy and paste this one long command and press Enter. It will install everything you need:

pip install streamlit pandas numpy matplotlib scipy pyswarm scikit-optimize
2. How to Run the App
Open your terminal in this project folder.

Run this command:

Bash
python -m streamlit run app.py
(Using python -m streamlit is the most reliable way to run it.)

Your web browser will automatically open with the app.

3. How to Use the App (Step-by-Step)
You have to do these steps in order inside the app:

Page 1: Home

Click the "Generate 10 Datasets" button first.

Wait 1-2 minutes for it to finish. This creates all our "virtual" data and unlocks the other pages in the sidebar.

Page 2: Single Model Optimization

This page is for testing.

You can pick one dataset (like device_01_data.csv) and one algorithm (like "PSO").

Click the "Run... Optimization" button.

Wait 2-3 minutes, and the "Optimized Plot" (line graph) will appear.

Page 3: Full Benchmark (10-into-1)

This is the main result for our project.

Click the "Run Full Benchmark" button.

Go grab a coffee! This will take 15-20 minutes because it's running 20 different ML optimizations.

When it's done, the "10-into-1" bar charts will appear, comparing the error (RMSE) and time for both PSO and Bayesian. This is our final result.