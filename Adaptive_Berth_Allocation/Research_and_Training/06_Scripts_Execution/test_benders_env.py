import sys
import os

print("Python executable:", sys.executable)
print("Current working directory:", os.getcwd())

try:
    import numpy
    print("Numpy imported successfully.")
except ImportError as e:
    print("Numpy import failed:", e)

try:
    import gurobipy
    print("Gurobipy imported successfully.")
except ImportError as e:
    print("Gurobipy import failed:", e)

# Check if we can import the scenario generation
try:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(current_dir)
    import importlib.util
    spec = importlib.util.spec_from_file_location("scenario_generation", os.path.join(current_dir, "6.1_scenario_generation.py"))
    scenario_generation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scenario_generation)
    print("Scenario generation imported successfully.")
except Exception as e:
    print("Scenario generation import failed:", e)
