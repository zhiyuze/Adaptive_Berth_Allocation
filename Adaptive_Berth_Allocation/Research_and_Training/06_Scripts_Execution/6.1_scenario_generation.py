import os
import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

# Add root directory to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(root_dir)

import config_params as config

def generate_scenarios(mu_arrival, sigma_arrival, num_scenarios=None):
    """
    Generate Monte Carlo scenarios for ship arrival and service times.
    
    Args:
        mu_arrival (list or np.array): Mean arrival times for each ship.
        sigma_arrival (list or np.array): Std dev of arrival times for each ship.
        num_scenarios (int): Number of scenarios to generate. If None, use config.
        
    Returns:
        dict: {
            'scenarios': np.array [N, num_ships, 2], # [arrival_time, service_time]
            'probs': np.array [N], # Uniform probabilities
            'dist_from_nominal': np.array [N], # Distance of each scenario from the mean scenario
            'mean_scenario': np.array [num_ships, 2]
        }
    """
    if num_scenarios is None:
        num_scenarios = config.NUM_SCENARIOS
        
    num_ships = len(mu_arrival)
    mu_arrival = np.array(mu_arrival)
    sigma_arrival = np.array(sigma_arrival)
    
    print(f"Generating {num_scenarios} scenarios for {num_ships} ships...")
    
    # 1. Sample Arrival Times: N(mu, sigma^2)
    # Shape: [N, num_ships]
    # Ensure non-negative? Arrival times are relative, so maybe not strictly needed, 
    # but let's clip to be safe if they are absolute times? 
    # Assuming these are relative minutes from now.
    arrival_scenarios = np.random.normal(
        loc=mu_arrival, 
        scale=sigma_arrival, 
        size=(num_scenarios, num_ships)
    )
    
    # 2. Sample Service Times: U[min, max]
    # Shape: [N, num_ships]
    # We assume service time range is global or per ship? 
    # Config usually has global min/max.
    service_min = config.SERVICE_TIME_MIN
    service_max = config.SERVICE_TIME_MAX
    
    service_scenarios = np.random.uniform(
        low=service_min,
        high=service_max,
        size=(num_scenarios, num_ships)
    )
    
    # Combine: [N, num_ships, 2]
    # dim 2: 0=arrival, 1=service
    scenarios = np.stack([arrival_scenarios, service_scenarios], axis=2)
    
    # 3. Calculate Distances for DRO
    # Nominal scenario (Mean values)
    # Mean service time
    service_mean = (service_min + service_max) / 2.0
    nominal_scenario = np.stack([mu_arrival, np.full(num_ships, service_mean)], axis=1) # [num_ships, 2]
    
    # Calculate L1 distance of each scenario from nominal
    # d(s_n, s_0) = sum_{ships} (|arr_n - arr_0| + |serv_n - serv_0|)
    # Flatten ships for calculation
    scenarios_flat = scenarios.reshape(num_scenarios, -1)
    nominal_flat = nominal_scenario.reshape(1, -1)
    
    # cdist returns [N, 1]
    dists = cdist(scenarios_flat, nominal_flat, metric='cityblock').flatten()
    
    # Normalize distances? 
    # For numerical stability in optimization, it might be good, but raw is fine for now.
    
    # 4. Initial Probabilities
    probs = np.full(num_scenarios, 1.0 / num_scenarios)
    
    return {
        'scenarios': scenarios,
        'probs': probs,
        'dist_from_nominal': dists,
        'mean_scenario': nominal_scenario
    }

if __name__ == "__main__":
    # Test with dummy data
    test_mu = [10, 20, 30]
    test_sigma = [2, 3, 4]
    data = generate_scenarios(test_mu, test_sigma, num_scenarios=5)
    
    print("Scenarios shape:", data['scenarios'].shape)
    print("Sample Scenario 0:\n", data['scenarios'][0])
    print("Distances:", data['dist_from_nominal'])
