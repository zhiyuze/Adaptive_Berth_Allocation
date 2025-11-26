import os
import sys
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import importlib.util

# Add root directory to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(root_dir)

import config_params as config

# Import Optimization Modules dynamically
# 6.1_scenario_generation.py
spec_gen = importlib.util.spec_from_file_location("scenario_generation", os.path.join(root_dir, "Research_and_Training", "06_Scripts_Execution", "6.1_scenario_generation.py"))
scenario_generation = importlib.util.module_from_spec(spec_gen)
spec_gen.loader.exec_module(scenario_generation)
generate_scenarios = scenario_generation.generate_scenarios

# 6.2_benders_optimizer.py
spec_opt = importlib.util.spec_from_file_location("benders_optimizer", os.path.join(root_dir, "Research_and_Training", "06_Scripts_Execution", "6.2_benders_optimizer.py"))
benders_optimizer = importlib.util.module_from_spec(spec_opt)
spec_opt.loader.exec_module(benders_optimizer)
solve_benders_dro = benders_optimizer.solve_benders_dro

class BerthAllocationEnv(gym.Env):
    """
    Custom Environment for Adaptive Berth Allocation using SAC and Benders DRO.
    """
    metadata = {'render.modes': ['human']}

    def __init__(self):
        super(BerthAllocationEnv, self).__init__()
        
        self.num_berths = config.NUM_BERTHS
        
        # Define Action Space
        # [alpha, rho]
        # alpha: Cost trade-off coefficient [0.5, 1.0]
        # rho: Robustness budget [0.01, 0.5]
        self.action_space = spaces.Box(
            low=np.array([0.5, 0.01]), 
            high=np.array([1.0, 0.5]), 
            dtype=np.float32
        )
        
        # Define Observation Space (8D)
        # [0]: Avg Uncertainty (Avg Sigma^2)
        # [1]: Max Uncertainty (Max Sigma^2)
        # [2]: Anchorage Queue Load (Normalized)
        # [3-7]: Berth Status (Binary, 5 berths)
        self.observation_space = spaces.Box(
            low=0, 
            high=np.inf, 
            shape=(8,), 
            dtype=np.float32
        )
        
        # Internal State
        self.current_step = 0
        self.max_steps = 50 # Steps per episode
        
        # Simulation State
        self.berth_occupancy = np.zeros(self.num_berths)
        self.anchorage_queue = 0
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_step = 0
        self.berth_occupancy = np.zeros(self.num_berths)
        self.anchorage_queue = 0
        
        # Generate initial ship data
        self._generate_new_ship_batch()
        
        return self._get_observation(), {}
        
    def step(self, action):
        alpha = float(action[0])
        rho = float(action[1])
        
        # 1. Generate Scenarios based on current ship predictions
        # Get mu and sigma from current batch
        mu = self.current_batch_mu
        sigma = self.current_batch_sigma
        
        scenarios_data = generate_scenarios(mu, sigma, num_scenarios=config.NUM_SCENARIOS)
        
        # 2. Solve Optimization Problem (Benders DRO)
        try:
            final_cost, allocation_x = solve_benders_dro(alpha, rho, scenarios_data)
        except Exception as e:
            print(f"Optimization failed: {e}")
            final_cost = 10000.0 # Penalty
            allocation_x = None
            
        # 3. Calculate Reward
        # Reward is negative cost. 
        # Scale it to be in a reasonable range for RL (e.g., around 0-10 or -10 to 0)
        # Raw cost is in minutes (e.g. 30-100). 
        reward = -1.0 * final_cost / 10.0 
        
        # 4. Update Simulation State
        if allocation_x is not None:
            # Update berth occupancy based on allocation
            # If a berth is assigned a ship, it becomes occupied (1)
            # In a real sim, we would track time. Here we simplify.
            # Reset occupancy first (assuming batch processing)
            self.berth_occupancy = np.zeros(self.num_berths)
            for i in range(len(mu)):
                for k in range(self.num_berths):
                    if allocation_x[i, k] > 0.5:
                        self.berth_occupancy[k] = 1
                        
        # Simulate Queue: Randomly add/remove ships
        self.anchorage_queue = max(0, self.anchorage_queue + np.random.randint(-2, 3))
        
        # Advance Step
        self.current_step += 1
        self._generate_new_ship_batch() # New ships for next decision
        
        terminated = False
        truncated = False
        if self.current_step >= self.max_steps:
            terminated = True
            
        info = {
            "final_cost": final_cost,
            "alpha": alpha,
            "rho": rho
        }
        
        return self._get_observation(), reward, terminated, truncated, info
        
    def _get_observation(self):
        # [0]: Avg Uncertainty
        avg_sigma2 = np.mean(np.array(self.current_batch_sigma)**2)
        
        # [1]: Max Uncertainty
        max_sigma2 = np.max(np.array(self.current_batch_sigma)**2)
        
        # [2]: Anchorage Queue Load (Normalized, assume max 20)
        queue_load = min(1.0, self.anchorage_queue / 20.0)
        
        # [3-7]: Berth Status
        # Ensure berth_occupancy has length 5 (pad if needed)
        berth_status = np.zeros(5)
        berth_status[:self.num_berths] = self.berth_occupancy[:5]
        
        obs = np.concatenate(([avg_sigma2, max_sigma2, queue_load], berth_status))
        return obs.astype(np.float32)
        
    def _generate_new_ship_batch(self):
        """Simulate incoming ships with Crossformer predictions."""
        # Random number of ships: 3 to 8
        num_ships = np.random.randint(3, 9)
        
        # Simulate Predictions
        # Arrival Time Mu: Relative to now, e.g., 10 to 120 mins
        self.current_batch_mu = np.random.uniform(10, 120, num_ships)
        
        # Uncertainty Sigma: 2 to 15 mins
        # Higher uncertainty for further arrivals?
        self.current_batch_sigma = np.random.uniform(2, 15, num_ships)
        
        # Update queue if needed (simplified)
        self.anchorage_queue += num_ships
