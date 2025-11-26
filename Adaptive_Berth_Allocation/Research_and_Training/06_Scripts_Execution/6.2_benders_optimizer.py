import os
import sys
import time
import numpy as np
import gurobipy as gp
from gurobipy import GRB                                                       
import importlib.util

# Add root directory
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(root_dir)

import config_params as config

# Import 6.1_scenario_generation dynamically
spec = importlib.util.spec_from_file_location("scenario_generation", os.path.join(current_dir, "6.1_scenario_generation.py"))
scenario_generation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scenario_generation)
generate_scenarios = scenario_generation.generate_scenarios

class PureEfficiencyOptimizer:
    """
    Deterministic MIP optimizer to find a high-efficiency initial solution.
    Minimizes Total Completion Time + Total Waiting Time based on mean values.
    """
    def __init__(self, num_ships, num_berths):
        self.num_ships = num_ships
        self.num_berths = num_berths
        self.M = 10000 # Big M
        
    def solve_deterministic(self, mu_arrival, service_avg):
        """
        Solve the deterministic Berth Allocation Problem.
        Args:
            mu_arrival: Mean arrival times [num_ships]
            service_avg: Average service time (scalar or list)
        Returns:
            x_sol: Binary allocation matrix [num_ships, num_berths]
        """
        m = gp.Model("PureEfficiency")
        m.setParam('OutputFlag', 0)
        
        # Variables
        # x[i, k] = 1 if ship i assigned to berth k
        x = m.addVars(self.num_ships, self.num_berths, vtype=GRB.BINARY, name="x")
        
        # y[i, j] = 1 if ship i is processed before ship j (on the same berth)
        y = m.addVars(self.num_ships, self.num_ships, vtype=GRB.BINARY, name="y")
        
        # s[i] = start time of ship i
        s = m.addVars(self.num_ships, vtype=GRB.CONTINUOUS, lb=0, name="s")
        
        # c[i] = completion time of ship i
        c = m.addVars(self.num_ships, vtype=GRB.CONTINUOUS, lb=0, name="c")
        
        # Parameters
        if np.isscalar(service_avg):
            dur = [service_avg] * self.num_ships
        else:
            dur = service_avg
            
        # Objective: Min Sum (Completion Time - Arrival Time) + (Start Time - Arrival Time)
        # i.e. Min Turnaround Time + Waiting Time
        # Or just Min Completion Time sum? Let's use Turnaround Time.
        obj = gp.quicksum(c[i] - mu_arrival[i] for i in range(self.num_ships))
        m.setObjective(obj, GRB.MINIMIZE)
        
        # Constraints
        
        # 1. Every ship assigned to exactly one berth
        m.addConstrs((x.sum(i, '*') == 1 for i in range(self.num_ships)), "Assign")
        
        # 2. Time windows
        # s[i] >= arrival[i]
        m.addConstrs((s[i] >= mu_arrival[i] for i in range(self.num_ships)), "Arrival")
        
        # c[i] = s[i] + duration
        m.addConstrs((c[i] == s[i] + dur[i] for i in range(self.num_ships)), "Completion")
        
        # 3. Non-overlapping on same berth
        # If i and j are on berth k, and i before j, then s[j] >= c[i]
        # s[j] >= c[i] - M(1 - y[i,j]) - M(2 - x[i,k] - x[j,k]) ... too complex
        # Standard formulation:
        # s[j] >= c[i] - M(1 - y[i,j]) - M(1 - z_same_berth)
        # Let's use a simpler pair-wise constraint valid for all k
        # If x[i,k] and x[j,k] are both 1, then either y[i,j]=1 or y[j,i]=1
        
        for i in range(self.num_ships):
            for j in range(i + 1, self.num_ships):
                # If on same berth
                # s[j] >= c[i] - M(3 - x[i,k] - x[j,k] - y[i,j])
                for k in range(self.num_berths):
                    m.addConstr(s[j] >= c[i] - self.M * (3 - x[i,k] - x[j,k] - y[i,j]))
                    m.addConstr(s[i] >= c[j] - self.M * (3 - x[i,k] - x[j,k] - (1-y[i,j])))
                    
        m.optimize()
        
        if m.status == GRB.OPTIMAL:
            x_sol = np.zeros((self.num_ships, self.num_berths))
            for i in range(self.num_ships):
                for k in range(self.num_berths):
                    if x[i, k].X > 0.5:
                        x_sol[i, k] = 1
            return x_sol, m.objVal
        else:
            print("Deterministic MIP Infeasible or Unbounded")
            return None, float('inf')

class BendersDRO:
    def __init__(self, alpha, rho, scenarios_data, num_ships, num_berths):
        self.alpha = alpha
        self.rho = rho
        self.scenarios = scenarios_data['scenarios'] # [N, ships, 2]
        self.dist_from_nominal = scenarios_data['dist_from_nominal'] # [N]
        self.num_scenarios = len(self.scenarios)
        self.num_ships = num_ships
        self.num_berths = num_berths
        
        self.M = 10000
        
        # Pre-calculate base costs? No, BaseCost depends on x.
        # We need a model for BaseCost in MP.
        # To keep MP simple, we can use the Deterministic model logic for BaseCost
        # OR we approximate BaseCost using the Mean Scenario.
        self.mean_scenario = scenarios_data['mean_scenario']
        
    def build_master_problem(self):
        """Build the Master Problem (MIP)."""
        m = gp.Model("MasterProblem")
        m.setParam('OutputFlag', 0)
        m.setParam('LazyConstraints', 1)
        
        # Variables
        self.x = m.addVars(self.num_ships, self.num_berths, vtype=GRB.BINARY, name="x")
        self.theta = m.addVar(lb=0, vtype=GRB.CONTINUOUS, name="theta")
        
        # Base Cost Variables (Deterministic approximation)
        # We need to model the scheduling for the Base Cost (Mean Scenario)
        # Re-using the logic from PureEfficiencyOptimizer inside MP
        self.y = m.addVars(self.num_ships, self.num_ships, vtype=GRB.BINARY, name="y")
        self.s = m.addVars(self.num_ships, vtype=GRB.CONTINUOUS, lb=0, name="s")
        self.c = m.addVars(self.num_ships, vtype=GRB.CONTINUOUS, lb=0, name="c")
        
        # Constraints for Base Cost (Mean Scenario)
        mu_arrival = self.mean_scenario[:, 0]
        dur = self.mean_scenario[:, 1]
        
        m.addConstrs((self.x.sum(i, '*') == 1 for i in range(self.num_ships)), "Assign")
        m.addConstrs((self.s[i] >= mu_arrival[i] for i in range(self.num_ships)), "Arrival")
        m.addConstrs((self.c[i] == self.s[i] + dur[i] for i in range(self.num_ships)), "Completion")
        
        for i in range(self.num_ships):
            for j in range(i + 1, self.num_ships):
                for k in range(self.num_berths):
                    m.addConstr(self.s[j] >= self.c[i] - self.M * (3 - self.x[i,k] - self.x[j,k] - self.y[i,j]))
                    m.addConstr(self.s[i] >= self.c[j] - self.M * (3 - self.x[i,k] - self.x[j,k] - (1-self.y[i,j])))
        
        # Objective
        # BaseCost = Sum (C_i - Arr_i)
        base_cost = gp.quicksum(self.c[i] - mu_arrival[i] for i in range(self.num_ships))
        
        # Total Objective
        m.setObjective(self.alpha * base_cost + (1 - self.alpha) * self.theta, GRB.MINIMIZE)
        
        self.mp_model = m
        
    def solve_subproblem(self, x_val):
        """
        Solve the Subproblem:
        1. Calculate Cascading Delay for each scenario (FCFS).
        2. Solve DRO LP to find worst-case probability.
        """
        # 1. Calculate Costs for each scenario
        scenario_costs = []
        
        # Convert x_val to berth lists
        berth_allocations = {k: [] for k in range(self.num_berths)}
        for i in range(self.num_ships):
            for k in range(self.num_berths):
                if x_val[i, k] > 0.5:
                    berth_allocations[k].append(i)
                    
        for n in range(self.num_scenarios):
            arr_times = self.scenarios[n, :, 0]
            serv_times = self.scenarios[n, :, 1]
            
            total_delay = 0
            
            for k in range(self.num_berths):
                ships_on_berth = berth_allocations[k]
                if not ships_on_berth:
                    continue
                
                # Sort by arrival time (FCFS)
                # If arrival times are same, sort by ID
                ships_on_berth.sort(key=lambda idx: arr_times[idx])
                
                current_time = 0
                for ship_idx in ships_on_berth:
                    arrival = arr_times[ship_idx]
                    start = max(arrival, current_time)
                    finish = start + serv_times[ship_idx]
                    
                    # Delay = Finish - Arrival (Turnaround)
                    # Or Delay = Start - Arrival (Waiting)
                    # User prompt said "DelayCost ... actual completion time deviation"
                    # Let's use Turnaround Time as the cost metric to match MP
                    cost = finish - arrival
                    total_delay += cost
                    
                    current_time = finish
            
            scenario_costs.append(total_delay)
            
        scenario_costs = np.array(scenario_costs)
        
        # 2. Solve DRO LP
        # Max sum(p_n * cost_n)
        # s.t. sum(p_n) = 1
        #      sum(p_n * d_n) <= rho
        #      0 <= p_n <= 1
        
        lp = gp.Model("Subproblem_DRO")
        lp.setParam('OutputFlag', 0)
        
        p = lp.addVars(self.num_scenarios, lb=0, ub=1, name="p")
        
        lp.setObjective(gp.quicksum(p[n] * scenario_costs[n] for n in range(self.num_scenarios)), GRB.MAXIMIZE)
        
        lp.addConstr(p.sum() == 1, "ProbSum")
        lp.addConstr(gp.quicksum(p[n] * self.dist_from_nominal[n] for n in range(self.num_scenarios)) <= self.rho, "Wasserstein")
        
        lp.optimize()
        
        if lp.status == GRB.OPTIMAL:
            worst_case_cost = lp.objVal
            return worst_case_cost, scenario_costs
        else:
            # If infeasible, it means rho is too small for the sampled scenarios
            print(f"Subproblem LP Status: {lp.status} (3=Infeasible)")
            # Check min distance
            min_dist = np.min(self.dist_from_nominal)
            print(f"Min Distance in scenarios: {min_dist:.2f}, Rho: {self.rho}")
            return float('inf'), scenario_costs

    def solve(self):
        # Step 0: Initial Solution
        print("Initializing with PureEfficiencyOptimizer...")
        pe_opt = PureEfficiencyOptimizer(self.num_ships, self.num_berths)
        mu_arrival = self.mean_scenario[:, 0]
        service_avg = self.mean_scenario[:, 1]
        x_init, init_cost = pe_opt.solve_deterministic(mu_arrival, service_avg)
        
        if x_init is None:
            print("Initialization failed.")
            return None, None
            
        print(f"Initial Base Cost: {init_cost:.2f}")
        
        # Build MP
        self.build_master_problem()
        
        # Warm start MP?
        for i in range(self.num_ships):
            for k in range(self.num_berths):
                if x_init[i, k] > 0.5:
                    self.x[i, k].Start = 1
                else:
                    self.x[i, k].Start = 0
                    
        # Benders Loop
        max_iters = 20
        epsilon = 1e-3
        
        best_x = x_init
        final_obj = float('inf')
        
        for iter in range(max_iters):
            # 1. Solve MP
            self.mp_model.optimize()
            
            if self.mp_model.status != GRB.OPTIMAL:
                print("Master Problem infeasible.")
                break
                
            mp_obj = self.mp_model.objVal
            theta_val = self.theta.X
            
            # Extract x
            x_current = np.zeros((self.num_ships, self.num_berths))
            for i in range(self.num_ships):
                for k in range(self.num_berths):
                    if self.x[i, k].X > 0.5:
                        x_current[i, k] = 1
                        
            # 2. Solve SP
            worst_case_cost, _ = self.solve_subproblem(x_current)
            
            # 3. Check Convergence
            # MP lower bound for robust cost is theta_val
            # SP value is actual robust cost Q(x)
            gap = worst_case_cost - theta_val
            
            print(f"Iter {iter+1}: MP_Obj={mp_obj:.2f}, Theta={theta_val:.2f}, SP_Cost={worst_case_cost:.2f}, Gap={gap:.2f}")
            
            if worst_case_cost == float('inf'):
                print("Subproblem infeasible (likely rho too small). Stopping.")
                break

            if gap <= epsilon:
                print("Converged.")
                best_x = x_current
                final_obj = self.alpha * (mp_obj - (1-self.alpha)*theta_val) + (1-self.alpha) * worst_case_cost
                break
            
            # 4. Add Cut
            cut_expr = gp.LinExpr()
            count_ones = 0
            for i in range(self.num_ships):
                for k in range(self.num_berths):
                    if x_current[i, k] > 0.5:
                        cut_expr += (1 - self.x[i, k])
                        count_ones += 1
            
            M_cut = worst_case_cost * 2
            
            self.mp_model.addConstr(self.theta >= worst_case_cost - M_cut * cut_expr, name=f"Cut_{iter}")
            
        return final_obj, best_x

def solve_benders_dro(alpha, rho, scenarios_data):
    """
    Wrapper function to solve Benders DRO.
    """
    num_ships = scenarios_data['scenarios'].shape[1]
    num_berths = config.NUM_BERTHS # Assuming global config
    
    optimizer = BendersDRO(alpha, rho, scenarios_data, num_ships, num_berths)
    final_cost, best_x = optimizer.solve()
    
    return final_cost, best_x

if __name__ == "__main__":
    # Test
    
    mu = [10, 20, 30]
    sigma = [2, 3, 4]
    config.NUM_BERTHS = 2
    config.SERVICE_TIME_MIN = 10
    config.SERVICE_TIME_MAX = 20
    
    data = generate_scenarios(mu, sigma, num_scenarios=5)
    
    # Increase rho to ensure feasibility for test
    cost, x = solve_benders_dro(alpha=0.5, rho=50.0, scenarios_data=data)
    print("Final Cost:", cost)
    print("Allocation:\n", x)
