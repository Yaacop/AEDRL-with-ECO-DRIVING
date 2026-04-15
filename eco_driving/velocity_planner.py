import numpy as np
from scipy.optimize import minimize
from .energy_model import EnergyConsumptionModel

class VelocityPlanner:
    """
    Convex Optimization based Velocity Planner (Eco-coaching).
    """
    def __init__(self, energy_model: EnergyConsumptionModel):
        self.model = energy_model
        # Weights for cost function (Eq. 16)
        self.w_kp = 1.0     # Energy consumption weight
        self.w_kv = 0.1     # Macro traffic speed deviation weight
        
        # Vehicle bounds
        self.a_min = -3.0   # max deceleration (m/s^2)
        self.a_max = 2.0    # max acceleration (m/s^2)
        self.v_min = 0.0    # min speed (m/s)
        self.v_max = 30.0   # max speed (m/s)
        
    def plan_velocity(self, v_start: float, v_target: float, target_distance: float, 
                      v_macro: float, N_steps: int = 10, dt: float = 1.0, gradient: float = 0.0):
        """
        Plans velocity profile given distance, macro speed, and discretizations.
        In this context, optimize acceleration profile: a = [a_0, a_1, ..., a_{N-1}]
        
        v_{i+1} = v_i + a_i * dt
        s_{i+1} = s_i + v_i * dt + 0.5 * a_i * dt^2
        """
        
        # Initial guess: Constant acceleration that reaches the target velocity exactly at N_steps
        # Or just simply zero acceleration as a start if v_start == v_target
        a_initial = np.zeros(N_steps)
        if N_steps > 0:
            avg_a = (v_target - v_start) / (N_steps * dt)
            a_initial[:] = avg_a
            
        def compute_states(a_seq):
            v_seq = np.zeros(N_steps)
            s_seq = np.zeros(N_steps)
            v_curr = v_start
            s_curr = 0.0
            for i in range(N_steps):
                v_seq[i] = v_curr
                s_seq[i] = s_curr
                s_curr += v_curr * dt + 0.5 * a_seq[i] * (dt**2)
                v_curr += a_seq[i] * dt
            return v_seq, s_seq, v_curr, s_curr

        def objective(a_seq):
            v_seq, _, _, _ = compute_states(a_seq)
            # Power evaluation
            # Using our model
            grad_seq = np.full(N_steps, gradient)
            power_seq = self.model.calculate_power(v_seq, a_seq, grad_seq)
            
            # Energy cost
            energy_cost = np.sum(power_seq * dt)
            
            # Speed deviation penalty
            deviation_cost = np.sum((v_seq - v_macro)**2 * dt)
            
            return self.w_kp * energy_cost + self.w_kv * deviation_cost

        def terminal_velocity_constraint(a_seq):
            # End velocity should be v_target
            _, _, v_end, _ = compute_states(a_seq)
            return v_end - v_target

        def terminal_distance_constraint(a_seq):
            # End distance should be target_distance
            _, _, _, s_end = compute_states(a_seq)
            return s_end - target_distance
            
        def idm_velocity_upper_bound(a_seq):
            v_seq, _, _, _ = compute_states(a_seq)
            # v <= v_max
            return self.v_max - v_seq
            
        def idm_velocity_lower_bound(a_seq):
            v_seq, _, _, _ = compute_states(a_seq)
            # v >= v_min
            return v_seq - self.v_min

        constraints = [
            {'type': 'eq', 'fun': terminal_velocity_constraint},
            # Note: For strict distance targeting, equality constraint might be too tight.
            # Using inequality constraint to say we must reach at least target_distance
            {'type': 'eq', 'fun': terminal_distance_constraint},
            {'type': 'ineq', 'fun': idm_velocity_upper_bound},
            {'type': 'ineq', 'fun': idm_velocity_lower_bound}
        ]
        
        bounds = [(self.a_min, self.a_max)] * N_steps
        
        # Optimize
        res = minimize(
            objective,
            x0=a_initial,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'disp': False, 'maxiter': 100}
        )
        
        # Recover optimal trajectory
        a_opt = res.x
        v_opt, s_opt, v_end, s_end = compute_states(a_opt)
        
        return a_opt, v_opt, s_opt
