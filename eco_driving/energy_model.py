import numpy as np
from dataclasses import dataclass

@dataclass
class VehicleParams:
    m: float = 1500.0       # vehicle mass (kg)
    Cd: float = 0.28        # drag coefficient
    A: float = 2.2          # frontal area (m^2)
    rho: float = 1.225      # air density (kg/m^3)
    f_r: float = 0.015      # rolling resistance coefficient
    g: float = 9.81         # gravity (m/s^2)
    Iw: float = 4.0         # wheel moment of inertia (kg*m^2/wheel)
    Im: float = 0.1         # motor moment of inertia (kg*m^2)
    r: float = 0.3          # tire radius (m)
    ig: float = 8.0         # transmission ratio
    eta_dt: float = 0.95    # drivetrain efficiency
    P_aux: float = 1500.0   # auxiliary power (W)

class EnergyConsumptionModel:
    """
    Model-driven backward energy consumption model for Electric Vehicles.
    Ref: "Energy-Efficient Route and Velocity Planning for Electric Vehicles".
    """
    def __init__(self, params: VehicleParams = None):
        self.params = params or VehicleParams()
        
        # Empirical coefficients for Ppt_loss
        # X = [Tm, omega_w]
        # Ppt_loss = XAX^T + BX^T + Pidle for traction
        # Ppt_loss = XCX^T + beta*|omega_w|*|Tm| + Pidle for regen
        self.A_mat = np.array([[0.001, 0.0], [0.0, 0.0001]])
        self.B_vec = np.array([0.1, 0.1])
        self.C_mat = np.array([[0.001, 0.0], [0.0, 0.0001]])
        self.beta = 0.05
        
        # Pidle = v^T D v + E^T v
        self.D_mat = np.array([[0.02]])
        self.E_vec = np.array([5.0])
        
        self.residual_compensator = GAResidualCompensator()
        
    def calculate_power(self, v_arr, a_arr, gradient_arr=None, v_wind=0.0):
        """
        Calculate instantaneous power consumption (W) over a trajectory.
        v_arr: velocity array (m/s)
        a_arr: acceleration array (m/s^2)
        gradient_arr: road gradient angle array (rad)
        v_wind: wind speed (m/s)
        
        Returns power (W) array.
        """
        v_arr = np.asarray(v_arr)
        a_arr = np.asarray(a_arr)
        if gradient_arr is None:
            gradient_arr = np.zeros_like(v_arr)
        gradient_arr = np.asarray(gradient_arr)
            
        p = self.params
        
        # Tractive force Fw
        Fr = p.f_r * p.m * p.g * np.cos(gradient_arr)
        Fae = 0.5 * p.rho * p.Cd * p.A * (v_arr - v_wind)**2
        Fg = p.m * p.g * np.sin(gradient_arr)
        
        eq_mass = p.m + 4 * p.Iw / (p.r**2) + p.Im * (p.ig**2) / (p.r**2)
        Fm = eq_mass * a_arr
        
        Fw = Fr + Fae + Fg + Fm
        
        # Wheel rotational speed and motor torque
        omega_w = v_arr / p.r
        Tm = Fw * p.r / p.ig
        
        # Pidle
        Pidle = self.D_mat[0,0] * (v_arr**2) + self.E_vec[0] * v_arr
        
        # Ppt_loss
        Ppt_loss = np.zeros_like(v_arr)
        
        # Traction mode mask
        traction_mask = (Fw >= 0)
        regen_mask = ~traction_mask
        
        # Traction
        Tm_tr = Tm[traction_mask]
        omega_w_tr = omega_w[traction_mask]
        if len(Tm_tr) > 0:
            X_tr = np.vstack([Tm_tr, omega_w_tr]).T
            quad_tr = np.sum((X_tr @ self.A_mat) * X_tr, axis=1)
            lin_tr = X_tr @ self.B_vec
            Ppt_loss[traction_mask] = quad_tr + lin_tr + Pidle[traction_mask]
            
        # Regen (simplified, actual model depends on precise empirical coeff)
        Tm_reg = Tm[regen_mask]
        omega_w_reg = omega_w[regen_mask]
        if len(Tm_reg) > 0:
            X_reg = np.vstack([Tm_reg, omega_w_reg]).T
            quad_reg = np.sum((X_reg @ self.C_mat) * X_reg, axis=1)
            cross_reg = self.beta * np.abs(omega_w_reg) * np.abs(Tm_reg)
            Ppt_loss[regen_mask] = quad_reg + cross_reg + Pidle[regen_mask]
            
        # Total power
        Pbat = Fw * v_arr + Ppt_loss + p.P_aux
        
        # Apply GA residual compensation
        Pbat = self.residual_compensator.apply_compensation(v_arr, gradient_arr, Pbat)
        
        return Pbat
        
    def calculate_energy(self, v_arr, a_arr, dt_arr, gradient_arr=None, v_wind=0.0):
        """
        Calculate total energy (Joules) over the trajectory.
        dt_arr: time step array (s)
        """
        Pbat = self.calculate_power(v_arr, a_arr, gradient_arr, v_wind)
        energy_j = Pbat * dt_arr
        return np.sum(energy_j)


class GAResidualCompensator:
    """
    GA-based error correction model from the paper.
    Clusters scenarios based on velocity and road gradient, applying error correction coefficients.
    """
    def __init__(self):
        # Simulated coefficients derived from GA
        self.correction_factors = {
            'cluster_low_speed': 1.05,
            'cluster_mid_speed': 1.02,
            'cluster_high_speed': 0.98
        }
    
    def apply_compensation(self, v_arr, gradient_arr, base_power):
        compensated_power = np.copy(base_power)
        # Simplified clustering for generic road driving
        mask_low = v_arr < 8.33 # < 30km/h
        mask_mid = (v_arr >= 8.33) & (v_arr < 16.6)
        mask_high = v_arr >= 16.6
        
        compensated_power[mask_low] *= self.correction_factors['cluster_low_speed']
        compensated_power[mask_mid] *= self.correction_factors['cluster_mid_speed']
        compensated_power[mask_high] *= self.correction_factors['cluster_high_speed']
        
        return compensated_power
