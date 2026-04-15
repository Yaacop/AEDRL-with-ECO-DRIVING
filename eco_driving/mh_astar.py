import heapq
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Tuple
from .energy_model import EnergyConsumptionModel, VehicleParams

@dataclass
class Node:
    id: int
    x: float
    y: float
    elevation: float

@dataclass
class Edge:
    u: int
    v: int
    length: float
    speed_limit: float  # Macro traffic speed v_mi
    congestion_coeff: float  # di from the paper
    gradient: float

class RoadNetwork:
    """
    Graph representation of the micro-scale road network.
    """
    def __init__(self):
        self.nodes: Dict[int, Node] = {}
        self.edges: Dict[int, List[Edge]] = {}
        
    def add_node(self, node_id: int, x: float, y: float, elevation: float = 0.0):
        self.nodes[node_id] = Node(node_id, x, y, elevation)
        if node_id not in self.edges:
            self.edges[node_id] = []
            
    def add_edge(self, u: int, v: int, speed_limit: float, congestion_coeff: float):
        n1 = self.nodes[u]
        n2 = self.nodes[v]
        dx = n2.x - n1.x
        dy = n2.y - n1.y
        length = np.sqrt(dx**2 + dy**2)
        
        # Calculate gradient (simplified)
        dz = n2.elevation - n1.elevation
        if length > 0:
            gradient = np.arctan(dz / length)
        else:
            gradient = 0.0
            
        edge = Edge(u, v, length, speed_limit, congestion_coeff, gradient)
        self.edges[u].append(edge)


class MultiHeuristicAStar:
    """
    Multi-Heuristic A* algorithm for Energy-Efficient Eco-Routing.
    """
    def __init__(self, network: RoadNetwork, energy_model: EnergyConsumptionModel):
        self.network = network
        self.model = energy_model
        # Typical speeds in different traffic scenarios (congestion to trunk roads)
        self.v_m_candidates = [8.33, 11.11, 16.67, 22.22] # 30, 40, 60, 80 km/h
        
    def heuristic(self, current_node: Node, target_node: Node) -> float:
        """
        Calculates the multi-heuristic estimated cost h(n, t)
        """
        dx = target_node.x - current_node.x
        dy = target_node.y - current_node.y
        l_nt = np.sqrt(dx**2 + dy**2)
        
        p = self.model.params
        best_h = float('inf')
        
        # Equation 13: h(n,t) = fr*m*g*l + 1/2*rho*A*Cd*vm^2*l
        for vm in self.v_m_candidates:
            h_val = p.f_r * p.m * p.g * l_nt + 0.5 * p.rho * p.A * p.Cd * (vm**2) * l_nt
            if h_val < best_h:
                best_h = h_val
                
        return best_h

    def potential(self, node: Node) -> float:
        """
        Potential function to address negative edge costs.
        pot(n) = m * g * h(n)
        """
        p = self.model.params
        return p.m * p.g * node.elevation

    def compute_edge_cost(self, edge: Edge, target_node: Node) -> float:
        """
        Compute corrected edge cost using energy model and potential function.
        g_bar(w) = g(w) + pot(n_i) - pot(n_i+1)
        """
        v_macro = edge.speed_limit * edge.congestion_coeff
        # Avoid zero velocity
        v_macro = max(v_macro, 1.0)
        
        # Approximate acceleration as 0 for steady driving
        a = 0.0
        
        dt = edge.length / v_macro
        
        # Calculate instantaneous power using model
        # Using scalar conversion directly
        v_arr = np.array([v_macro])
        a_arr = np.array([a])
        grad_arr = np.array([edge.gradient])
        
        power = self.model.calculate_power(v_arr, a_arr, grad_arr)
        
        # Original cost
        g_w = power[0] * dt
        
        # Potential correction
        pot_u = self.potential(self.network.nodes[edge.u])
        pot_v = self.potential(self.network.nodes[edge.v])
        
        g_bar = g_w + pot_u - pot_v
        
        # Cost can still be negative if regen > potential drop, 
        # but in standard A* we typically clamp or use Bellman-Ford if it's strictly negative cycles.
        # Since we use potential bounds, we assume it's valid for MH-A*
        return max(g_bar, 0.0) # Clamp to zero to ensure A* validity 
        
    def plan_route(self, start_id: int, target_id: int) -> Tuple[List[int], float]:
        """
        Plans the energy-efficient route.
        Returns: Tuple of (path_node_ids, total_energy_cost)
        """
        start_node = self.network.nodes[start_id]
        target_node = self.network.nodes[target_id]
        
        open_set = []
        heapq.heappush(open_set, (0.0, start_id))
        
        came_from = {}
        g_score = {node_id: float('inf') for node_id in self.network.nodes}
        g_score[start_id] = 0.0
        
        f_score = {node_id: float('inf') for node_id in self.network.nodes}
        f_score[start_id] = self.heuristic(start_node, target_node)
        
        while open_set:
            _, current_id = heapq.heappop(open_set)
            
            if current_id == target_id:
                # Reconstruct path
                path = []
                curr = current_id
                while curr in came_from:
                    path.append(curr)
                    curr = came_from[curr]
                path.append(start_id)
                path.reverse()
                
                # Recover total uncorrected energy cost
                total_energy = 0.0
                for i in range(len(path)-1):
                    u = path[i]
                    v = path[i+1]
                    for edge in self.network.edges[u]:
                        if edge.v == v:
                            v_macro = max(edge.speed_limit * edge.congestion_coeff, 1.0)
                            dt = edge.length / v_macro
                            power = self.model.calculate_power([v_macro], [0.0], [edge.gradient])[0]
                            total_energy += power * dt
                            break
                            
                return path, total_energy
                
            current_node = self.network.nodes[current_id]
            for edge in self.network.edges[current_id]:
                neighbor_id = edge.v
                neighbor_node = self.network.nodes[neighbor_id]
                
                tentative_g = g_score[current_id] + self.compute_edge_cost(edge, target_node)
                
                if tentative_g < g_score[neighbor_id]:
                    came_from[neighbor_id] = current_id
                    g_score[neighbor_id] = tentative_g
                    f_score[neighbor_id] = tentative_g + self.heuristic(neighbor_node, target_node)
                    heapq.heappush(open_set, (f_score[neighbor_id], neighbor_id))
                    
        return [], 0.0 # Path not found
