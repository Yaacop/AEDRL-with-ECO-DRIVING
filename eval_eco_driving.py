import argparse
import importlib
import os
import torch
import numpy as np
from rl4co.envs import get_env
from rl4co.tasks.eval import evaluate_policy
from eco_driving.energy_model import EnergyConsumptionModel
from eco_driving.mh_astar import RoadNetwork, MultiHeuristicAStar
from eco_driving.velocity_planner import VelocityPlanner
from tqdm.auto import tqdm

def create_synthetic_road_network(start_loc, end_loc, num_nodes=5):
    """
    Creates a synthetic micro road network between two macro nodes for demonstration.
    """
    network = RoadNetwork()
    
    # Direct line interpolation
    for i in range(num_nodes):
        alpha = i / (num_nodes - 1)
        x = start_loc[0] + alpha * (end_loc[0] - start_loc[0])
        y = start_loc[1] + alpha * (end_loc[1] - start_loc[1])
        # Random elevation between 0 and 10 to simulate hills
        elevation = np.random.uniform(0.0, 10.0) 
        network.add_node(i, x, y, elevation)
        
    for i in range(num_nodes - 1):
        # Assign random speed limit between 30 and 80 km/h (8.33 to 22.22 m/s)
        speed_limit = np.random.uniform(8.33, 22.22)
        # Random congestion coefficient
        congestion = np.random.uniform(0.3, 1.0)
        
        network.add_edge(i, i+1, speed_limit, congestion)
        
    return network

def run_eco_driving_pipeline(opts, dataset=None):
    print("Loading RL4CO EVRP Model...")
    env = get_env(opts.problem, generator_params=opts.generator_params)
    if dataset is None:
        dataset = env.dataset(filename=opts.data_path)
    dataset.data_len = min(opts.num_instances, len(dataset))
    
    model_root = importlib.import_module("rl4co.models.zoo")
    model_cls = getattr(model_root, opts.model)
    
    if os.path.exists(opts.ckpt_path):
        model = model_cls.load_from_checkpoint(opts.ckpt_path, load_baseline=False)
        model = model.to(opts.device)
        policy = model.policy
    else:
        print(f"Warning: Checkpoint not found at {opts.ckpt_path}. Using untrained policy for demonstration.")
        model = model_cls(env=env)
        model = model.to(opts.device)
        policy = model.policy
        
    print("1. Strategic Optimization Phase (Generating Node Sequences)...")
    rl_result = evaluate_policy(
        env=env,
        policy=policy,
        dataset=dataset,
        method="greedy",
        auto_batch_size=False,
        batch_size=1
    )
    
    actions = rl_result["actions"].numpy()
    
    print("\n2. Tactical and Operational Phase (Eco-Routing & Eco-Coaching)...")
    energy_model = EnergyConsumptionModel()
    velocity_planner = VelocityPlanner(energy_model)
    
    batch_idx = 0
    if len(actions.shape) == 1:
        route = actions
    else:
        route = actions[batch_idx]
    
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, collate_fn=dataset.collate_fn)
    td = next(iter(dataloader))
    td = env.reset(td)
    
    locs = td["locs"][0].cpu().numpy() # [N+1+S, 2] array
    
    total_energy_kwh = 0.0
    total_time_s = 0.0
    
    print(f"Executing route for {len(route)} waypoints...")
    for i in tqdm(range(len(route) - 1), desc="Processing Route Segments"):
        u = route[i]
        v = route[i+1]
        
        if u == v:
            continue
            
        start_loc = locs[u]
        end_loc = locs[v]
        
        # Scale locations from [0, 1] up to practical meters (e.g. 10km grid)
        SCALE_FACTOR = 10000.0  
        start_loc_m = start_loc * SCALE_FACTOR
        end_loc_m = end_loc * SCALE_FACTOR
        
        # a. Eco-Routing (MH-A*)
        network = create_synthetic_road_network(start_loc_m, end_loc_m, num_nodes=5)
        astar = MultiHeuristicAStar(network, energy_model)
        
        # The start node is 0, end node is num_nodes-1
        path, est_segment_energy = astar.plan_route(0, 4)
        
        # b. Eco-Coaching (Velocity Planning)
        # We optimize velocity over the segment
        target_distance = np.linalg.norm(end_loc_m - start_loc_m)
        v_macro = network.edges[0][0].speed_limit * network.edges[0][0].congestion_coeff
        
        try:
            a_opt, v_opt, s_opt = velocity_planner.plan_velocity(
                v_start=0.0, 
                v_target=0.0, 
                target_distance=target_distance, 
                v_macro=v_macro,
                N_steps=10, 
                dt=1.0, 
            )
            
            # Calculate power consumption profile for this segment
            P_profile = energy_model.calculate_power(v_opt, a_opt)
            segment_energy_j = np.sum(P_profile * 1.0) # dt = 1.0
            
            total_energy_kwh += segment_energy_j / 3.6e6
            total_time_s += len(v_opt) * 1.0
            
        except Exception as e:
            # Fallback if solver fails
            fallback_time = target_distance / max(v_macro, 1.0)
            fallback_energy = est_segment_energy
            total_time_s += fallback_time
            total_energy_kwh += fallback_energy / 3.6e6

    print("\n=== Hierarchical Eco-Driving Framework Results ===")
    print(f"Total Travel Time: {total_time_s:.2f} s")
    print(f"Total Energy Consumption: {total_energy_kwh:.4f} kWh")
    print(f"Average Speed: {(total_time_s > 0 and (np.linalg.norm(locs[route[-1]] - locs[route[0]]) * SCALE_FACTOR / total_time_s) or 0.0):.2f} m/s")
    print("==================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", type=str, default="evrp", help="Problem to solve")
    parser.add_argument("--generator-params", type=dict, default={"num_loc": 20}, help="Params")
    # Using existing random or test file path if available
    parser.add_argument("--data-path", type=str, default="data/evrp/test_data.npz", help="Dataset path")
    parser.add_argument("--model", type=str, default="AttentionModel", help="Model")
    parser.add_argument("--ckpt-path", type=str, default=r"E:\rp_project\AEDRL-main\logs\test\runs\2025-12-08_09-27-08\checkpoints\last.ckpt", help="Checkpoint")
    parser.add_argument("--device", type=str, default="cpu", help="Device")
    parser.add_argument("--num-instances", type=int, default=1, help="Instances to test")
    
    opts = parser.parse_args()
    
    # We will generate a quick synthetic dataset if file doesn't exist
    if not os.path.exists(opts.data_path):
        print(f"Data file {opts.data_path} not found. Generating synthetic test data...")
        env = get_env(opts.problem, generator_params=opts.generator_params)
        dataset = env.dataset(batch_size=[1])
    else:
        dataset = None
        
    run_eco_driving_pipeline(opts, dataset)
