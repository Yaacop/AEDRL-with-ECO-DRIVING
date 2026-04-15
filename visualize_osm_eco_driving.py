import os
import pickle
import numpy as np
import torch
import importlib
import argparse
from tqdm.auto import tqdm

try:
    import osmnx as ox
    import folium
    import matplotlib.pyplot as plt
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

from rl4co.envs import get_env
from rl4co.tasks.eval import evaluate_policy
from eco_driving.energy_model import EnergyConsumptionModel
from eco_driving.mh_astar import RoadNetwork, MultiHeuristicAStar
from eco_driving.velocity_planner import VelocityPlanner


def visualize_osm_pipeline(opts):
    if not HAS_PLOT:
        print("Please install osmnx, folium, and matplotlib to see visual results.")
        return
        
    print("1. Loading custom OSM EVRP data...")
    env = get_env(opts.problem, generator_params=opts.generator_params)
    dataset = env.dataset(filename=opts.data_path)
    
    with open("data/evrp/osm_mapping.pkl", "rb") as f:
        mapping = pickle.load(f)
        
    print("Loading RL4CO Model...")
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
        
    print("\n2. Solving EVRP Macro Route...")
    rl_result = evaluate_policy(
        env=env,
        policy=policy,
        dataset=dataset,
        method="greedy",
        auto_batch_size=False,
        batch_size=1
    )
    
    actions = rl_result["actions"].cpu().numpy()
    batch_idx = 0
    route = actions[batch_idx] if len(actions.shape) > 1 else actions
    
    # We have the scaled locations in the dataset (0 to 1)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, collate_fn=dataset.collate_fn)
    td = next(iter(dataloader))
    td = env.reset(td)
    locs_scaled = td["locs"][0].cpu().numpy()
    
    # Unscale mapping
    min_x, max_x = mapping['min_x'], mapping['max_x']
    min_y, max_y = mapping['min_y'], mapping['max_y']
    
    print("\n3. Tactical & Operational Phase (Eco-Routing & Eco-Coaching)...")
    energy_model = EnergyConsumptionModel()
    velocity_planner = VelocityPlanner(energy_model)
    
    # Let's also load the real street network to find physical routes
    print(f"Loading cached street network for {mapping['place']} to find physical paths quickly...")
    try:
        if os.path.exists("data/evrp/osm_graph.graphml"):
            G = ox.load_graphml("data/evrp/osm_graph.graphml")
        else:
            raise FileNotFoundError("GraphML not found.")
    except Exception as e:
        print(f"Cache miss! Downloading street network for {mapping['place']}...")
        G = ox.graph_from_place(mapping['place'], network_type="drive")
        G = ox.add_edge_speeds(G)
    
    # Map from RL4CO node index -> Physical OSM Node ID
    # Index 0: Depot
    # Index 1..N_Stations: Stations (Wait, rl4co evrp expects stations from N_locs+1...?)
    # Let's check RL4CO format carefully.
    # From evrp/env.py logic:
    # locs shape: [1, N_depot(1) + N_stations(4) + N_locs(20), 2]
    # In generate_osm_evrp, we saved locs=customers, depot=depot, stations=stations
    # RL4CO reset() builds: torch.cat((td["depot"][:, None, :], td["stations"], td["locs"]), -2)
    # SO:
    # 0 = Depot
    # 1 .. N_stations = Stations
    # N_stations + 1 .. End = Customers
    num_stations = len(mapping['station_ids'])
    num_customers = len(mapping['customer_ids'])
    
    idx_to_osm = {}
    idx_to_osm[0] = mapping['depot_id']
    for i in range(num_stations):
        idx_to_osm[i + 1] = mapping['station_ids'][i]
    for i in range(num_customers):
        idx_to_osm[num_stations + 1 + i] = mapping['customer_ids'][i]
        
    physical_routes = []
    
    total_energy_kwh = 0.0
    total_time_s = 0.0
    trip_total_distance_m = 0.0
    
    import networkx as nx
    
    all_time = []
    all_v_opt = []
    all_a_opt = []
    anim_x = []
    anim_y = []
    current_time_step = 0.0
    v_start_segment = 0.0
    
    for i in tqdm(range(len(route) - 1), desc="Eco-Driving Segments"):
        u = route[i]
        v = route[i+1]
        if u == v: continue
        
        osm_u = idx_to_osm[u]
        osm_v = idx_to_osm[v]
        
        # Physical path through OSM network
        try:
            path = nx.shortest_path(G, osm_u, osm_v, weight='length')
            physical_routes.append(path)
            
            # Distance in meters
            edges = [(path[k], path[k+1], 0) for k in range(len(path)-1)]
            target_distance = sum(G.edges[e]['length'] for e in edges if 'length' in G.edges[e])
            if target_distance == 0: target_distance = 1.0
            
            # Average speed limit of path
            speeds = []
            for e in edges:
                if 'speed_kph' in G.edges[e]:
                    sp_lim = G.edges[e]['speed_kph']
                    if isinstance(sp_lim, list): speeds.append(float(sp_lim[0]))
                    elif isinstance(sp_lim, str): speeds.append(float(sp_lim))
                    else: speeds.append(float(sp_lim))
                
            avg_speed_kph = np.mean(speeds) if speeds else 50.0
            v_macro = avg_speed_kph * (1000/3600) * 0.8 # 0.8 is artificial congestion coeff
            
        except nx.NetworkXNoPath:
            # Fallback direct distance
            print(f"No path between {u} and {v}, falling back to direct line")
            target_distance = np.linalg.norm(locs_scaled[u] - locs_scaled[v]) * 10000.0 # ~10km bounding box assumption
            v_macro = 15.0 # m/s (54km/h)
            path = [osm_u, osm_v]
            
        # Velocity Plan logic:
        # We want to maintain a reasonable simulation frequency (e.g., 1.0s steps)
        # but we must cap the number of steps to keep the animation and optimization feasible.
        dt_sim = 1.0
        # Ideal steps to cover distance at v_macro
        ideal_steps = int(target_distance / max(v_macro, 1.0))
        # TO SPEED UP: Hard-limit the mathematical optimizer to a maximum of 30 variables per segment!
        # SciPy's complex non-linear optimizer takes minutes when scaling to hundreds of points.
        N_steps = max(5, min(30, ideal_steps))
        # Adjust dt to exactly cover the time at macro speed
        dt = target_distance / (N_steps * max(v_macro, 1.0)) if N_steps > 0 else 1.0
        # Ensure dt is at least 0.1s to avoid numerical issues
        dt = max(0.1, dt)

        try:
            # Target speed is v_macro unless it's the very last segment of the whole route
            v_target_segment = v_macro if i < len(route) - 2 else 0.0

            a_opt, v_opt, s_opt = velocity_planner.plan_velocity(
                v_start=v_start_segment, v_target=v_target_segment, 
                target_distance=target_distance, 
                v_macro=v_macro,
                N_steps=N_steps, dt=dt 
            )
            
            # Sanity check on optimization result
            if np.any(np.isnan(v_opt)) or np.any(v_opt > 100) or np.any(v_opt < -5):
                raise ValueError("Optimizer returned non-physical velocity profile")
                
            v_start_segment = v_opt[-1]
            
            P_profile = energy_model.calculate_power(v_opt, a_opt)
            # Physical safety clip: -100kW (regen) to 250kW (traction)
            P_profile = np.clip(P_profile, -100000.0, 250000.0)
            
            segment_energy_j = np.sum(P_profile * dt)
            
            total_energy_kwh += segment_energy_j / 3.6e6
            total_time_s += len(v_opt) * dt
            trip_total_distance_m += target_distance
            
            # Calculate coordinates for animation interpolation
            path_x = [G.nodes[n]['x'] for n in path]
            path_y = [G.nodes[n]['y'] for n in path]
            path_dists = [0.0]
            for k in range(len(path)-1):
                try:
                    e = (path[k], path[k+1], 0)
                    dist = G.edges[e]['length'] if 'length' in G.edges[e] else 0.0
                except:
                    # Fallback for approximate distance if edges not found in G
                    dist = np.sqrt((G.nodes[path[k]]['x'] - G.nodes[path[k+1]]['x'])**2 + 
                                   (G.nodes[path[k]]['y'] - G.nodes[path[k+1]]['y'])**2) * 100000.0
                path_dists.append(path_dists[-1] + float(dist))
            
            # INTERPOLATE FOR SUPER SMOOTH ANIMATION AND FAST EXECUTION
            # Decouple the low-resolution math optimizer array into purely SPATIAL visual interpolation
            # Generates exactly 1 continuous visual frame per 25 meters driven.
            num_anim_frames = max(10, int(target_distance / 25.0))
            smooth_time = np.linspace(0, len(v_opt) * dt, num_anim_frames)
            orig_time = np.arange(len(v_opt)) * dt
            
            smooth_s = np.interp(smooth_time, orig_time, s_opt)
            smooth_v = np.interp(smooth_time, orig_time, v_opt)
            smooth_a = np.interp(smooth_time, orig_time, a_opt)

            anim_dt = (len(v_opt) * dt) / num_anim_frames
            
            for s, v, a in zip(smooth_s, smooth_v, smooth_a):
                s_c = max(0.0, min(float(s), path_dists[-1]))
                xx = np.interp(s_c, path_dists, path_x)
                yy = np.interp(s_c, path_dists, path_y)
                
                anim_x.append(xx)
                anim_y.append(yy)
                all_v_opt.append(v)
                all_a_opt.append(a)
                all_time.append(current_time_step)
                current_time_step += anim_dt
            
        except Exception as e:
            fallback_time = int(target_distance / max(v_macro, 1.0))
            total_time_s += fallback_time
            total_energy_kwh += fallback_time * 15.0 / 3.6e6 # naive 15W fallback
            trip_total_distance_m += target_distance
            if fallback_time > 0:
                # We hit a disconnected road node! We must generate a "drone-flight" path visually instead of teleporting
                num_frames = min(max(10, int(target_distance / 25.0)), 150) # Scale frames to distance, cap at 150
                dt_fallback = fallback_time / num_frames
                
                u_x, u_y = G.nodes[osm_u]['x'], G.nodes[osm_u]['y']
                v_x, v_y = G.nodes[osm_v]['x'], G.nodes[osm_v]['y']
                
                for step in range(num_frames):
                    # Linear interpolation (Euclidean ray trace) across the gap
                    fraction = step / float(num_frames)
                    anim_x.append(u_x + fraction * (v_x - u_x))
                    anim_y.append(u_y + fraction * (v_y - u_y))
                    all_v_opt.append(v_macro)
                    all_a_opt.append(0.0)
                    all_time.append(current_time_step)
                    current_time_step += dt_fallback
            
    print(f"Total Travel Distance: {trip_total_distance_m/1000.0:.2f} km")
    print(f"Total Travel Time: {total_time_s:.2f} s")
    print(f"Total Energy Consumption: {total_energy_kwh:.4f} kWh")
    print(f"Average Speed: {(total_time_s > 0 and (trip_total_distance_m / total_time_s) or 0.0):.2f} m/s")
    print("=============================================================")
    
    # 1. Setup Dual Subplots for Animation - RAPIDO Dark Theme
    fig, (ax_map, ax_vel) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Apply Rapido global dark style
    fig.patch.set_facecolor('#121212')
    ax_map.set_facecolor('#1e1e1e')
    ax_vel.set_facecolor('#1e1e1e')
    
    for ax in [ax_map, ax_vel]:
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_color('#333333')

    # ---- Map Axis Setup ----
    ax_map.set_title("Eco-Routing on OSM EVRP Navigation", color='#F9C300', pad=15, weight='bold')
    
    # Try to plot the background graph lightly with a dark gray color
    try:
        ox.plot_graph(G, ax=ax_map, show=False, close=False, edge_color='#3E4040', node_color='none', dpi=100)
    except Exception as e:
        print(f"Warning: ox.plot_graph failed - {e}, continuing without background map.")
         
    # Highlight full physical routes with Rapido Yellow
    for path in physical_routes:
        px = [G.nodes[n]['x'] for n in path]
        py = [G.nodes[n]['y'] for n in path]
        ax_map.plot(px, py, color="#F9C300", linewidth=1.5, alpha=0.5)

    # Plot destinations
    depot_n = G.nodes[mapping['depot_id']]
    ax_map.plot(depot_n['x'], depot_n['y'], 'ws', markersize=8, label="Depot")
    for p in mapping['station_ids']:
        n = G.nodes[p]
        ax_map.plot(n['x'], n['y'], 'g^', markersize=6)
    for p in mapping['customer_ids']:
        n = G.nodes[p]
        ax_map.plot(n['x'], n['y'], 'wo', markersize=4, alpha=0.7)

    vehicle_dot, = ax_map.plot([], [], marker='o', color='#F9C300', markersize=12, zorder=5, label='EV', markeredgecolor='white', markeredgewidth=1.5)
    
    # Configure legend for dark mode
    leg1 = ax_map.legend(facecolor='#121212', edgecolor='#333333', labelcolor='white')

    # ---- Velocity Axis Setup ----
    ax_vel.set_title('Eco-Driving Velocity Profile', color='#F9C300', pad=15, weight='bold')
    max_t = max(all_time) if all_time else 100
    max_v = max(all_v_opt) if all_v_opt else 30.0
    ax_vel.set_xlim(0, max_t + 1)
    ax_vel.set_ylim(-1, max_v + 5)
    ax_vel.set_xlabel('Time (s)', color='white')
    ax_vel.set_ylabel('Velocity (m/s)', color='white')
    ax_vel.grid(True, color='#333333', linestyle='--')
    
    # Full velocity line dimmed, and active progressive line
    ax_vel.plot(all_time, all_v_opt, '#666666', alpha=0.5, label='Planned Profile')
    line_v, = ax_vel.plot([], [], color='#F9C300', linewidth=2.5, label='Real-time Trajectory')
    curr_v_dot, = ax_vel.plot([], [], marker='o', color='#F9C300', markersize=8, markeredgecolor='white', markeredgewidth=1)
    
    leg2 = ax_vel.legend(facecolor='#121212', edgecolor='#333333', labelcolor='white')
    
    # ---- Animation Framework ----
    def init():
        vehicle_dot.set_data([], [])
        line_v.set_data([], [])
        curr_v_dot.set_data([], [])
        return vehicle_dot, line_v, curr_v_dot
        
    def update(frame):
        # Prevent out-of-bounds in edge cases
        if frame >= len(all_time):
            frame = len(all_time) - 1
            
        vehicle_dot.set_data([anim_x[frame]], [anim_y[frame]])
        line_v.set_data(all_time[:frame+1], all_v_opt[:frame+1])
        curr_v_dot.set_data([all_time[frame]], [all_v_opt[frame]])
        return vehicle_dot, line_v, curr_v_dot

    print("Generating Animation... This might take a while.")
    from matplotlib.animation import FuncAnimation, PillowWriter
    
    # We no longer aggressively downsample because we controlled the global frame count via spatial interpolation!
    # Max Cap is just a safety feature for extreme route distances (e.g. crossing half a continent).
    step_size = 1
    if len(all_time) > 1500:
        step_size = max(1, len(all_time) // 1500)
    
    frames_to_render = range(0, len(all_time), step_size)
    ani = FuncAnimation(fig, update, frames=frames_to_render, init_func=init, blit=True, interval=33)
    
    # Save animation as GIF
    gif_path = "data/eco_driving_animation.gif"
    try:
        # Save at a completely smooth 30 FPS cinematic framerate!
        ani.save(gif_path, writer=PillowWriter(fps=30))
        print(f"Saved synchronized parallel animation to {gif_path}")
    except Exception as e:
        print(f"Failed to save animation: {e}")
        
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", type=str, default="evrp", help="Problem to solve")
    parser.add_argument("--generator-params", type=dict, default={"num_loc": 20}, help="Params")
    parser.add_argument("--data-path", type=str, default="data/evrp/osm_evrp.npz", help="Dataset path")
    parser.add_argument("--model", type=str, default="AttentionModel", help="Model")
    parser.add_argument("--ckpt-path", type=str, default=r"E:\rp_project\AEDRL-main\logs\test\runs\2025-12-08_09-27-08\checkpoints\last.ckpt", help="Checkpoint")
    parser.add_argument("--device", type=str, default="cpu", help="Device")
    
    opts = parser.parse_args()
    visualize_osm_pipeline(opts)
