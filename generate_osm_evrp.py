import os
import pickle
import numpy as np
import torch
from tensordict.tensordict import TensorDict

try:
    import osmnx as ox
    import matplotlib.pyplot as plt
    HAS_OSMNX = True
except ImportError:
    HAS_OSMNX = False


def generate_osmnx_evrp(num_customers=20, num_stations=4, place="Piedmont, California, USA"):
    if not HAS_OSMNX:
        raise ImportError("osmnx or matplotlib is not installed.")
        
    print(f"Downloading street network for {place}...")
    G = ox.graph_from_place(place, network_type="drive")
    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)
    
    if not os.path.exists("data/evrp"):
        os.makedirs("data/evrp")
    ox.save_graphml(G, "data/evrp/osm_graph.graphml")
    print("Cached OSM graph locally for fast retrieval.")
    
    # Get all nodes as a GeoDataFrame
    nodes_gdf = ox.graph_to_gdfs(G, nodes=True, edges=False)
    node_ids = nodes_gdf.index.tolist()
    
    # We need 1 depot + num_customers + num_stations nodes randomly
    total_nodes = 1 + num_customers + num_stations
    if len(node_ids) < total_nodes:
        raise ValueError(f"Graph only has {len(node_ids)} nodes, but {total_nodes} requested.")
        
    selected_node_ids = np.random.choice(node_ids, total_nodes, replace=False)
    
    depot_id = selected_node_ids[0]
    customer_ids = selected_node_ids[1: num_customers + 1]
    station_ids = selected_node_ids[num_customers + 1:]
    
    # Get lat/lons
    def get_coords(n_ids):
        return np.array([[nodes_gdf.loc[n].x, nodes_gdf.loc[n].y] for n in n_ids])
        
    depot_coords = get_coords([depot_id])
    customer_coords = get_coords(customer_ids)
    station_coords = get_coords(station_ids)
    
    # Plotting to verify
    nc = ["red" if n == depot_id else "blue" if n in customer_ids else "green" if n in station_ids else "none" for n in G.nodes()]
    ns = [100 if n == depot_id else 50 if n in customer_ids else 80 if n in station_ids else 0 for n in G.nodes()]
    fig, ax = ox.plot_graph(G, node_color=nc, node_size=ns, show=False, close=False)
    fig.savefig("data/osm_graph_nodes.png")
    print("Saved OSM graph nodes to 'data/osm_graph_nodes.png'")
    
    # Scale coordinates to [0, 1] for RL4CO neural model
    # X = longitude, Y = latitude
    all_coords = np.vstack([depot_coords, customer_coords, station_coords])
    min_x, max_x = all_coords[:, 0].min(), all_coords[:, 0].max()
    min_y, max_y = all_coords[:, 1].min(), all_coords[:, 1].max()
    
    def scale_coords(coords):
        if max_x == min_x: 
            cx = np.zeros_like(coords[:, 0])
        else:
            cx = (coords[:, 0] - min_x) / (max_x - min_x)
            
        if max_y == min_y:
            cy = np.zeros_like(coords[:, 1])
        else:
            cy = (coords[:, 1] - min_y) / (max_y - min_y)
            
        return np.column_stack((cx, cy))
        
    # Standard format: {locs, depot, demand, stations}
    depot_scaled = scale_coords(depot_coords)
    # The 'locs' for EVRP in RL4CO typically contains depot + stations + customers
    # wait, in EVRP generator:
    # `locs` shape: (bs, num_loc + num_station + 1, 2). 
    # [depot, stations..., customers...] Let's be careful and mimic exactly.
    # Looking at run script: td["locs"] = torch.cat((td["depot"][:, None, :], td["stations"], td["locs"]), -2)
    # Ah, the raw Generator outputs: 'locs': locs, 'depot': depot, 'stations': stations
    # If using load_npz_to_tensordict, it just stacks everything nicely if we provide an NPZ.
    
    # Sample demands as Uniform(0.1, 0.5) to ensure feasibility
    demand = np.random.uniform(0.1, 0.5, size=(num_customers,))
    
    locs_scaled = scale_coords(customer_coords)
    stations_scaled = scale_coords(station_coords)
    
    # Save the original node IDs mapping
    mapping = {
        'depot_id': depot_id,
        'customer_ids': customer_ids,
        'station_ids': station_ids,
        'place': place,
        'min_x': min_x, 'max_x': max_x,
        'min_y': min_y, 'max_y': max_y,
    }
    
    if not os.path.exists("data/evrp"):
        os.makedirs("data/evrp")
        
    with open("data/evrp/osm_mapping.pkl", "wb") as f:
        pickle.dump(mapping, f)
        
    # Save the NPZ for RL4CO
    # We will mimic the exact dataset format RL4CO generated:
    # A single batch dimension
    np.savez(
        "data/evrp/osm_evrp.npz",
        locs=np.expand_dims(locs_scaled, axis=0).astype(np.float32), 
        depot=np.expand_dims(depot_scaled[0], axis=0).astype(np.float32),
        demand=np.expand_dims(demand, axis=0).astype(np.float32),
        stations=np.expand_dims(stations_scaled, axis=0).astype(np.float32)
    )
    print("Saved EVRP instance to 'data/evrp/osm_evrp.npz'")

if __name__ == "__main__":
    generate_osmnx_evrp()
