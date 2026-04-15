import streamlit as st
import os
import time
import pickle
import numpy as np
import matplotlib.pyplot as plt

try:
    import folium
    from streamlit_folium import st_folium
except ImportError:
    pass

st.set_page_config(page_title="Hierarchical Eco-Driving Framework", layout="wide")

# Inject Rapido CSS styling
st.markdown("""
    <style>
    /* Main Background & Text */
    .stApp {
        background-color: #121212;
        color: #FFFFFF;
    }
    
    /* Rapido Primary Yellow Theme */
    h1, h2, h3, h4, .stMarkdown {
        color: #F9C300 !important;
    }
    
    /* Button Styling */
    .stButton>button {
        background-color: #F9C300;
        color: #000000;
        font-weight: bold;
        border: none;
        border-radius: 8px;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #D4A600;
        color: #000000;
        border: none;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1e1e1e;
        border-right: 2px solid #F9C300;
    }
    
    /* Metric Cards */
    [data-testid="stMetricValue"] {
        color: #F9C300 !important;
        font-size: 32px !important;
    }
    [data-testid="stMetricLabel"] {
        color: #BBBBBB !important;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🔋 Energy-Efficient Route & Velocity Planning for EVs")
st.markdown("""
This dashboard integrates Macroscopic Strategic EV Routing (Path sequencing via Deep Reinforcement Learning) 
with Microscopic Tactical Eco-Driving (Pathfinding and Convex Velocity Profile Optimization).
""")

# Sidebar Controls
st.sidebar.header("Configuration Panel")

st.sidebar.subheader("1. Macro Environment (OpenStreetMap)")
city_name = st.sidebar.text_input("City/Region Name", value="Madurai, Tamil Nadu, India", help="Format: City, State, Country")
num_nodes = st.sidebar.slider("Number of Customers", min_value=5, max_value=50, value=10)
num_stations = st.sidebar.slider("Number of Charging Stations", min_value=1, max_value=10, value=3)

if st.sidebar.button("Generate City Map Dataset"):
    with st.spinner(f"Downloading street network for {city_name} & sampling nodes..."):
        # We invoke the generate_osm_evrp Logic dynamically
        try:
            from generate_osm_evrp import generate_osmnx_evrp
            generate_osmnx_evrp(num_customers=num_nodes, num_stations=num_stations, place=city_name)
            st.sidebar.success(f"Successfully generated mapping for {city_name}!")
        except Exception as e:
            st.sidebar.error(f"Error: {e}")

st.sidebar.subheader("2. Run Hierarchical Pipeline")
model_type = st.sidebar.selectbox("RL4CO Model Type", ["AttentionModel", "POMO", "SymNCO"])

if st.sidebar.button("Execute Pipeline & Optimize"):
    if not os.path.exists("data/evrp/osm_evrp.npz"):
        st.error("⚠️ Please generate a City Map Dataset first!")
    else:
        with st.spinner("Running deep learning sequence optimizer and convex physical planner..."):
            # We will run the evaluation script via command line to keep main thread free 
            # and to capture the saved artifacts.
            import subprocess
            result = subprocess.run(
                ["python", "visualize_osm_eco_driving.py", "--model", model_type, "--device", "cpu"],
                capture_output=True, text=True
            )
            
            if result.returncode == 0:
                st.snow()
                st.success("Optimization completed successfully!")
                
                # Parse logs for metrics
                lines = result.stdout.split('\n')
                total_time = "N/A"
                total_energy = "N/A"
                avg_speed = "N/A"
                total_dist = "N/A"
                for line in lines:
                    if "Total Travel Time:" in line: total_time = line.split(":")[-1].strip()
                    if "Total Energy Consumption:" in line: total_energy = line.split(":")[-1].strip()
                    if "Average Speed:" in line: avg_speed = line.split(":")[-1].strip()
                    if "Total Travel Distance:" in line: total_dist = line.split(":")[-1].strip()
                
                st.session_state['metrics'] = {
                    "time": total_time, 
                    "energy": total_energy, 
                    "speed": avg_speed,
                    "distance": total_dist
                }
                st.session_state['run_complete'] = True
                
            else:
                st.error("Pipeline Failed")
                st.code(result.stderr)

# MAIN DASHBOARD AREA
col1, col2, col3, col4 = st.columns(4)

if 'metrics' in st.session_state:
    col1.metric("Total Travel Time", st.session_state['metrics']['time'])
    col2.metric("Energy Consumed", st.session_state['metrics']['energy'])
    col3.metric("Average Speed", st.session_state['metrics']['speed'])
    col4.metric("Total Distance", st.session_state['metrics']['distance'])
else:
    col1.metric("Total Travel Time", "---")
    col2.metric("Energy Consumed", "---")
    col3.metric("Average Speed", "---")
    col4.metric("Total Distance", "---")

st.markdown("---")

tab1, tab2, tab3 = st.tabs(["🗺️ Route Map", "📈 Velocity & Acceleration Profile", "🎞 Animated Map & Velocity"])

with tab1:
    st.subheader("Physical Routing and Node Map")
    if os.path.exists("data/osm_route_map.html"):
        with open("data/osm_route_map.html", "r", encoding='utf-8') as f:
            html_data = f.read()
        st.components.v1.html(html_data, height=600)
    else:
        st.info("Map will appear here after executing the pipeline.")

with tab2:
    st.subheader("Eco-Coaching: Output Speed Guidance limits")
    st.markdown("This graph shows the optimal acceleration sequence and target velocity envelope.")
    if os.path.exists("data/velocity_profile.png"):
        st.image("data/velocity_profile.png", use_column_width=True)
    else:
        st.info("Velocity optimization profile will appear here after execution.")

with tab3:
    st.subheader("Combined Eco-Driving Animation")
    st.markdown("This animated view shows both the macro-level routing and the synchronized micro-level velocity profile.")
    
    if os.path.exists("data/eco_driving_animation.gif"):
        if st.button("🔄 Refresh Animation"):
             st.rerun()
        
        if os.path.getsize("data/eco_driving_animation.gif") > 1000:
            try:
                # Use Base64 encoding to inject the GIF as native HTML for guaranteed autoplay
                import base64
                with open("data/eco_driving_animation.gif", "rb") as f:
                    data_uri = base64.b64encode(f.read()).decode("utf-8")
                st.markdown(
                    f'<img src="data:image/gif;base64,{data_uri}" width="100%" style="border-radius: 8px;">',
                    unsafe_allow_html=True,
                )
            except Exception as e:
                st.warning("Animation rendering in progress... Please wait 10 seconds and hit refresh.")
        else:
            st.info("Gathering rendering frames... The GIF is currently being generated. Please wait...")
    else:
        st.info("Animation will appear here after execution. Note: GIF generation may take a while.")
