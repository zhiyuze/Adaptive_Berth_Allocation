import streamlit as st
import graphviz
import numpy as np
import time
import pandas as pd

st.set_page_config(page_title="System Architecture & Data Flow", layout="wide")

st.title("Adaptive Berth Allocation: System Architecture & Data Flow")

# Sidebar controls
st.sidebar.header("Simulation Controls")
run_sim = st.sidebar.button("Run Data Flow Simulation")
sim_speed = st.sidebar.slider("Simulation Speed (s)", 0.1, 2.0, 1.0)

# Layout: Top - Diagram, Bottom - Data Logs
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("System Architecture Diagram")
    
    # Define Graphviz DOT
    dot = graphviz.Digraph(comment='System Architecture')
    dot.attr(rankdir='LR')
    dot.attr('node', shape='box', style='filled', fillcolor='lightblue')
    
    # 1. Perception Module
    with dot.subgraph(name='cluster_0') as c:
        c.attr(style='filled', color='lightgrey')
        c.node_attr.update(style='filled', color='white')
        c.attr(label='1. Perception Module (Crossformer)')
        c.node('AIS', 'AIS Sequence\n[96, 7]', shape='cylinder', fillcolor='yellow')
        c.node('CF', 'Crossformer\n(DSW + TSA)', shape='component')
        c.node('Pred', 'Prediction\n(μ, σ²)', shape='parallelogram', fillcolor='lightgreen')
        c.edge('AIS', 'CF')
        c.edge('CF', 'Pred')

    # 2. State Fusion
    with dot.subgraph(name='cluster_1') as c:
        c.attr(style='filled', color='lightyellow')
        c.node_attr.update(style='filled', color='white')
        c.attr(label='2. State Fusion')
        c.node('EnvData', 'Env Data\n(Queue, Berth)', shape='cylinder', fillcolor='yellow')
        c.node('Fusion', 'Feature Fusion\n(Avg/Max σ², Load)', shape='hexagon')
        c.node('State', 'State Vector S\n[Dim=8]', shape='parallelogram', fillcolor='lightgreen')
        c.edge('Pred', 'Fusion')
        c.edge('EnvData', 'Fusion')
        c.edge('Fusion', 'State')

    # 3. Decision Module
    with dot.subgraph(name='cluster_2') as c:
        c.attr(style='filled', color='lightcyan')
        c.node_attr.update(style='filled', color='white')
        c.attr(label='3. Decision Module (SAC)')
        c.node('Actor', 'SAC Actor\n(MLP Policy)', shape='component')
        c.node('Action', 'Action A\n(α, ρ)', shape='parallelogram', fillcolor='lightgreen')
        c.edge('State', 'Actor')
        c.edge('Actor', 'Action')

    # 4. Optimization & Feedback
    with dot.subgraph(name='cluster_3') as c:
        c.attr(style='filled', color='mistyrose')
        c.node_attr.update(style='filled', color='white')
        c.attr(label='4. Optimization Loop')
        c.node('Benders', 'Benders DRO\nOptimizer', shape='component')
        c.node('Cost', 'Min Cost f*\n(Reward R = -f*)', shape='star', fillcolor='gold')
        c.edge('Action', 'Benders')
        c.edge('Benders', 'Cost')
        c.edge('Cost', 'Actor', label='RL Update', style='dashed', constraint='false')

    st.graphviz_chart(dot)

with col2:
    st.subheader("Real-time Data Flow")
    
    data_container = st.empty()
    
    if run_sim:
        # Step 1: Perception
        data_container.markdown("### 1. Perception Input")
        ais_sample = pd.DataFrame(np.random.randn(5, 7), columns=['Lat', 'Lon', 'SOG', 'COG', 'Head', 'Dist', 'dHead'])
        st.dataframe(ais_sample.style.format("{:.2f}"), height=150)
        time.sleep(sim_speed)
        
        data_container.markdown("### 1. Perception Output")
        mu = np.random.uniform(30, 120)
        sigma = np.random.uniform(2, 15)
        st.metric("Predicted Arrival (μ)", f"{mu:.2f} min")
        st.metric("Uncertainty (σ²)", f"{sigma:.2f}")
        time.sleep(sim_speed)
        
        # Step 2: State Fusion
        data_container.markdown("### 2. State Vector S")
        avg_unc = sigma
        max_unc = sigma * 1.2
        queue = np.random.randint(0, 10)
        berth_status = np.random.randint(0, 2, 5)
        
        state_df = pd.DataFrame({
            'Feature': ['Avg Unc', 'Max Unc', 'Queue Load'] + [f'Berth {i}' for i in range(5)],
            'Value': [avg_unc, max_unc, queue/20.0] + list(berth_status)
        })
        st.dataframe(state_df.style.format("{:.2f}"), height=300)
        time.sleep(sim_speed)
        
        # Step 3: SAC Decision
        data_container.markdown("### 3. SAC Action A")
        alpha = np.random.uniform(0.5, 1.0)
        rho = np.random.uniform(0.01, 0.5)
        
        col_a, col_r = st.columns(2)
        col_a.metric("Alpha (Cost Weight)", f"{alpha:.3f}")
        col_r.metric("Rho (Robustness)", f"{rho:.3f}")
        time.sleep(sim_speed)
        
        # Step 4: Optimization
        data_container.markdown("### 4. Optimization Result")
        with st.spinner("Running Benders Decomposition..."):
            time.sleep(sim_speed)
            final_cost = np.random.uniform(30, 80)
            reward = -final_cost
            
        st.success(f"Optimization Converged!")
        st.metric("Final Cost f*", f"{final_cost:.2f}")
        st.metric("Reward R", f"{reward:.2f}")
        
    else:
        data_container.info("Click 'Run Data Flow Simulation' in the sidebar to start.")

st.markdown("---")
st.markdown("**Legend:**")
st.markdown("- **Yellow**: Raw Data Input")
st.markdown("- **Green**: Intermediate/Final Output")
st.markdown("- **Blue/Component**: Processing Module")
st.markdown("- **Gold**: Objective/Reward")
