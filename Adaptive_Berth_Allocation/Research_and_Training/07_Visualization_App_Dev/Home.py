import streamlit as st

st.set_page_config(
    page_title="Adaptive Berth Allocation System",
    page_icon="🚢",
    layout="wide"
)

st.title("🚢 Adaptive Berth Allocation System")
st.subheader("Deep Reinforcement Learning & Robust Optimization")

st.markdown("""
---
### Welcome to the Control Dashboard

This platform integrates **Perception**, **Decision**, and **Optimization** modules for intelligent port management.

#### 📚 Available Modules

**1. System Architecture & Data Flow**
   - Visualize the end-to-end pipeline: `Crossformer` -> `SAC Agent` -> `Benders Optimizer`.
   - Simulate real-time data flow and decision making.
   - *Go to sidebar > System Architecture*

**2. Prediction Module (Coming Soon)**
   - View real-time AIS trajectory predictions.
   - Analyze uncertainty quantification ($\mu, \sigma^2$).

**3. Berth Allocation (Coming Soon)**
   - Interactive Gantt chart of berth schedules.
   - Compare Robust vs. Deterministic plans.

---
### 🚀 Quick Start
Select a page from the **sidebar** to begin.
""")

st.info("System Status: Online | GPU: Active | Gurobi: Ready")

# Add some visual flair
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Active Ships", "12", "+2")
with col2:
    st.metric("Berth Occupancy", "80%", "-5%")
with col3:
    st.metric("Avg Delay", "15 min", "-2 min")
