import streamlit as st
import streamlit.components.v1 as components
import os

st.set_page_config(layout="wide", page_title="Interactive Architecture")

st.title("Interactive System Architecture")

# Path to the HTML file
# Assuming the app is run from Research_and_Training/07_Visualization_App_Dev
# and docs is in Adaptive_Berth_Allocation/docs
# Relative path: ../../docs/architecture_viz.html

current_dir = os.path.dirname(os.path.abspath(__file__))
# Go up two levels to Adaptive_Berth_Allocation
project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
html_path = os.path.join(project_root, "docs", "architecture_viz.html")

# Fallback if running from different location
if not os.path.exists(html_path):
    # Try absolute path based on known structure
    html_path = r"d:\antigravity xiangmu\Adaptive_Berth_Allocation\docs\architecture_viz.html"

try:
    with open(html_path, 'r', encoding='utf-8') as f:
        html_content = f.read()
        
    st.info(f"Loaded visualization from: {html_path}")
    
    # Render HTML
    # Height needs to be large enough for the diagram
    components.html(html_content, height=800, scrolling=True)
    
except FileNotFoundError:
    st.error(f"Could not find architecture_viz.html at {html_path}")
    st.warning("Please ensure the file exists in the 'docs' folder.")
