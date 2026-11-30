"""IEEE-CIS Fraud Detection Production Application.

Main entry point, styling, session state management, and multi-page routing.
"""

import sys
from pathlib import Path

# Add src and project root to sys.path so 'fraud' package and local modules resolve
src_path = Path(__file__).resolve().parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))
root_path = Path(__file__).resolve().parent
if str(root_path) not in sys.path:
    sys.path.insert(0, str(root_path))

import streamlit as st

# Must be called as the very first Streamlit command
st.set_page_config(
    page_title="FraudSentinel AI | IEEE-CIS Production Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Fintech Dark Aesthetic CSS
CUSTOM_CSS = """
<style>
    /* Global Page Styling */
    .main {
        background-color: #0E1117;
        color: #F3F4F6;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1F2937;
    }
    
    /* Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #1F2937;
        border-radius: 8px;
        padding: 14px 18px;
        border: 1px solid #374151;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    div[data-testid="stMetric"]:hover {
        border-color: #00D4FF;
        transition: border-color 0.2s ease-in-out;
    }
    div[data-testid="stMetricLabel"] {
        color: #9CA3AF !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetricValue"] {
        color: #F9FAFB !important;
        font-weight: 700 !important;
    }
    
    /* Streamlit Tabs */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        color: #9CA3AF !important;
        padding: 10px 20px !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #00D4FF !important;
        border-bottom-color: #00D4FF !important;
    }
    
    /* Form Buttons */
    div.stButton > button:first-child {
        background-color: #00D4FF;
        color: #0E1117;
        font-weight: 700;
        border-radius: 6px;
        border: none;
        padding: 8px 16px;
        transition: all 0.2s ease;
    }
    div.stButton > button:first-child:hover {
        background-color: #38BDF8;
        color: #0E1117;
        box-shadow: 0 0 12px rgba(0, 212, 255, 0.4);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Imports after page config
from src.data_loader import load_merged_data
from src.model_utils import load_model_artifacts
from views.overview import render_overview_view
from views.eda import render_eda_view
from views.model_eval import render_model_eval_view
from views.inference import render_inference_view


def main():
    """Application initialization and view routing."""
    # 1. Initialize Cached Core Resources
    data_df = load_merged_data(max_rows=50000)
    model, calibrator, model_meta = load_model_artifacts()

    # 2. Sidebar Navigation and Diagnostics
    with st.sidebar:
        st.markdown(
            """
            <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 20px;">
                <span style="font-size: 2rem;">🛡️</span>
                <div>
                    <h2 style="margin: 0; font-size: 1.25rem; color: #F9FAFB;">FraudSentinel AI</h2>
                    <span style="font-size: 0.8rem; color: #00D4FF; font-weight: 600;">IEEE-CIS Production Engine</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("### Navigation")
        selected_page = st.radio(
            "Select Dashboard View",
            [
                "📊 Executive Overview",
                "🔍 Data Health & EDA",
                "📈 Model Performance & Cost",
                "⚡ Real-Time Scoring & SHAP"
            ],
            label_visibility="collapsed"
        )

        st.markdown("---")
        st.markdown("### System Telemetry")
        st.markdown(
            f"""
            - **Data Status**: `Active ({len(data_df):,} rows)`
            - **Base Model**: `LightGBM (Gradient Boosted)`
            - **Calibrator**: `Isotonic Regression`
            - **Review Ceiling**: `28.6% @ 1% Capacity`
            """
        )

        st.markdown("---")
        st.caption("Built with Python 3.11+, Streamlit, LightGBM, and SHAP TreeExplainer.")

    # 3. View Routing
    if selected_page == "📊 Executive Overview":
        render_overview_view(data_df, model_meta)
    elif selected_page == "🔍 Data Health & EDA":
        render_eda_view(data_df)
    elif selected_page == "📈 Model Performance & Cost":
        render_model_eval_view(data_df, model, calibrator, model_meta)
    elif selected_page == "⚡ Real-Time Scoring & SHAP":
        render_inference_view(model, calibrator, model_meta, data_df)


if __name__ == "__main__":
    main()
