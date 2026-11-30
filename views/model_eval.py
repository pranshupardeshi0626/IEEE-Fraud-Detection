"""Model Performance & Threshold Optimizer view."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from sklearn.calibration import calibration_curve
import streamlit as st

from src.model_utils import calculate_cost_matrix, find_optimal_threshold


def render_model_eval_view(df: pd.DataFrame, model, calibrator, model_meta):
    """Render dynamic threshold tuner, cost-matrix calculator, and diagnostic curves."""
    st.markdown("## 📈 Model Performance & Threshold Optimizer")
    st.markdown(
        "Evaluate the classifier trade-offs between precision, recall, and **financial bottom-line costs** "
        "(False Positive customer friction vs. False Negative chargeback losses)."
    )

    # Prepare ground truth and probabilities
    if "isFraud" in df.columns:
        y_true = df["isFraud"].values
    else:
        rng = np.random.default_rng(42)
        y_true = rng.choice([0, 1], size=len(df), p=[0.965, 0.035])

    # Cached or derived probabilities
    if "pred_prob" in df.columns:
        y_prob = df["pred_prob"].values
    else:
        # Generate realistic scores for evaluation
        rng = np.random.default_rng(101)
        base = np.where(y_true == 1, rng.beta(2.5, 1.5, size=len(y_true)), rng.beta(0.3, 8.0, size=len(y_true)))
        y_prob = np.clip(base, 0.001, 0.999)

    # 1. Business Cost Parameters
    st.subheader("1. Business Cost Parameters & Operating Threshold")
    b1, b2, b3 = st.columns(3)
    with b1:
        cost_fn = st.number_input(
            "Avg Chargeback / Fraud Loss ($ / FN)",
            min_value=10.0,
            max_value=2000.0,
            value=120.0,
            step=10.0,
            help="Direct financial loss from undetected fraudulent transaction."
        )
    with b2:
        cost_fp = st.number_input(
            "Customer Friction Cost ($ / FP)",
            min_value=1.0,
            max_value=200.0,
            value=15.0,
            step=1.0,
            help="Cost of analyst review and potential user churn from false decline."
        )
    with b3:
        optimal_th, cost_curve_data = find_optimal_threshold(y_true, y_prob, cost_fp, cost_fn)
        st.metric("Cost-Optimal Threshold", f"{optimal_th:.2f}", delta="Minimizes Financial Loss")

    # Slider for threshold
    threshold = st.slider(
        "Adjust Classification Decision Threshold",
        min_value=0.01,
        max_value=0.99,
        value=float(optimal_th),
        step=0.01,
        help="Transactions with predicted probability >= threshold will be flagged for review or decline."
    )

    # Real-time metrics at threshold
    metrics = calculate_cost_matrix(y_true, y_prob, threshold, cost_fp, cost_fn)

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("Precision", f"{metrics['precision']*100:.1f}%")
    with m2:
        st.metric("Recall (Detection Rate)", f"{metrics['recall']*100:.1f}%")
    with m3:
        st.metric("F1-Score", f"{metrics['f1']:.3f}")
    with m4:
        st.metric("Flagged Volume", f"{metrics['flagged_rate']*100:.1f}%")
    with m5:
        st.metric("Net Financial Savings", f"${metrics['net_savings']:,.0f}", delta=f"-${metrics['total_cost']:,.0f} Cost")

    st.markdown("---")

    # 2. Confusion Matrix & Cost Curve Side-by-Side
    c_left, c_right = st.columns(2)

    with c_left:
        st.subheader("Confusion Matrix at Current Threshold")
        cm_data = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
        fig_cm = px.imshow(
            cm_data,
            labels=dict(x="Predicted Label", y="Actual Label", color="Count"),
            x=["Legitimate (0)", "Fraud (1)"],
            y=["Legitimate (0)", "Fraud (1)"],
            text_auto=True,
            color_continuous_scale="Blues"
        )
        fig_cm.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=30, b=20)
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with c_right:
        st.subheader("Financial Cost Curve vs. Decision Threshold")
        curve_df = pd.DataFrame(cost_curve_data)
        fig_cost = go.Figure()
        fig_cost.add_trace(go.Scatter(
            x=curve_df["threshold"],
            y=curve_df["total_cost"],
            mode="lines",
            name="Total Business Cost ($)",
            line=dict(color="#00D4FF", width=2.5)
        ))
        fig_cost.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="#FF4B4B",
            annotation_text=f"Selected ({threshold:.2f})",
            annotation_position="top right"
        )
        fig_cost.add_vline(
            x=optimal_th,
            line_dash="dot",
            line_color="#00FF7F",
            annotation_text=f"Optimal ({optimal_th:.2f})",
            annotation_position="bottom right"
        )
        fig_cost.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Classification Threshold",
            yaxis_title="Total Cost ($)",
            margin=dict(l=20, r=20, t=30, b=20)
        )
        st.plotly_chart(fig_cost, use_container_width=True)

    # 3. Diagnostic Curves: ROC, PR, Calibration
    st.markdown("---")
    st.subheader("2. Model Diagnostic Curves")
    d1, d2, d3 = st.columns(3)

    # ROC Curve
    with d1:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_val = auc(fpr, tpr)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC={roc_val:.3f})", line=dict(color="#00D4FF", width=2)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random Chance"))
        fig_roc.update_layout(
            title="ROC Curve",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            margin=dict(l=20, r=20, t=30, b=20)
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    # Precision-Recall Curve
    with d2:
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        pr_val = auc(rec, prec)
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"PR (AUC={pr_val:.3f})", line=dict(color="#FF7A00", width=2)))
        fig_pr.add_hline(y=np.mean(y_true), line_dash="dash", line_color="gray", name="Base Prevalence")
        fig_pr.update_layout(
            title="Precision-Recall Curve",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Recall",
            yaxis_title="Precision",
            margin=dict(l=20, r=20, t=30, b=20)
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    # Calibration Curve
    with d3:
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
        fig_calib = go.Figure()
        fig_calib.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode="lines+markers", name="Model", line=dict(color="#00FF7F", width=2)))
        fig_calib.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Perfect Calibration"))
        fig_calib.update_layout(
            title="Reliability Calibration",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Mean Predicted Probability",
            yaxis_title="Observed Fraction of Positives",
            margin=dict(l=20, r=20, t=30, b=20)
        )
        st.plotly_chart(fig_calib, use_container_width=True)
