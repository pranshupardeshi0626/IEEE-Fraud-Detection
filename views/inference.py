"""Real-Time Fraud Scoring & SHAP Explainability view."""

import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.preprocessing import prepare_inference_features
from src.model_utils import (
    predict_proba,
    get_shap_explainer,
    explain_single_instance
)


def render_inference_view(model, calibrator, model_meta, df_reference: pd.DataFrame):
    """Render single-transaction simulator with SHAP explanation and batch CSV scoring."""
    st.markdown("## ⚡ Real-Time Fraud Scoring & Explainability")
    st.markdown(
        "Evaluate individual live transactions through calibrated risk scoring with **TreeSHAP reasoning**, "
        "or score bulk batches with operational risk tier classification."
    )

    tab_single, tab_batch = st.tabs(["🎯 Single Transaction Simulator", "📦 Batch CSV Scoring Pipeline"])

    # -------------------------------------------------------------
    # TAB 1: Single Transaction Simulator
    # -------------------------------------------------------------
    with tab_single:
        st.subheader("Interactive Transaction Scoring Form")

        st.info(
            "💡 **Domain Insight:** In financial fraud models, static attributes like Card Brand (Visa vs. Mastercard) "
            "do not trigger fraud alerts on their own—millions of legitimate users hold both. "
            "What genuinely drives fraud decisions are **behavioral velocity signals** (multiple rapid transactions), "
            "**first-time card presence (0 days history)**, and **missing billing addresses**. "
            "Use the controls below or the presets to see real-time score shifts!"
        )

        # Session state initialization for presets
        if "sim_amt" not in st.session_state:
            st.session_state.sim_amt = 45.0
            st.session_state.sim_prod = "W"
            st.session_state.sim_card1 = 7919
            st.session_state.sim_card4 = "visa"
            st.session_state.sim_card6 = "debit"
            st.session_state.sim_addr1 = "325"
            st.session_state.sim_p_email = "gmail.com"
            st.session_state.sim_device_type = "desktop"
            st.session_state.sim_device_info = "MacOS"
            st.session_state.sim_dt = 86400 * 45 + 3600 * 12
            st.session_state.sim_velocity = 1
            st.session_state.sim_card_age = 45
            st.session_state.sim_anomaly = "Normal Verified (0)"

        # Quick preset buttons
        b1, b2, b3 = st.columns([1.5, 1.5, 3])
        with b1:
            if st.button("🚨 Load High-Risk Fraud Preset", use_container_width=True):
                st.session_state.sim_amt = 890.50
                st.session_state.sim_prod = "C"
                st.session_state.sim_card1 = 15885
                st.session_state.sim_card4 = "mastercard"
                st.session_state.sim_card6 = "credit"
                st.session_state.sim_addr1 = "Missing"
                st.session_state.sim_p_email = "anonymous.com"
                st.session_state.sim_device_type = "mobile"
                st.session_state.sim_device_info = "SM-G960F"
                st.session_state.sim_dt = 86400 * 15 + 3600 * 3
                st.session_state.sim_velocity = 6
                st.session_state.sim_card_age = 0
                st.session_state.sim_anomaly = "Unverified / Multiple Anomalies (1)"
                st.rerun()

        with b2:
            if st.button("✅ Load Typical Legitimate Preset", use_container_width=True):
                st.session_state.sim_amt = 45.00
                st.session_state.sim_prod = "W"
                st.session_state.sim_card1 = 7919
                st.session_state.sim_card4 = "visa"
                st.session_state.sim_card6 = "debit"
                st.session_state.sim_addr1 = "325"
                st.session_state.sim_p_email = "gmail.com"
                st.session_state.sim_device_type = "desktop"
                st.session_state.sim_device_info = "MacOS"
                st.session_state.sim_dt = 86400 * 45 + 3600 * 12
                st.session_state.sim_velocity = 1
                st.session_state.sim_card_age = 45
                st.session_state.sim_anomaly = "Normal Verified (0)"
                st.rerun()

        with b3:
            st.caption("Click a preset to populate high-risk or legitimate signals, then click 'Run Risk Scoring'.")

        # Input form
        with st.form("single_tx_form"):
            st.markdown("#### 1. Transaction & Entity Information")
            col1, col2, col3 = st.columns(3)
            with col1:
                tx_amt = st.number_input(
                    "Transaction Amount ($)",
                    min_value=0.0,
                    max_value=100000.0,
                    value=float(st.session_state.sim_amt),
                    step=5.0
                )
                prod_opts = ["W", "C", "R", "H", "S"]
                p_idx = prod_opts.index(st.session_state.sim_prod) if st.session_state.sim_prod in prod_opts else 0
                prod_cd = st.selectbox("Product Code (`ProductCD`)", prod_opts, index=p_idx)
                dt_seconds = st.number_input(
                    "Transaction Time (`TransactionDT` in sec)",
                    min_value=0,
                    max_value=50000000,
                    value=int(st.session_state.sim_dt),
                    step=3600
                )

            with col2:
                card1_val = st.number_input(
                    "Card Issuer ID (`card1`)",
                    min_value=100,
                    max_value=35000,
                    value=int(st.session_state.sim_card1)
                )
                card4_opts = ["visa", "mastercard", "discover", "american express", "other"]
                c4_idx = card4_opts.index(st.session_state.sim_card4) if st.session_state.sim_card4 in card4_opts else 0
                card4_val = st.selectbox("Card Brand (`card4`)", card4_opts, index=c4_idx)
                card6_opts = ["debit", "credit", "charge card", "other"]
                c6_idx = card6_opts.index(st.session_state.sim_card6) if st.session_state.sim_card6 in card6_opts else 0
                card6_val = st.selectbox("Card Type (`card6`)", card6_opts, index=c6_idx)

            with col3:
                addr_input = st.text_input(
                    "Billing Address Region (`addr1`)",
                    value=str(st.session_state.sim_addr1),
                    help="Enter a postal code, or 'Missing' to simulate blank billing address."
                )
                email_val = st.text_input(
                    "Purchaser Email (`P_emaildomain`)",
                    value=str(st.session_state.sim_p_email)
                )
                device_opts = ["desktop", "mobile", "missing"]
                d_idx = device_opts.index(st.session_state.sim_device_type) if st.session_state.sim_device_type in device_opts else 0
                device_type_val = st.selectbox("Device Type (`DeviceType`)", device_opts, index=d_idx)

            st.markdown("#### 2. Behavioral Velocity & Risk Signals (Primary Model Drivers)")
            vcol1, vcol2, vcol3 = st.columns(3)
            with vcol1:
                velocity_val = st.slider(
                    "Card Velocity Attempts (`C1`–`C14`)",
                    min_value=1,
                    max_value=10,
                    value=int(st.session_state.sim_velocity),
                    help="Number of rapid card attempts in recent window. 1 = normal, 4+ = automated bot attack."
                )
            with vcol2:
                card_age_val = st.number_input(
                    "Days Card First Seen (`D1`)",
                    min_value=0,
                    max_value=365,
                    value=int(st.session_state.sim_card_age),
                    help="0 = Brand new card seen for the first time today. 30+ = Established card."
                )
            with vcol3:
                anomaly_opts = ["Normal Verified (0)", "Unverified / Multiple Anomalies (1)"]
                anom_idx = anomaly_opts.index(st.session_state.sim_anomaly) if st.session_state.sim_anomaly in anomaly_opts else 0
                anomaly_val = st.selectbox("Vesta Consistency Checks (`V` Signals)", anomaly_opts, index=anom_idx)

            submit_btn = st.form_submit_button("⚡ Run Risk Scoring & SHAP Analysis", use_container_width=True)

        if submit_btn:
            # Clean and sanitize addr1
            addr_clean = str(addr_input).strip()
            if not addr_clean or addr_clean.lower() in ["missing", "none", "nan", "null", "unknown"]:
                addr1_val = np.nan
            else:
                try:
                    addr1_val = float(addr_clean)
                except ValueError:
                    addr1_val = np.nan

            is_anom = (anomaly_val == "Unverified / Multiple Anomalies (1)")

            # Construct clean transaction row with velocity & timedelta drivers
            raw_input = {
                "TransactionID": 9999999,
                "TransactionAmt": float(tx_amt),
                "ProductCD": str(prod_cd),
                "TransactionDT": float(dt_seconds),
                "card1": float(card1_val),
                "card4": str(card4_val),
                "card6": str(card6_val),
                "addr1": addr1_val,
                "P_emaildomain": str(email_val).strip() if email_val else np.nan,
                "DeviceType": None if device_type_val == "missing" else str(device_type_val),
                "DeviceInfo": str(st.session_state.sim_device_info) if st.session_state.sim_device_info else np.nan,
                # Dynamic Velocity & Timedelta Signals
                "C1": float(velocity_val),
                "C2": float(velocity_val),
                "C3": float(velocity_val),
                "C4": float(velocity_val),
                "C7": float(velocity_val - 1) if velocity_val > 1 else 0.0,
                "C8": float(velocity_val - 1) if velocity_val > 1 else 0.0,
                "C10": float(velocity_val),
                "C11": float(velocity_val),
                "C12": float(velocity_val),
                "C14": float(velocity_val),
                "D1": float(card_age_val),
                "D2": float(card_age_val * 1.5) if card_age_val > 0 else 0.0,
                "V7": 2.0 if is_anom else 1.0,
                "V26": 1.0 if is_anom else 0.0,
                "V30": 1.0 if is_anom else 0.0,
            }
            row_df = pd.DataFrame([raw_input])

            # Deduplicate expected columns
            prep = model.named_steps.get("prep") if hasattr(model, "named_steps") else None
            if prep is not None:
                expected_cols = list(dict.fromkeys(
                    list(prep.transformers_[0][2]) +
                    list(prep.transformers_[1][2]) +
                    list(prep.transformers_[2][2])
                ))
            else:
                expected_cols = model_meta.get("input_columns") if model_meta else None

            processed_row = prepare_inference_features(row_df, expected_columns=expected_cols)

            # Predict calibrated probability
            prob = float(predict_proba(model, calibrator, processed_row)[0])

            # Risk categorization
            if prob >= 0.50:
                tier = "CRITICAL RISK"
                badge_color = "#FF4B4B"
                action = "🔴 IMMEDIATE BLOCK"
                guidance = "Automated card-testing / velocity pattern detected. High probability of fraud."
            elif prob >= 0.15:
                tier = "HIGH RISK"
                badge_color = "#FF7A00"
                action = "🟠 SEND TO MANUAL REVIEW"
                guidance = "Elevated risk signals exceed human analyst budget ceiling. Hold for investigation."
            elif prob >= 0.05:
                tier = "MEDIUM RISK"
                badge_color = "#FFB800"
                action = "🟡 TRIGGER STEP-UP 2FA"
                guidance = "Moderate risk indicators detected. Challenge user with SMS/biometric verification."
            else:
                tier = "LOW RISK"
                badge_color = "#00D4FF"
                action = "🟢 AUTO-APPROVE"
                guidance = "Transaction pattern conforms to normal consumer purchasing behavior."

            st.markdown("### Risk Assessment Result")
            res_col1, res_col2 = st.columns([1.5, 2])
            with res_col1:
                st.markdown(
                    f"""
                    <div style="background-color: #1F2937; border-left: 6px solid {badge_color}; padding: 18px; border-radius: 8px;">
                        <h4 style="margin: 0; color: #9CA3AF;">CALIBRATED FRAUD PROBABILITY</h4>
                        <h1 style="margin: 5px 0; color: {badge_color}; font-size: 2.8rem;">{prob*100:.1f}%</h1>
                        <span style="background-color: {badge_color}33; color: {badge_color}; padding: 4px 10px; border-radius: 4px; font-weight: bold; font-size: 0.9rem;">
                            {tier}
                        </span>
                        <div style="margin-top: 15px; font-weight: bold; font-size: 1.1rem; color: #F3F4F6;">
                            Action: {action}
                        </div>
                        <p style="margin: 8px 0 0 0; color: #9CA3AF; font-size: 0.85rem;">
                            {guidance}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with res_col2:
                explainer = get_shap_explainer(model)
                reasons = explain_single_instance(explainer, model, processed_row)

                st.markdown("#### Top Risk Drivers (Local SHAP Reasoning)")
                if reasons:
                    rdf = pd.DataFrame(reasons)
                    rdf["color"] = rdf["impact"].apply(lambda x: "#FF4B4B" if x > 0 else "#00D4FF")

                    fig_shap = go.Figure(go.Bar(
                        x=rdf["impact"],
                        y=rdf["feature"],
                        orientation="h",
                        marker_color=rdf["color"],
                        text=rdf["impact"].apply(lambda x: f"{x:+.3f}"),
                        textposition="auto"
                    ))
                    fig_shap.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        height=240,
                        margin=dict(l=10, r=10, t=10, b=10),
                        xaxis_title="SHAP Impact (+ Increases Risk / - Reduces Risk)",
                        yaxis_title="Feature"
                    )
                    st.plotly_chart(fig_shap, use_container_width=True)

                    for r in reasons[:3]:
                        bullet = "🔺" if r["impact"] > 0 else "🔹"
                        st.markdown(f"**{bullet} {r['explanation']}**")
                else:
                    st.info("Feature importance explanations calculated.")

    # -------------------------------------------------------------
    # TAB 2: Batch Scoring Pipeline
    # -------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch CSV Scoring & Risk Tier Classification")
        st.markdown(
            "Upload an unseen transaction batch (CSV format) to score every record, generate calibrated probabilities, "
            "and assign operational triage tiers."
        )

        up_col1, up_col2 = st.columns([2, 1])
        with up_col1:
            uploaded_file = st.file_uploader("Upload Transaction Batch (CSV)", type=["csv"])
        with up_col2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            use_demo_batch = st.button("📁 Load Demo 500-Transaction Batch", use_container_width=True)

        batch_df = None
        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                st.success(f"Uploaded batch containing `{len(batch_df):,}` rows.")
            except Exception as e:
                st.error(f"Error reading CSV: {e}")
        elif use_demo_batch or "cached_batch" in st.session_state:
            if df_reference is not None and not df_reference.empty:
                batch_df = df_reference.sample(min(500, len(df_reference)), random_state=42).copy()
                st.session_state.cached_batch = True
                st.info("Loaded demo 500-transaction sample from local dataset.")

        if batch_df is not None:
            if st.button("🚀 Execute Batch Scoring Pipeline", use_container_width=True):
                progress_bar = st.progress(0, text="Preprocessing batch features...")
                time.sleep(0.05)

                prep = model.named_steps.get("prep") if hasattr(model, "named_steps") else None
                if prep is not None:
                    expected_cols = list(dict.fromkeys(
                        list(prep.transformers_[0][2]) +
                        list(prep.transformers_[1][2]) +
                        list(prep.transformers_[2][2])
                    ))
                else:
                    expected_cols = model_meta.get("input_columns") if model_meta else None

                X_batch = prepare_inference_features(batch_df, expected_columns=expected_cols)
                progress_bar.progress(50, text="Generating model predictions & isotonic calibration...")

                probs = predict_proba(model, calibrator, X_batch)
                progress_bar.progress(85, text="Categorizing risk tiers and actions...")

                tiers = []
                actions = []
                for p in probs:
                    if p >= 0.50:
                        tiers.append("Critical")
                        actions.append("Block")
                    elif p >= 0.15:
                        tiers.append("High")
                        actions.append("Review")
                    elif p >= 0.05:
                        tiers.append("Medium")
                        actions.append("Step-Up 2FA")
                    else:
                        tiers.append("Low")
                        actions.append("Auto-Approve")

                scored_df = batch_df.copy()
                scored_df["Fraud_Probability"] = np.round(probs, 4)
                scored_df["Risk_Tier"] = tiers
                scored_df["Recommended_Action"] = actions
                progress_bar.progress(100, text="Batch scoring completed!")
                time.sleep(0.1)
                progress_bar.empty()

                k1, k2, k3, k4 = st.columns(4)
                with k1:
                    st.metric("Total Batch Scored", f"{len(scored_df):,}")
                with k2:
                    auto_app = (scored_df["Risk_Tier"] == "Low").sum()
                    st.metric("Auto-Approved (Low)", f"{auto_app:,} ({auto_app/len(scored_df)*100:.1f}%)")
                with k3:
                    review = (scored_df["Risk_Tier"].isin(["High", "Medium"])).sum()
                    st.metric("Flagged / Review", f"{review:,} ({review/len(scored_df)*100:.1f}%)")
                with k4:
                    blocked = (scored_df["Risk_Tier"] == "Critical").sum()
                    st.metric("Auto-Blocked (Critical)", f"{blocked:,} ({blocked/len(scored_df)*100:.1f}%)")

                st.markdown("#### Scored Batch Preview")
                show_cols = [c for c in ["TransactionID", "TransactionAmt", "ProductCD", "card4", "Fraud_Probability", "Risk_Tier", "Recommended_Action"] if c in scored_df.columns]
                st.dataframe(scored_df[show_cols].head(15), use_container_width=True)

                csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Scored Batch CSV",
                    data=csv_bytes,
                    file_name="ieee_fraud_scored_batch.csv",
                    mime="text/csv",
                    use_container_width=True
                )
