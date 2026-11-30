"""Exploratory Data Analysis & Data Health inspection view."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def render_eda_view(df: pd.DataFrame):
    """Render interactive data health, missingness profiles, and segment fraud rates."""
    st.markdown("## 🔍 Exploratory Data Analysis & Data Health")
    st.markdown(
        "Diagnose data hygiene, identify informative null patterns, and isolate high-risk customer segments."
    )

    tab_health, tab_explorer = st.tabs(["📋 Data Health & Missingness", "🔬 Cohort & Segment Explorer"])

    with tab_health:
        st.subheader("Informative Missingness Across Column Families")
        st.markdown(
            "In IEEE-CIS transactions, missing fields are often **non-random** (MNAR). Missing billing addresses "
            "or absent device fingerprints carry significant predictive signal for fraud."
        )

        col_groups = {
            "Identity (`id_01`–`id_38`)": [c for c in df.columns if c.startswith("id_")],
            "Cards (`card1`–`card6`)": [c for c in df.columns if c.startswith("card")],
            "Vesta Columns (`V1`–`V339`)": [c for c in df.columns if c.startswith("V")],
            "Address & Distance (`addr/dist`)": [c for c in df.columns if "addr" in c or "dist" in c],
            "Email Domains (`P/R_email`)": [c for c in df.columns if "email" in c]
        }

        group_stats = []
        for grp_name, cols in col_groups.items():
            if cols:
                sub_df = df[cols]
                total_cells = sub_df.size
                missing_cells = sub_df.isna().sum().sum()
                pct_missing = (missing_cells / total_cells * 100) if total_cells > 0 else 0
                group_stats.append({
                    "Feature Family": grp_name,
                    "Total Columns": len(cols),
                    "Avg Missingness (%)": pct_missing
                })

        stats_df = pd.DataFrame(group_stats).sort_values("Avg Missingness (%)", ascending=False)

        fig_null = px.bar(
            stats_df,
            x="Avg Missingness (%)",
            y="Feature Family",
            orientation="h",
            text=stats_df["Avg Missingness (%)"].apply(lambda x: f"{x:.1f}%"),
            color="Avg Missingness (%)",
            color_continuous_scale=["#00D4FF", "#FFB800", "#FF4B4B"],
            labels={"Avg Missingness (%)": "Average Missingness (%)", "Feature Family": "Column Family"}
        )
        fig_null.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig_null, use_container_width=True)

        # Missingness vs Fraud Odds table
        st.markdown("#### Empirical Fraud Odds on Missing Signals")
        odds_rows = []
        for col, label in [("addr1", "Billing Address (addr1)"), ("dist1", "Distance (dist1)"), ("DeviceType", "Device Profile")]:
            if col in df.columns and "isFraud" in df.columns:
                present_rate = df[df[col].notna()]["isFraud"].mean() * 100
                missing_rate = df[df[col].isna()]["isFraud"].mean() * 100
                odds_rows.append({
                    "Signal": label,
                    "Fraud Rate when Present": f"{present_rate:.2f}%",
                    "Fraud Rate when Missing": f"{missing_rate:.2f}%",
                    "Risk Multiplier": f"{missing_rate / max(present_rate, 0.01):.1f}x higher risk"
                })
        if odds_rows:
            st.dataframe(pd.DataFrame(odds_rows), use_container_width=True)

    with tab_explorer:
        st.subheader("Interactive Cohort Risk Analysis")
        st.markdown("Filter transaction cohorts by card brand, device environment, and email providers.")

        c1, c2, c3 = st.columns(3)
        with c1:
            card_options = ["All"] + sorted([str(x) for x in df["card4"].dropna().unique()]) if "card4" in df.columns else ["All"]
            selected_card = st.selectbox("Card Brand (`card4`)", card_options)
        with c2:
            device_options = ["All"] + sorted([str(x) for x in df["DeviceType"].dropna().unique()]) if "DeviceType" in df.columns else ["All"]
            selected_device = st.selectbox("Device Type (`DeviceType`)", device_options)
        with c3:
            if "P_emaildomain" in df.columns:
                top_emails = df["P_emaildomain"].value_counts().head(8).index.tolist()
                email_options = ["All"] + top_emails
            else:
                email_options = ["All"]
            selected_email = st.selectbox("Email Provider (`P_emaildomain`)", email_options)

        # Filter dataset
        filtered = df.copy()
        if selected_card != "All" and "card4" in filtered.columns:
            filtered = filtered[filtered["card4"].astype(str) == selected_card]
        if selected_device != "All" and "DeviceType" in filtered.columns:
            filtered = filtered[filtered["DeviceType"].astype(str) == selected_device]
        if selected_email != "All" and "P_emaildomain" in filtered.columns:
            filtered = filtered[filtered["P_emaildomain"].astype(str) == selected_email]

        st.markdown(f"**Cohort Sample Size:** `{len(filtered):,}` records")

        if len(filtered) > 0 and "isFraud" in filtered.columns:
            cohort_fraud_rate = filtered["isFraud"].mean() * 100
            cohort_total_vol = filtered["TransactionAmt"].sum() if "TransactionAmt" in filtered.columns else 0.0
            baseline_fraud_rate = df["isFraud"].mean() * 100

            k1, k2, k3 = st.columns(3)
            with k1:
                delta_str = f"{cohort_fraud_rate - baseline_fraud_rate:+.2f}% vs Baseline"
                st.metric("Cohort Fraud Rate", f"{cohort_fraud_rate:.2f}%", delta=delta_str, delta_color="inverse")
            with k2:
                st.metric("Cohort Financial Flow", f"${cohort_total_vol:,.0f}")
            with k3:
                st.metric("Cohort Fraud Count", f"{int(filtered['isFraud'].sum())} incidents")

            # Distribution chart of cohort
            fig_hist = px.histogram(
                filtered,
                x="TransactionAmt",
                color="isFraud",
                nbins=40,
                color_discrete_map={0: "#00D4FF", 1: "#FF4B4B"},
                labels={"TransactionAmt": "Transaction Amount ($)", "isFraud": "Is Fraud", "count": "Count"},
                title="Cohort Transaction Amount Distribution"
            )
            fig_hist.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=20, r=20, t=40, b=20)
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.warning("No transactions match the selected filter criteria.")
