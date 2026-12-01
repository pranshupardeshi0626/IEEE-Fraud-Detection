-- ============================================================================
-- 01_eda_risk_analytics.sql
-- Problem-Solving Fintech Risk & Fraud Exposure Analytics (ANSI SQL / SQLite)
-- Tables: transactions (raw payment events), identity (device/network telemetry)
-- ============================================================================

-- name: product_and_card_exposure
-- Q1: Which product lines and card types concentrate the highest fraud volume & dollar loss?
WITH joined_tx AS (
    SELECT
        t.TransactionID,
        t.isFraud,
        t.TransactionAmt,
        t.ProductCD,
        COALESCE(t.card6, 'unknown') AS card_type
    FROM transactions t
    LEFT JOIN identity i
        ON t.TransactionID = i.TransactionID
),
totals AS (
    SELECT SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0.0 END) AS total_fraud_usd
    FROM joined_tx
)
SELECT
    j.ProductCD,
    j.card_type,
    COUNT(*) AS tx_count,
    SUM(j.isFraud) AS fraud_count,
    ROUND(100.0 * AVG(j.isFraud), 2) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN j.isFraud = 1 THEN j.TransactionAmt ELSE 0.0 END), 2) AS fraud_loss_usd,
    ROUND(
        100.0 * SUM(CASE WHEN j.isFraud = 1 THEN j.TransactionAmt ELSE 0.0 END)
        / NULLIF(MAX(tot.total_fraud_usd), 0.0),
        2
    ) AS pct_of_total_fraud_usd
FROM joined_tx j
CROSS JOIN totals tot
GROUP BY j.ProductCD, j.card_type
HAVING COUNT(*) >= 10
ORDER BY fraud_loss_usd DESC, fraud_rate_pct DESC;


-- name: informative_missingness_risk
-- Q2: Informative Missingness (MNAR) — Do unverified billing regions or missing device telemetry carry higher risk?
WITH joined_signals AS (
    SELECT
        t.isFraud,
        t.TransactionAmt,
        CASE WHEN t.addr1 IS NULL THEN 'Missing' ELSE 'Present' END AS addr1_status,
        CASE WHEN i.TransactionID IS NULL THEN 'No Identity Record' ELSE 'Has Identity Record' END AS identity_status
    FROM transactions t
    LEFT JOIN identity i
        ON t.TransactionID = i.TransactionID
)
SELECT
    addr1_status,
    identity_status,
    COUNT(*) AS tx_count,
    SUM(isFraud) AS fraud_count,
    ROUND(100.0 * AVG(isFraud), 2) AS fraud_rate_pct,
    ROUND(AVG(CASE WHEN isFraud = 1 THEN TransactionAmt END), 2) AS avg_fraud_ticket_usd
FROM joined_signals
GROUP BY addr1_status, identity_status
ORDER BY fraud_rate_pct DESC;


-- name: daily_temporal_regime_trend
-- Q3: Temporal Regime Shift — Track daily fraud rate alongside a causal 7-day rolling moving average
WITH daily_stats AS (
    SELECT
        CAST(TransactionDT AS INTEGER) / 86400 AS day_index,
        COUNT(*) AS daily_volume,
        SUM(isFraud) AS daily_frauds,
        ROUND(100.0 * AVG(isFraud), 2) AS daily_fraud_rate_pct,
        ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0.0 END), 2) AS daily_fraud_usd
    FROM transactions
    GROUP BY CAST(TransactionDT AS INTEGER) / 86400
)
SELECT
    day_index,
    daily_volume,
    daily_frauds,
    daily_fraud_rate_pct,
    daily_fraud_usd,
    ROUND(
        AVG(daily_fraud_rate_pct) OVER (
            ORDER BY day_index
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ),
        2
    ) AS rolling_7d_fraud_rate_pct
FROM daily_stats
ORDER BY day_index;


-- name: device_email_risk_cohorts
-- Q4: High-Risk Device & Email Provider Cohorts (Multi-table LEFT JOIN + Window Ranking)
SELECT
    COALESCE(i.DeviceType, 'missing') AS device_type,
    COALESCE(t.P_emaildomain, 'missing') AS purchaser_email,
    COUNT(*) AS tx_count,
    SUM(t.isFraud) AS fraud_count,
    ROUND(100.0 * AVG(t.isFraud), 2) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN t.isFraud = 1 THEN t.TransactionAmt ELSE 0.0 END), 2) AS fraud_loss_usd,
    RANK() OVER (ORDER BY AVG(t.isFraud) DESC, COUNT(*) DESC) AS risk_rank
FROM transactions t
LEFT JOIN identity i
    ON t.TransactionID = i.TransactionID
GROUP BY COALESCE(i.DeviceType, 'missing'), COALESCE(t.P_emaildomain, 'missing')
HAVING COUNT(*) >= 10
ORDER BY risk_rank
LIMIT 15;


-- name: rapid_velocity_burst_risk
-- Q5: Card-Testing / Bot Attack Velocity — Compare fraud rates across repeat card attempts by card profile
WITH ordered_events AS (
    SELECT
        TransactionID,
        isFraud,
        TransactionAmt,
        TransactionDT - LAG(TransactionDT) OVER (
            PARTITION BY card1, card4, card6
            ORDER BY TransactionDT, TransactionID
        ) AS seconds_since_prev
    FROM transactions
)
SELECT
    CASE
        WHEN seconds_since_prev IS NULL THEN '1_first_seen_card'
        WHEN seconds_since_prev <= 300 THEN '2_rapid_burst_le_5min'
        WHEN seconds_since_prev <= 3600 THEN '3_same_hour_5m_to_60m'
        ELSE '4_normal_gt_1hr'
    END AS velocity_bucket,
    COUNT(*) AS tx_count,
    SUM(isFraud) AS fraud_count,
    ROUND(100.0 * AVG(isFraud), 2) AS fraud_rate_pct,
    ROUND(AVG(TransactionAmt), 2) AS avg_ticket_usd
FROM ordered_events
GROUP BY velocity_bucket
ORDER BY velocity_bucket;
