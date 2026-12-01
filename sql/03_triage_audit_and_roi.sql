-- ============================================================================
-- 03_triage_audit_and_roi.sql
-- Post-Scoring Payment Decisioning Audit, Top-1% Queue & Financial ROI
-- Tables: scores (model outputs), transactions (ground truth & TransactionAmt)
-- Cost assumptions: $5/alert review, $10 false-decline friction, 1.0x fraud loss
-- ============================================================================

-- name: risk_tier_breakdown
-- Q1: Operational workload & fraud capture across the 4-tier payment decisioning policy
WITH tiered AS (
    SELECT
        s.TransactionID,
        s.risk_score,
        s.calibrated_probability,
        s.review,
        t.isFraud,
        t.TransactionAmt,
        CASE
            WHEN s.calibrated_probability >= 0.50 THEN '4_CRITICAL_IMMEDIATE_BLOCK'
            WHEN s.calibrated_probability >= 0.15 THEN '3_HIGH_MANUAL_REVIEW'
            WHEN s.calibrated_probability >= 0.05 THEN '2_MEDIUM_STEP_UP_2FA'
            ELSE '1_LOW_AUTO_APPROVE'
        END AS risk_tier
    FROM scores s
    INNER JOIN transactions t
        ON s.TransactionID = t.TransactionID
)
SELECT
    risk_tier,
    COUNT(*) AS tx_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS volume_share_pct,
    SUM(isFraud) AS confirmed_frauds,
    ROUND(100.0 * AVG(isFraud), 2) AS precision_pct,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0.0 END), 2) AS fraud_dollars_in_tier
FROM tiered
GROUP BY risk_tier
ORDER BY risk_tier;


-- name: top_1pct_queue_and_roi
-- Q2: Top-1% Analyst Review Queue KPIs & Net Financial Cost Savings vs. No-Model Baseline
WITH ranked_scores AS (
    SELECT
        s.TransactionID,
        s.risk_score,
        s.calibrated_probability,
        t.isFraud,
        t.TransactionAmt,
        NTILE(100) OVER (ORDER BY s.risk_score DESC, s.TransactionID ASC) AS risk_percentile
    FROM scores s
    INNER JOIN transactions t
        ON s.TransactionID = t.TransactionID
),
flagged_summary AS (
    SELECT
        COUNT(*) AS total_scored,
        SUM(isFraud) AS total_frauds,
        SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0.0 END) AS baseline_no_model_loss_usd,
        SUM(CASE WHEN risk_percentile = 1 THEN 1 ELSE 0 END) AS top1_reviewed,
        SUM(CASE WHEN risk_percentile = 1 AND isFraud = 1 THEN 1 ELSE 0 END) AS top1_frauds_caught,
        SUM(CASE WHEN risk_percentile = 1 AND isFraud = 0 THEN 1 ELSE 0 END) AS top1_false_positives,
        SUM(CASE WHEN risk_percentile = 1 AND isFraud = 1 THEN TransactionAmt ELSE 0.0 END) AS top1_fraud_dollars_caught,
        SUM(CASE WHEN risk_percentile > 1 AND isFraud = 1 THEN TransactionAmt ELSE 0.0 END) AS uncaught_fraud_dollars
    FROM ranked_scores
)
SELECT
    total_scored,
    total_frauds,
    top1_reviewed,
    top1_frauds_caught,
    ROUND(100.0 * top1_frauds_caught / NULLIF(top1_reviewed, 0), 2) AS precision_at_1pct,
    ROUND(100.0 * top1_frauds_caught / NULLIF(total_frauds, 0), 2) AS recall_at_1pct,
    ROUND(
        100.0 * top1_fraud_dollars_caught / NULLIF(baseline_no_model_loss_usd, 0.0),
        2
    ) AS fraud_dollars_captured_at_1pct,
    ROUND(top1_reviewed * 5.0, 2) AS review_labor_cost_usd,
    ROUND(top1_false_positives * 10.0, 2) AS false_decline_friction_usd,
    ROUND(uncaught_fraud_dollars, 2) AS uncaught_fraud_loss_usd,
    ROUND(
        baseline_no_model_loss_usd - (
            (top1_reviewed * 5.0) + (top1_false_positives * 10.0) + uncaught_fraud_dollars
        ),
        2
    ) AS net_savings_vs_no_model_usd
FROM flagged_summary;
