-- ============================================================================
-- 02_feature_engineering.sql
-- Zero-Leakage Point-in-Time SQL Feature Engineering Pipeline
-- Joins transactions + identity and derives temporal, MNAR, and causal
-- cardholder velocity features using strict preceding window frames.
-- ============================================================================

-- name: point_in_time_features
WITH joined AS (
    SELECT
        t.TransactionID,
        t.TransactionDT,
        t.TransactionAmt,
        t.ProductCD,
        t.card1,
        t.card2,
        t.card3,
        t.card4,
        t.card5,
        t.card6,
        t.addr1,
        t.dist1,
        t.P_emaildomain,
        t.R_emaildomain,
        t.isFraud,
        i.id_01,
        i.DeviceType,
        i.DeviceInfo
    FROM transactions t
    LEFT JOIN identity i
        ON t.TransactionID = i.TransactionID
),
windowed AS (
    SELECT
        *,
        -- Causal cardholder velocity (strictly prior rows: zero future leakage)
        COUNT(*) OVER (
            PARTITION BY card1, card2, card3, card5, addr1
            ORDER BY TransactionDT ASC, TransactionID ASC
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_count,
        CAST(
            TransactionDT - LAG(TransactionDT) OVER (
                PARTITION BY card1, card2, card3, card5, addr1
                ORDER BY TransactionDT ASC, TransactionID ASC
            ) AS REAL
        ) AS seconds_since_prev,
        CAST(
            AVG(TransactionAmt) OVER (
                PARTITION BY card1, card2, card3, card5, addr1
                ORDER BY TransactionDT ASC, TransactionID ASC
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ) AS REAL
        ) AS prior_mean_amount
    FROM joined
)
SELECT
    TransactionID,
    TransactionDT,
    TransactionAmt,
    isFraud,
    -- Temporal cycle features
    CAST(TransactionDT AS INTEGER) / 3600 % 24 AS hour_of_day,
    CAST(TransactionDT AS INTEGER) / 86400 % 7 AS day_of_week,
    -- Amount anomaly indicators
    CASE
        WHEN ABS(TransactionAmt - CAST(TransactionAmt AS INTEGER)) < 1e-9 THEN 1
        ELSE 0
    END AS amt_is_whole,
    -- Informative missingness (MNAR) flags
    CASE WHEN id_01 IS NOT NULL THEN 1 ELSE 0 END AS has_identity,
    CASE WHEN addr1 IS NULL THEN 1 ELSE 0 END AS addr1_missing,
    CASE WHEN dist1 IS NULL THEN 1 ELSE 0 END AS dist1_missing,
    CASE WHEN R_emaildomain IS NULL THEN 1 ELSE 0 END AS r_email_missing,
    CASE
        WHEN P_emaildomain IS NOT NULL
         AND R_emaildomain IS NOT NULL
         AND P_emaildomain = R_emaildomain THEN 1
        ELSE 0
    END AS email_match,
    CASE
        WHEN LOWER(DeviceType) = 'mobile' THEN 1
        WHEN LOWER(DeviceType) = 'desktop' THEN 0
        ELSE NULL
    END AS device_is_mobile,
    -- Causal entity velocity features
    prior_count,
    seconds_since_prev,
    prior_mean_amount,
    CASE
        WHEN prior_mean_amount IS NOT NULL AND prior_mean_amount > 0
        THEN CAST(TransactionAmt AS REAL) / prior_mean_amount
        ELSE NULL
    END AS amount_vs_prior_mean
FROM windowed
ORDER BY TransactionDT ASC, TransactionID ASC;
