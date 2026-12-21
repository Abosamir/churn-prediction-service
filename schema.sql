CREATE TABLE predictions (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    -- Input features (15 columns)

    senior_citizen SMALLINT NOT NULL
        CHECK (senior_citizen IN (0, 1)),

    partner VARCHAR(3) NOT NULL
        CHECK (partner IN ('Yes', 'No')),

    dependents VARCHAR(3) NOT NULL
        CHECK (dependents IN ('Yes', 'No')),

    tenure INTEGER NOT NULL
        CHECK (tenure >= 0 AND tenure <= 100),

    internet_service VARCHAR(20) NOT NULL
        CHECK (internet_service IN ('DSL', 'Fiber optic', 'No')),

    online_security VARCHAR(20) NOT NULL
        CHECK (online_security IN ('No', 'Yes', 'No internet service')),

    online_backup VARCHAR(20) NOT NULL
        CHECK (online_backup IN ('No', 'Yes', 'No internet service')),

    device_protection VARCHAR(20) NOT NULL
        CHECK (device_protection IN ('No', 'Yes', 'No internet service')),

    tech_support VARCHAR(20) NOT NULL
        CHECK (tech_support IN ('No', 'Yes', 'No internet service')),

    streaming_tv VARCHAR(20) NOT NULL
        CHECK (streaming_tv IN ('No', 'Yes', 'No internet service')),

    streaming_movies VARCHAR(20) NOT NULL
        CHECK (streaming_movies IN ('No', 'Yes', 'No internet service')),

    contract VARCHAR(20) NOT NULL
        CHECK (contract IN ('Month-to-month', 'One year', 'Two year')),

    paperless_billing VARCHAR(3) NOT NULL
        CHECK (paperless_billing IN ('Yes', 'No')),

    payment_method VARCHAR(40) NOT NULL
        CHECK (payment_method IN (
            'Electronic check',
            'Mailed check',
            'Bank transfer (automatic)',
            'Credit card (automatic)'
        )),

    monthly_charges NUMERIC(6,2) NOT NULL
        CHECK (monthly_charges > 0 AND monthly_charges <= 200),

    -- Model prediction (probability)

    churn_probability DOUBLE PRECISION NOT NULL
        CHECK (churn_probability >= 0 AND churn_probability <= 1),

    -- Automatically generated timestamp

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);