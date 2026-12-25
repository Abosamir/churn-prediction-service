import pandas as pd
import pytest
from churn.features import add_features


def make_customer():
    customer = {
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.0,
    }

    return pd.DataFrame([customer])


def test_tenure_zero_is_safe():
    # Arrange
    customer = make_customer()
    customer.loc[0, "tenure"] = 0
    customer.loc[0, "MonthlyCharges"] = 50

    # Act
    result = add_features(customer)

    # Assert
    assert result.loc[0, "monthly_charge_per_tenure"] == pytest.approx(50)


def test_add_features_does_not_mutate_input():
    # Arrange
    customer = make_customer()
    original = customer.copy()

    # Act
    add_features(customer)

    # Assert
    pd.testing.assert_frame_equal(customer, original)

def test_unknown_binary_value_raises():

    customer = make_customer()
    customer.loc[0, "Partner"] = "maybe"

    with pytest.raises(ValueError, match="Partner"):
        add_features(customer)

def test_unknown_binary_value_raises():

    # Arrange
    customer = make_customer()
    customer.loc[0, "Partner"] = "maybe"

    # Act

    with pytest.raises(ValueError, match="Partner"):
        add_features(customer)


@pytest.mark.parametrize("tenure, expected", [
    (0, "0-12"),
    (12, "0-12"),
    (13, "13-24"),
    (72, "49-72"),
])
def test_tenure_bucket_edges(tenure, expected):
    customer = make_customer()
    customer.loc[0, "tenure"] = tenure

    result = add_features(customer)

    assert result.loc[0, "tenure_bucket"] == expected


def test_services_count():
    customer = make_customer()  # OnlineBackup and StreamingTV are "Yes"

    result = add_features(customer)

    assert result.loc[0, "services_count"] == 2


@pytest.mark.parametrize("method, expected", [
    ("Credit card (automatic)", 1),
    ("Electronic check", 0),
])
def test_has_auto_payment(method, expected):
    customer = make_customer()
    customer.loc[0, "PaymentMethod"] = method

    result = add_features(customer)

    assert result.loc[0, "has_auto_payment"] == expected


def test_binary_columns_mapped():
    customer = make_customer()  # Partner "Yes", Dependents "No"

    result = add_features(customer)

    assert result.loc[0, "Partner"] == 1
    assert result.loc[0, "Dependents"] == 0