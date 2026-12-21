import os
import psycopg
from dotenv import load_dotenv


load_dotenv()


def get_connection():
    """
    Establish and return a PostgreSQL connection.

    Raises:
        KeyError: If a required environment setting is missing.
        psycopg.OperationalError: If PostgreSQL is unavailable.
    """

    db_host = os.environ["DB_HOST"]
    db_port = os.environ["DB_PORT"]
    db_name = os.environ["DB_NAME"]
    db_user = os.environ["DB_USER"]
    db_password = os.environ["DB_PASSWORD"]

    return psycopg.connect(
        host=db_host,
        port=db_port,
        dbname=db_name,
        user=db_user,
        password=db_password
    )


def log_prediction(data, churn_probability):
    """
    Save a customer's input features and churn probability to PostgreSQL.

    Args:
        data (dict): Dictionary containing the 15 customer input features.
        churn_probability (float): Model-generated churn probability (0 to 1).

    Raises:
        psycopg.OperationalError: If PostgreSQL is unavailable.
        psycopg.Error: If the database query fails.
    """

    row = {**data, "churn_probability": churn_probability}

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO predictions (
                senior_citizen,
                partner,
                dependents,
                tenure,
                internet_service,
                online_security,
                online_backup,
                device_protection,
                tech_support,
                streaming_tv,
                streaming_movies,
                contract,
                paperless_billing,
                payment_method,
                monthly_charges,
                churn_probability
            )
            VALUES (
                %(SeniorCitizen)s,
                %(Partner)s,
                %(Dependents)s,
                %(tenure)s,
                %(InternetService)s,
                %(OnlineSecurity)s,
                %(OnlineBackup)s,
                %(DeviceProtection)s,
                %(TechSupport)s,
                %(StreamingTV)s,
                %(StreamingMovies)s,
                %(Contract)s,
                %(PaperlessBilling)s,
                %(PaymentMethod)s,
                %(MonthlyCharges)s,
                %(churn_probability)s
            )
            """,
            row
        )
