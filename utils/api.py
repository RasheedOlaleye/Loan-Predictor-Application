import os

import requests

# ==========================================
# FastAPI Endpoint
# ==========================================

API_URL = os.getenv(
    "API_URL",
    "https://loan-predictor-application-production.up.railway.app/predict",
)


# ==========================================
# Prediction Function
# ==========================================

def predict(data: dict):
    """
    Send prediction request to FastAPI.

    Parameters
    ----------
    data : dict
        Loan information.

    Returns
    -------
    dict
        Prediction response.
    """

    try:

        response = requests.post(
            API_URL,
            json=data,
            timeout=30,
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.ConnectionError:

        raise Exception(
            "Unable to connect to the FastAPI server."
        )

    except requests.exceptions.Timeout:

        raise Exception(
            "The request timed out."
        )

    except requests.exceptions.HTTPError as e:

        raise Exception(
            f"API Error: {e.response.text}"
        )

    except requests.exceptions.RequestException as e:

        raise Exception(
            f"Request failed: {e}"
        )