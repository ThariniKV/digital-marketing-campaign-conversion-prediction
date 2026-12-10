import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------------------------------------------------------
# 1. Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Campaign Conversion Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# 2. Custom styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F5F7FB;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }
    .hero {
        background: linear-gradient(115deg, #102A43 0%, #176B87 100%);
        padding: 30px 34px;
        border-radius: 18px;
        color: white;
        margin-bottom: 22px;
    }
    .hero h1 {
        color: white;
        font-size: 2.15rem;
        margin-bottom: 8px;
    }
    .hero p {
        color: #E5F2F7;
        font-size: 1rem;
        margin-bottom: 0;
    }
    .section-card {
        background: white;
        border: 1px solid #E5EAF0;
        border-radius: 14px;
        padding: 18px 20px 8px 20px;
        margin-bottom: 14px;
    }
    .result-card {
        background: white;
        border: 1px solid #DCE5ED;
        border-radius: 16px;
        padding: 24px;
        margin-top: 12px;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #E5EAF0;
        padding: 16px;
        border-radius: 12px;
    }
    div.stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background-color: #176B87;
        color: white;
        border: 0;
        border-radius: 9px;
        min-height: 2.8rem;
        font-weight: 600;
    }
    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        background-color: #102A43;
        color: white;
        border: 0;
    }
    [data-testid="stSidebar"] {
        background-color: #EDF3F7;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# 3. Load saved model artifacts
# ---------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "Model" / "campaign_conversion_model.pkl"

if not MODEL_PATH.exists():
    st.error(
        "The saved model file could not be found. "
        "Check that Model/campaign_conversion_model.pkl exists "
        "inside the project folder."
    )
    st.stop()

try:
    artifacts = joblib.load(MODEL_PATH)

    scaler = artifacts["scaler"]
    encoder = artifacts["encoder"]
    model = artifacts["model"]
    threshold = artifacts["threshold"]

    features = artifacts["features"]
    numerical_features = artifacts["numerical_features"]
    categorical_features = artifacts["categorical_features"]

except Exception as error:
    st.error(f"Unable to load the saved model components: {error}")
    st.stop()

# ---------------------------------------------------------
# 4. Sidebar information
# ---------------------------------------------------------
with st.sidebar:
    st.title("📊 Project Details")
    st.markdown("**Digital Marketing Campaign Conversion Prediction**")
    st.divider()

    st.markdown("### About this application")
    st.write(
        "This application uses a trained machine-learning model "
        "to estimate the likelihood of a customer conversion from "
        "the customer and campaign information entered."
    )

    st.markdown("### Model information")
    st.write("**Model:** Gradient Boosting pipeline")
    st.write(f"**Decision threshold:** {threshold:.2f}")
    st.write(f"**Input features:** {len(features)}")

    st.divider()
    st.caption(
        "Developed as a Data Science & AI capstone project."
    )

# ---------------------------------------------------------
# 5. Application header
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>📈 Campaign Conversion Predictor</h1>
        <p>
            Explore the estimated likelihood of customer conversion
            using customer, campaign and engagement information.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# Model status
status_col1, status_col2, status_col3 = st.columns(3)
with status_col1:
    st.metric("Model status", "Loaded")
with status_col2:
    st.metric("Input features", str(len(features)))
with status_col3:
    st.metric("Decision threshold", f"{threshold:.0%}")

st.write(
    "Complete the details below and select **Predict Conversion** "
    "to generate a model estimate."
)

# ---------------------------------------------------------
# 6. Customer and campaign input form
# ---------------------------------------------------------
with st.form("campaign_prediction_form"):
    st.markdown("### 1. Customer profile")
    st.caption("Enter the customer's basic information.")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Customer age",
            min_value=18,
            max_value=69,
            value=35
        )
        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

    with col2:
        income = st.number_input(
            "Annual income",
            min_value=20014.0,
            max_value=149986.0,
            value=60000.0,
            step=1000.0
        )
        previous_purchases = st.number_input(
            "Previous purchases",
            min_value=0,
            max_value=9,
            value=2
        )

    with col3:
        loyalty_points = st.number_input(
            "Loyalty points",
            min_value=0,
            max_value=4999,
            value=1000
        )

    st.divider()
    st.markdown("### 2. Campaign information")
    st.caption("Choose the campaign channel and campaign type.")

    col4, col5 = st.columns(2)

    with col4:
        campaign_channel = st.selectbox(
            "Campaign channel",
            ["Email", "Social Media", "SEO", "PPC", "Referral"]
        )

    with col5:
        campaign_type = st.selectbox(
            "Campaign type",
            ["Awareness", "Consideration", "Conversion", "Retention"]
        )

    st.divider()
    st.markdown("### 3. Campaign engagement")
    st.caption("Enter the campaign spend and observed engagement values.")

    col6, col7 = st.columns(2)

    with col6:
        ad_spend = st.number_input(
            "Advertising spend",
            min_value=100.05,
            max_value=9997.91,
            value=2500.0,
            step=100.0
        )
        click_through_rate = st.number_input(
            "Click-through rate",
            min_value=0.010005,
            max_value=0.299968,
            value=0.08,
            format="%.5f"
        )
        website_visits = st.number_input(
            "Website visits",
            min_value=0,
            max_value=49,
            value=10
        )
        pages_per_visit = st.number_input(
            "Pages per visit",
            min_value=1,
            max_value=200,
            value=3
        )

    with col7:
        time_on_site = st.number_input(
            "Time on site",
            min_value=0.5017,
            max_value=14.9953,
            value=5.0
        )
        social_shares = st.number_input(
            "Social shares",
            min_value=0,
            max_value=99,
            value=20
        )
        email_opens = st.number_input(
            "Email opens",
            min_value=0,
            max_value=19,
            value=5
        )
        email_clicks = st.number_input(
            "Email clicks",
            min_value=0,
            max_value=9,
            value=2
        )

    st.divider()
    submit_button = st.form_submit_button(
        "🔍 Predict Conversion",
        use_container_width=True
    )

# ---------------------------------------------------------
# 7. Prepare inputs and generate prediction
# ---------------------------------------------------------
if submit_button:
    input_data = {
        "Age": age,
        "Gender": gender,
        "Income": income,
        "CampaignChannel": campaign_channel,
        "CampaignType": campaign_type,
        "PreviousPurchases": previous_purchases,
        "LoyaltyPoints": loyalty_points,
        "AdSpend": ad_spend,
        "ClickThroughRate": click_through_rate,
        "WebsiteVisits": website_visits,
        "PagesPerVisit": pages_per_visit,
        "TimeOnSite": time_on_site,
        "SocialShares": social_shares,
        "EmailOpens": email_opens,
        "EmailClicks": email_clicks
    }

    try:
        input_df = pd.DataFrame([input_data])
        input_df = input_df[features]

        input_scaled = input_df.copy()
        input_scaled[numerical_features] = scaler.transform(
            input_df[numerical_features]
        )

        input_encoded = encoder.transform(input_scaled)

        probability = float(
            model.predict_proba(input_encoded)[0][1]
        )
        prediction = int(probability >= threshold)

        st.divider()
        st.markdown("## 4. Prediction result")

        result_col1, result_col2 = st.columns([1, 1])

        with result_col1:
            st.metric(
                "Estimated conversion probability",
                f"{probability:.2%}"
            )
            st.progress(probability)

        with result_col2:
            if prediction == 1:
                st.success(
                    "### Likely to convert\n\n"
                    "The model's estimated probability is at or above "
                    "the selected decision threshold."
                )
            else:
                st.warning(
                    "### Unlikely to convert\n\n"
                    "The model's estimated probability is below "
                    "the selected decision threshold."
                )

        st.caption(
            f"Classification threshold: {threshold:.0%}. "
            "The predicted class is determined by comparing the "
            "estimated probability with this threshold."
        )

        st.info(
            "This result is a model-generated estimate, not a guarantee "
            "of customer behaviour. Actual conversion outcomes may differ."
        )

    except Exception as error:
        st.error(
            "The application could not generate a prediction. "
            f"Technical details: {error}"
        )

# ---------------------------------------------------------
# 8. Footer and model-use note
# ---------------------------------------------------------
st.divider()
st.caption(
    "Digital Marketing Campaign Conversion Prediction | "
    "Data Science & AI Capstone Project"
)
st.caption(
    "Note: This application uses customer and campaign engagement "
    "inputs. Confirm that these inputs are available at the intended "
    "prediction time before using the model for live campaign decisions."
)
