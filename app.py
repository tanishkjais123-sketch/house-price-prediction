import sklearn
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# =====================================
# 2. LOAD MODEL AND DATASET
# =====================================

BASE_DIR = Path(__file__).resolve().parent
st.write("Scikit-learn Version:", sklearn.__version__)

model = joblib.load(
    BASE_DIR / "models" / "house_price_pipeline_15.pkl"
)

df = pd.read_csv(
    BASE_DIR / "dataset" / "train.csv"
)

# =====================================
# 3. SELECT MODEL FEATURES
# =====================================

selected_features = [
    "OverallQual",
    "GrLivArea",
    "TotalBsmtSF",
    "LotArea",
    "YearBuilt",
    "YearRemodAdd",
    "FullBath",
    "BedroomAbvGr",
    "TotRmsAbvGrd",
    "GarageCars",
    "Neighborhood",
    "HouseStyle",
    "KitchenQual",
    "MSZoning",
    "ExterQual"
]

X = df[selected_features]

numerical_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

# =====================================
# 4. USER-FRIENDLY LABELS
# =====================================

numerical_labels = {
    "OverallQual": "Overall House Quality (1-10)",
    "GrLivArea": "Above-Ground Living Area (sq ft)",
    "TotalBsmtSF": "Total Basement Area (sq ft)",
    "LotArea": "Total Plot Area (sq ft)",
    "YearBuilt": "Year of Construction",
    "YearRemodAdd": "Year of Last Renovation",
    "FullBath": "Number of Full Bathrooms",
    "BedroomAbvGr": "Number of Bedrooms",
    "TotRmsAbvGrd": "Total Rooms (excluding bathrooms)",
    "GarageCars": "Garage Capacity (Cars)"
}

numerical_help = {
    "OverallQual": "Overall material and finish quality, rated from 1 to 10.",
    "GrLivArea": "Total living area above ground, measured in square feet.",
    "TotalBsmtSF": "Total basement area in square feet.",
    "LotArea": "Total land area of the property in square feet.",
    "YearBuilt": "The year in which the house was originally constructed.",
    "YearRemodAdd": "The year of the last remodeling or addition.",
    "FullBath": "Number of full bathrooms above ground.",
    "BedroomAbvGr": "Number of bedrooms above ground.",
    "TotRmsAbvGrd": "Total rooms above ground, excluding bathrooms.",
    "GarageCars": "Garage capacity measured by the number of cars."
}

categorical_labels = {
    "Neighborhood": "Neighborhood (Ames, Iowa)",
    "HouseStyle": "House Style",
    "KitchenQual": "Kitchen Quality",
    "MSZoning": "Residential / Commercial Zoning",
    "ExterQual": "Exterior Quality"
}

# =====================================
# 5. CATEGORY MAPPINGS
# =====================================

display_options = {
    "KitchenQual": {
        "Excellent": "Ex",
        "Good": "Gd",
        "Typical / Average": "TA",
        "Fair": "Fa"
    },

    "ExterQual": {
        "Excellent": "Ex",
        "Good": "Gd",
        "Typical / Average": "TA",
        "Fair": "Fa"
    }
}

house_style_options = {
    "One Story": "1Story",
    "One and Half Story - Finished": "1.5Fin",
    "One and Half Story - Unfinished": "1.5Unf",
    "Two Story": "2Story",
    "Two and Half Story - Finished": "2.5Fin",
    "Two and Half Story - Unfinished": "2.5Unf",
    "Split Foyer": "SFoyer",
    "Split Level": "SLvl"
}

zoning_options = {
    "Floating Village Residential": "FV",
    "Residential Low Density": "RL",
    "Residential Medium Density": "RM",
    "Residential High Density": "RH",
    "Commercial": "C (all)"
}

neighborhood_options = {
    "Bloomington Heights": "Blmngtn",
    "Bluestem": "Blueste",
    "Briardale": "BrDale",
    "Brookside": "BrkSide",
    "Clear Creek": "ClearCr",
    "College Creek": "CollgCr",
    "Crawford": "Crawfor",
    "Edwards": "Edwards",
    "Gilbert": "Gilbert",
    "Iowa DOT and Railroad": "IDOTRR",
    "Meadow Village": "MeadowV",
    "Mitchell": "Mitchel",
    "North Ames": "Names",
    "Northridge": "NoRidge",
    "Northpark Villa": "NPkVill",
    "Northridge Heights": "NridgHt",
    "Northwest Ames": "NWAmes",
    "Old Town": "OldTown",
    "South and West of Iowa State University": "SWISU",
    "Sawyer": "Sawyer",
    "Sawyer West": "SawyerW",
    "Somerset": "Somerst",
    "Stone Brook": "StoneBr",
    "Timberland": "Timber",
    "Veenker": "Veenker"
}

# =====================================
# 6. APP HEADING
# =====================================

st.title("🏠 House Price Prediction")

st.write(
    "Enter the house details below to estimate its sale price."
)

st.divider()

# =====================================
# 7. INPUT FORM
# =====================================

input_data = {}

with st.form("house_prediction_form"):

    st.subheader("Property Information")

    # Integer and decimal columns

    integer_columns = [
        "OverallQual",
        "YearBuilt",
        "YearRemodAdd",
        "FullBath",
        "BedroomAbvGr",
        "TotRmsAbvGrd",
        "GarageCars"
    ]

    for i, col in enumerate(numerical_columns):

        is_integer = col in integer_columns

        if is_integer:
            default_value = int(X[col].median())
            min_value = int(X[col].min())
            max_value = int(X[col].max())
            step_value = 1

        else:
            default_value = float(X[col].median())
            min_value = float(X[col].min())
            max_value = float(X[col].max())
            step_value = 0.1

        if i % 2 == 0:
            col1, col2 = st.columns(2)

        current_column = col1 if i % 2 == 0 else col2

        with current_column:

            input_data[col] = st.number_input(
                numerical_labels[col],
                min_value=min_value,
                max_value=max_value,
                value=default_value,
                step=step_value,
                help=numerical_help[col],
                key=col
            )

    st.divider()

    st.subheader("Location and Quality")

    # Categorical inputs

    for i, col in enumerate(categorical_columns):

        if i % 2 == 0:
            col1, col2 = st.columns(2)

        current_column = col1 if i % 2 == 0 else col2

        with current_column:

            if col in display_options:
                mapping = display_options[col]

            elif col == "HouseStyle":
                mapping = house_style_options

            elif col == "MSZoning":
                mapping = zoning_options

            elif col == "Neighborhood":
                mapping = neighborhood_options

            else:
                mapping = None

            if mapping is not None:

                available_options = {
                    label: code
                    for label, code in mapping.items()
                    if code in X[col].dropna().unique()
                }

                selected_label = st.selectbox(
                    categorical_labels[col],
                    options=list(available_options.keys()),
                    key=col
                )

                input_data[col] = available_options[selected_label]

            else:

                options = sorted(
                    X[col].dropna().unique().tolist()
                )

                input_data[col] = st.selectbox(
                    categorical_labels[col],
                    options=options,
                    key=col
                )

    submitted = st.form_submit_button(
        "Predict House Price"
    )

# =====================================
# 8. PREDICTION
# =====================================

if submitted:

    input_df = pd.DataFrame(
        [input_data],
        columns=selected_features
    )

    predicted_price = model.predict(input_df)[0]

    st.success("Prediction Completed!")

    st.divider()

    st.subheader("🏠 Estimated House Price")

    st.metric(
        label="Predicted Sale Price",
        value=f"$ {predicted_price:,.0f}"
    )

    st.caption(
        "This is an estimated price generated by the machine learning model."
    )

    st.divider()

    st.subheader("📋 Property Details")

    st.write("**Location:**", input_data["Neighborhood"])
    st.write("**House Style:**", input_data["HouseStyle"])
    st.write("**Overall Quality:**", input_data["OverallQual"])
    st.write("**Living Area:**", f'{input_data["GrLivArea"]:,.0f} sq ft')
    st.write("**Bedrooms:**", input_data["BedroomAbvGr"])
    st.write("**Bathrooms:**", input_data["FullBath"])
    st.write("**Garage Capacity:**", input_data["GarageCars"], "cars")
