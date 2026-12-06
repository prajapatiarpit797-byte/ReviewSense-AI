import os
import streamlit as st
import pandas as pd
import joblib
import tensorflow as tf
import plotly.express as px

from pathlib import Path

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------
st.set_page_config(
    page_title="ReviewSense AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------
# PROJECT PATHS
# --------------------------------
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "sentiment_model.keras"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"
DATA_PATH = BASE_DIR / "data" / "reviews.csv"

# --------------------------------
# LOAD MODEL
# --------------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer

model, tfidf = load_model()

# --------------------------------
# LOAD DATASET
# --------------------------------
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

total_reviews = len(df)
positive_reviews = int((df["sentiment"] == 1).sum())
negative_reviews = int((df["sentiment"] == 0).sum())

positive_percent = positive_reviews / total_reviews * 100
negative_percent = negative_reviews / total_reviews * 100

# --------------------------------
# PROFESSIONAL SIDEBAR
# --------------------------------
st.sidebar.title("🤖 ReviewSense AI")
st.sidebar.caption("Customer Intelligence Platform")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Sentiment Analysis",
        "Model Performance",
        "About Model"
    ]
)
st.sidebar.divider()
st.sidebar.caption("Powered by TensorFlow ANN")

# --------------------------------
# DASHBOARD PAGE
# --------------------------------
if page == "Dashboard":

    st.title("Review Analytics")
    st.caption("Customer sentiment overview and model performance.")

    st.divider()

    # Metric cards
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Reviews", f"{total_reviews:,}")
    col2.metric("Positive Reviews", f"{positive_reviews:,}")
    col3.metric("Negative Reviews", f"{negative_reviews:,}")

    st.divider()

    st.subheader("Sentiment Distribution")

    chart_data = pd.DataFrame({
        "Sentiment": ["Positive", "Negative"],
        "Reviews": [positive_reviews, negative_reviews]
    })

    fig = px.pie(
        chart_data,
        names="Sentiment",
        values="Reviews",
        hole=0.55,
        title="Customer Review Distribution"
    )

    fig.update_layout(
        template="plotly_white",
        margin=dict(t=50, b=20, l=20, r=20)
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Overview")

    st.write(
        "This dashboard displays sentiment statistics "
        "from the customer review dataset."
    )

    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True
    )

# --------------------------------
# SENTIMENT ANALYSIS PAGE
# --------------------------------
elif page == "Sentiment Analysis":

    st.title("Sentiment Analysis")
    st.caption("Analyze individual reviews or upload multiple customer reviews.")

    st.divider()

    analysis_tab, bulk_tab = st.tabs([
        "Single Review",
        "Bulk Review Analysis"
    ])

    # SINGLE REVIEW ANALYSIS
    with analysis_tab:

        review = st.text_area(
            "Enter Customer Review",
            placeholder="Example: The product quality is excellent...",
            height=150
        )

        if st.button("Analyze Review", type="primary"):

            if review.strip():

                review_vector = tfidf.transform([review])
                review_array = review_vector.toarray().astype("float32")

                probability = float(
                    model.predict(review_array, verbose=0)[0][0]
                )

                if probability >= 0.5:
                    sentiment = "Positive"
                    confidence = probability * 100
                    st.success("Positive Sentiment Detected")
                else:
                    sentiment = "Negative"
                    confidence = (1 - probability) * 100
                    st.error("Negative Sentiment Detected")

                result_col1, result_col2 = st.columns(2)

                result_col1.metric("Sentiment", sentiment)
                result_col2.metric("Confidence", f"{confidence:.2f}%")

                st.progress(confidence / 100)

            else:
                st.warning("Please enter a customer review.")

    # BULK REVIEW ANALYSIS
    with bulk_tab:

        st.subheader("Upload Customer Reviews")

        st.info(
            "Upload a CSV or Excel file containing a column named 'review'."
        )

        uploaded_file = st.file_uploader(
            "Choose your review file",
            type=["csv", "xlsx"]
        )

        if uploaded_file is not None:

            try:
                if uploaded_file.name.endswith(".csv"):
                    uploaded_df = pd.read_csv(uploaded_file)
                else:
                    uploaded_df = pd.read_excel(uploaded_file)

                if "review" not in uploaded_df.columns:
                    st.error(
                        "File mein 'review' naam ka column nahi mila. "
                        "Please column ka naam review rakhein."
                    )

                else:
                    st.write("Uploaded Data Preview")
                    st.dataframe(
                        uploaded_df.head(10),
                        use_container_width=True
                    )

                    if st.button("Analyze All Reviews", type="primary"):

                        reviews = uploaded_df["review"].fillna("").astype(str)

                        valid_mask = reviews.str.strip().ne("")
                        valid_reviews = reviews[valid_mask]

                        if len(valid_reviews) == 0:
                            st.warning("No valid reviews found.")

                        else:
                            vectors = tfidf.transform(valid_reviews)
                            arrays = vectors.toarray().astype("float32")

                            probabilities = model.predict(
                                arrays,
                                verbose=0
                            ).flatten()

                            predictions = [
                                "Positive" if p >= 0.5 else "Negative"
                                for p in probabilities
                            ]

                            confidence = [
                                p * 100 if p >= 0.5 else (1 - p) * 100
                                for p in probabilities
                            ]

                            results = uploaded_df.loc[
                                valid_mask
                            ].copy()

                            results["Predicted Sentiment"] = predictions
                            results["Confidence (%)"] = [
                                round(float(c), 2) for c in confidence
                            ]

                            positive_count = predictions.count("Positive")
                            negative_count = predictions.count("Negative")

                            st.success("Bulk analysis completed!")

                            col1, col2, col3 = st.columns(3)

                            col1.metric("Total Analyzed", len(results))
                            col2.metric("Positive", positive_count)
                            col3.metric("Negative", negative_count)

                            st.subheader("Analysis Results")

                            st.dataframe(
                                results,
                                use_container_width=True,
                                hide_index=True
                            )

                            csv_data = results.to_csv(
                                index=False
                            ).encode("utf-8")

                            st.download_button(
                                "Download Complete Report",
                                data=csv_data,
                                file_name="reviewsense_bulk_report.csv",
                                mime="text/csv"
                            )

            except Exception as e:
                st.error(f"Unable to process file: {e}")

    st.title("Sentiment Analysis")
    st.caption("Analyze customer feedback using the trained ANN model.")

    st.divider()

    review = st.text_area(
    "Enter Customer Review",
    placeholder="Example: The product quality is excellent...",
    height=150,
    key="customer_review_input"

    )
    if st.button("Analyze Review", type="primary", key="analyze_review_btn"):

        if review.strip():

            review_vector = tfidf.transform([review])
            review_array = review_vector.toarray().astype("float32")

            probability = float(
                model.predict(review_array, verbose=0)[0][0]
            )

            if probability >= 0.5:
                sentiment = "Positive"
                confidence = probability * 100
                st.success("Positive Sentiment Detected")
            else:
                sentiment = "Negative"
                confidence = (1 - probability) * 100
                st.error("Negative Sentiment Detected")

            st.divider()
            st.subheader("Prediction Results")

            result_col1, result_col2 = st.columns(2)

            result_col1.metric("Predicted Sentiment", sentiment)
            result_col2.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.progress(confidence / 100)

            # Download single review result
            result_df = pd.DataFrame([{
                "Review": review,
                "Predicted Sentiment": sentiment,
                "Confidence": round(confidence, 2)
            }])

            st.download_button(
                "Download Analysis Report",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="reviewsense_analysis.csv",
                mime="text/csv"
            )

        else:
            st.warning("Please enter a customer review.")

# --------------------------------
# ABOUT MODEL PAGE
# --------------------------------
elif page == "Model Performance":
    st.title("Model Performance")
    st.write("ANN Model Evaluation Results")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", "79.33%")
    col2.metric("Test Reviews", "600")
    col3.metric("Macro F1-Score", "0.79")

    st.subheader("Class-wise Performance")

    import pandas as pd

    metrics_df = pd.DataFrame({
        "Class": ["Negative", "Positive"],
        "Precision": [0.81, 0.78],
        "Recall": [0.76, 0.83],
        "F1-Score": [0.79, 0.80]
    })

    st.dataframe(metrics_df, use_container_width=True)

    st.subheader("Confusion Matrix")

    cm = pd.DataFrame(
        [[228, 72], [52, 248]],
        index=["Actual Negative", "Actual Positive"],
        columns=["Predicted Negative", "Predicted Positive"]
    )

    st.dataframe(cm, use_container_width=True)

    st.subheader("Incorrect Prediction Analysis")

    wrong_file = "reports/misclassified_reviews.csv"

    if os.path.exists(wrong_file):
        wrong_df = pd.read_csv(wrong_file)

        st.metric("Total Incorrect Predictions", len(wrong_df))

        st.dataframe(
            wrong_df,
            use_container_width=True
        )

        st.download_button(
            "Download Incorrect Predictions",
            data=wrong_df.to_csv(index=False),
            file_name="misclassified_reviews.csv",
            mime="text/csv"
        )
    else:
        st.warning("Incorrect prediction report not found.")

elif page == "About Model":

    st.title("About ReviewSense AI")

    st.write(
        "ReviewSense AI is a customer review sentiment "
        "classification system built using an Artificial "
        "Neural Network."
    )

    st.divider()

    st.subheader("Technology Stack")

    st.write("""
    - Python
    - Pandas and NumPy
    - Scikit-learn TF-IDF
    - TensorFlow / Keras
    - Artificial Neural Network
    - Streamlit
    - Plotly
    """)

    st.subheader("Model Architecture")

    st.code("""
    Input Layer: 3000 Features
    Dense Layer: 228 Neurons (ReLU)
    Dropout: 0.3
    Dense Layer: 64 Neurons (ReLU)
    Output Layer: 1 Neuron (Sigmoid)
    """)

    st.metric("ANN Test Accuracy", "79%")

    st.info(
        "The reported accuracy is from the held-out "
        "test dataset used during model evaluation."
    )

# --------------------------------
# FOOTER
# --------------------------------
st.divider()

st.caption(
    "ReviewSense AI | Customer Sentiment Classification | "
    "Developed using Python, TensorFlow and Streamlit"
)
