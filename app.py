import streamlit as st
import joblib
import re


# --------------------------------------------------
# Load model and vectorizer
# --------------------------------------------------

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Load model accuracy
try:
    with open("accuracy.txt", "r") as file:
        accuracy = float(file.read())
except:
    accuracy = 0.0


# --------------------------------------------------
# Page settings
# --------------------------------------------------

st.set_page_config(
    page_title="Product Review Sentiment Analyzer",
    page_icon="🛍️"
)

st.title("🛍️ Product Review Sentiment Analyzer")

st.write(
    "Enter a product review and the machine-learning model "
    "will predict its sentiment."
)


# --------------------------------------------------
# Review History setup
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []


# --------------------------------------------------
# Enter review
# --------------------------------------------------

review = st.text_area(
    "Enter your product review:",
    height=180,
    placeholder="Example: The product quality is excellent and I really enjoyed it!"
)


# --------------------------------------------------
# Analyze button
# --------------------------------------------------

if st.button("Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review first.")

    else:

        # Clean the review
        cleaned_review = review.lower()
        cleaned_review = re.sub(
            r"[^a-zA-Z\s]", "", cleaned_review
        )

        # Convert text into numbers
        review_vector = vectorizer.transform(
            [cleaned_review]
        )

        # Predict sentiment
        prediction = model.predict(
            review_vector
        )[0]

        # Get probabilities
        probabilities = model.predict_proba(
            review_vector
        )[0]

        # Prediction confidence
        confidence = max(probabilities)


        # --------------------------------------------------
        # Prediction result
        # --------------------------------------------------

        st.subheader("Prediction")

        if prediction == "Positive":

            st.success("😊 Positive")

            insight = (
                "The customer appears satisfied with the product."
            )

        elif prediction == "Negative":

            st.error("😞 Negative")

            insight = (
                "The customer appears dissatisfied with the product."
            )

        else:

            st.info("😐 Neutral")

            insight = (
                "The customer has a neutral opinion about the product."
            )


        # --------------------------------------------------
        # Prediction confidence
        # --------------------------------------------------

        st.subheader("Prediction Confidence")

        st.progress(float(confidence))

        st.write(
            f"{confidence * 100:.2f}%"
        )


        # --------------------------------------------------
        # Sentiment probability
        # --------------------------------------------------

        st.subheader("Sentiment Probability")

        for sentiment, probability in zip(
            model.classes_,
            probabilities
        ):

            percentage = probability * 100

            st.write(
                f"{sentiment}: {percentage:.2f}%"
            )

            st.progress(float(probability))


        # --------------------------------------------------
        # Model accuracy
        # --------------------------------------------------

        st.subheader("Model Accuracy")

        st.progress(float(accuracy))

        st.write(
            f"Accuracy: {accuracy * 100:.1f}%"
        )


        # --------------------------------------------------
        # Review information
        # --------------------------------------------------

        st.subheader("Review Information")

        words = len(review.split())
        characters = len(review)

        col1, col2 = st.columns(2)

        with col1:
            st.write(f"📝 Words: {words}")

        with col2:
            st.write(f"🔤 Characters: {characters}")


        # --------------------------------------------------
        # Review insight
        # --------------------------------------------------

        st.subheader("💡 Review Insight")

        st.write(insight)


        # --------------------------------------------------
        # Save result automatically
        # --------------------------------------------------

        st.session_state.history.append({
            "Review": review,
            "Sentiment": prediction,
            "Confidence": f"{confidence * 100:.2f}%"
        })

        st.success("Review analysis completed!")


# --------------------------------------------------
# Review History
# --------------------------------------------------

if st.session_state.history:

    st.divider()

    st.subheader("📋 Review History")

    for i, item in enumerate(
        reversed(st.session_state.history)
    ):

        st.write(
            f"**Review {len(st.session_state.history) - i}:**"
        )

        st.write(item["Review"])

        st.write(
            f"Sentiment: **{item['Sentiment']}**"
        )

        st.write(
            f"Confidence: **{item['Confidence']}**"
        )

        st.write("---")


    # Clear history
    if st.button("Clear History"):

        st.session_state.history = []

        st.rerun()


# --------------------------------------------------
# Project information
# --------------------------------------------------

st.divider()

st.subheader("About the Project")

st.write(
    "This project uses Natural Language Processing (NLP) "
    "and Machine Learning to classify product reviews as "
    "Positive, Negative or Neutral."
)

st.write("Model used: Logistic Regression")
st.write("Text processing: TF-IDF")


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Product Review Sentiment Analyzer | "
    "NLP + Machine Learning"
)