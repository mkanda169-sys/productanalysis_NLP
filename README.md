# Product Review Sentiment Analysis using NLP

## Project Overview
Product Review Sentiment Analysis is a Natural Language Processing (NLP) project that analyzes customer reviews and predicts their sentiment.

The project uses machine learning and TF-IDF vectorization to process text data and perform sentiment classification.

## Features
- Analyzes customer product reviews.
- Processes text using NLP techniques.
- Converts text into numerical features using TF-IDF.
- Predicts sentiment using a trained machine learning model.
- Displays model accuracy.
- Provides an application interface through Python.

## Technologies Used
- Python
- Natural Language Processing (NLP)
- Machine Learning
- TF-IDF Vectorization
- Scikit-learn
- Pickle
- Pandas
- NumPy

## Project Structure

```text
product-review-sentiment/
│
├── app.py
├── accuracy.txt
├── sentiment_model.pkl
├── tfidf_vectorizer.pkl
│
├── data/
│   └── Reviews.csv (not included in GitHub)
│
├── src/
│   └── sentiment_analysis.py
│
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/mkanda169-sys/productanalysis_NLP.git
```

### 2. Navigate to the project folder

```bash
cd productanalysis_NLP
```

### 3. Create a virtual environment

```bash
python3 -m venv vision-env
```

### 4. Activate the environment

Mac:

```bash
source vision-env/bin/activate
```

### 5. Install dependencies

Install the required Python packages used by the project:

```bash
pip install pandas numpy scikit-learn
```

Install any additional packages required by `app.py`.

### 6. Add the dataset

Place your `Reviews.csv` dataset inside the `data/` folder.

Note: The original dataset is not included in this repository because it exceeds GitHub's 100 MB individual file limit.

### 7. Run the application

```bash
python app.py
```

## Model Files
- `sentiment_model.pkl` – Trained sentiment classification model.
- `tfidf_vectorizer.pkl` – Saved TF-IDF vectorizer.
- `accuracy.txt` – Model accuracy information.

## Future Improvements
- Improve model performance.
- Add more NLP preprocessing techniques.
- Build an interactive user interface.
- Support real-time product review analysis.
- Deploy the application online.

## Author

**Mohan Kanda**

GitHub: https://github.com/mkanda169-sys

---

⭐ If you find this project interesting, feel free to explore the repository!
