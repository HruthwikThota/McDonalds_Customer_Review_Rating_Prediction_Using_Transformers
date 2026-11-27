# 🍔 McDonald's Customer Review Rating Prediction Using Transformers (BERT)

An NLP-based multiclass text classification project that predicts customer ratings from McDonald's reviews using a fine-tuned **BERT (Bidirectional Encoder Representations from Transformers)** model.

The project combines Natural Language Processing, Transfer Learning, Deep Learning, and Streamlit to analyze customer feedback and predict ratings from 1 to 5 stars.

🔗 **Live Demo:** [Try the Streamlit Application](https://mcdonaldscustomerreviewratingpredictionusingtransformers-wrq5o.streamlit.app/)

🤗 **Trained BERT Model:** [Hugging Face Model Repository](https://huggingface.co/funny007/mcdonalds-review-rating-bert)

💻 **GitHub Repository:** [McDonald's Customer Review Rating Prediction Using Transformers](https://github.com/HruthwikThota/McDonalds_Customer_Review_Rating_Prediction_Using_Transformers)

---

## 📌 1. Project Overview

Customer reviews provide valuable information about customer satisfaction, food quality, service, and overall restaurant experience.

Manually analyzing thousands of customer reviews is time-consuming. This project uses a fine-tuned BERT model to automatically understand review text and predict the corresponding customer rating.

The model performs **five-class sentiment-oriented rating classification**.

Given a customer review, the application predicts one of the following ratings:

| Rating | Interpretation |
|---|---|
| ⭐ 1 Star | Very Negative |
| ⭐⭐ 2 Stars | Negative |
| ⭐⭐⭐ 3 Stars | Neutral |
| ⭐⭐⭐⭐ 4 Stars | Positive |
| ⭐⭐⭐⭐⭐ 5 Stars | Very Positive |

The trained model is integrated into a Streamlit web application where users enter reviews and receive instant predictions.

## 🎯 2. Project Objectives

- Analyze customer reviews using NLP techniques.
- Understand contextual relationships between words using Transformer architecture.
- Fine-tune a pre-trained BERT model for five-class text classification.
- Predict customer ratings from review text.
- Evaluate the model using classification metrics.
- Compare BERT performance with traditional NLP and Deep Learning approaches.
- Build an interactive web application using Streamlit.
- Deploy the trained model through Hugging Face.

## 📂 3. Dataset Information

**Dataset:** McDonald's Customer Reviews

The dataset contains customer feedback collected from McDonald's restaurant locations.

- Total records: 33,396
- Input feature: Review text
- Target feature: Customer rating
- Number of output classes: 5

### Dataset Features Used

| Feature | Description |
|---|---|
| `review` | Customer review text |
| `rating` | Customer rating expressed in stars |

Only the review and rating columns were selected for this experiment.

### Target Variable Encoding

The original star ratings were converted into numerical labels.

| Original Rating | Encoded Label |
|---|---:|
| 1 star | 0 |
| 2 stars | 1 |
| 3 stars | 2 |
| 4 stars | 3 |
| 5 stars | 4 |

The predicted numerical class is converted back into a star rating by adding 1.

### Dataset Class Distribution

| Rating | Number of Reviews |
|---|---:|
| 1 Star | 9,431 |
| 2 Stars | 3,086 |
| 3 Stars | 4,818 |
| 4 Stars | 5,787 |
| 5 Stars | 10,274 |
| **Total** | **33,396** |

The dataset contains an imbalance between rating classes. In particular, 1-star and 5-star reviews have higher representation than 2-star and 3-star reviews.

This imbalance is an important consideration during model evaluation.

## ⚙️ 4. Data Preprocessing

The following preprocessing steps were performed before training the BERT model.

1. Loaded the dataset using Pandas.
2. Selected the review and rating columns.
3. Removed missing review records.
4. Converted star ratings into numerical labels.
5. Separated the input text and target labels.
6. Split the dataset into training and testing sets.
7. Tokenized review text using the BERT tokenizer.

### Train-Test Split

The dataset was divided using an 80:20 split.

- Training records: 26,716
- Testing records: 6,680
- Test size: 20%
- Random state: 42
- Stratification: Enabled

A further 10% of the training data was separated for validation.

| Dataset | Records |
|---|---:|
| Training | 24,044 |
| Validation | 2,672 |
| Testing | 6,680 |

Stratified splitting helped preserve the rating distribution across the datasets.

## 🧠 5. Why BERT?

BERT stands for **Bidirectional Encoder Representations from Transformers**.

It is a pre-trained Transformer-based language model developed by Google.

Unlike traditional Bag of Words and TF-IDF approaches, BERT considers the contextual relationships between words.

For example:

- "The food was good."
- "The food was not good."

The word "good" appears in both sentences, but the overall meanings differ.

BERT uses bidirectional contextual representations to understand how surrounding words influence meaning.

### BERT Architecture

This project uses **BERT-base-uncased**.

| Parameter | Configuration |
|---|---|
| Model | BERT-base-uncased |
| Architecture | Transformer Encoder |
| Transformer layers | 12 |
| Attention heads | 12 |
| Hidden size | 768 |
| Vocabulary size | 30,522 |
| Maximum sequence length | 128 |
| Classification classes | 5 |

### Classification Architecture

The pre-trained BERT model was fine-tuned for sequence classification.

The classification pipeline:

1. Input customer review.
2. BERT tokenizer converts text into tokens.
3. Token IDs and attention masks are generated.
4. BERT encoder extracts contextual representations.
5. Classification head produces five output scores.
6. Softmax converts scores into class-wise scores.
7. The class with the highest score determines the predicted rating.

## 🔤 6. BERT Tokenization

The `BertTokenizer` was initially used to tokenize customer reviews.

The tokenizer converts text into numerical token IDs that BERT understands.

Configuration:

- Tokenizer: BERT-base-uncased
- Maximum sequence length: 128
- Truncation: Enabled
- Padding: Enabled

Special tokens such as `[CLS]` and `[SEP]` help BERT process the input sequence.

The maximum sequence length was restricted to 128 tokens to manage computational requirements.

## 🔬 7. Model Training

The pre-trained BERT model was fine-tuned using the Hugging Face Transformers library and PyTorch.

### Training Configuration

| Parameter | Value |
|---|---|
| Pre-trained model | `bert-base-uncased` |
| Model class | `BertForSequenceClassification` |
| Number of classes | 5 |
| Epochs | 3 |
| Batch size | 16 |
| Learning rate | 0.00002 |
| Weight decay | 0.01 |
| Optimizer | AdamW |
| Evaluation metric | Accuracy |
| Best checkpoint | Epoch 3 |

### Training Environment

- Platform: Google Colab
- Hardware accelerator: NVIDIA T4 GPU
- Framework: PyTorch
- Model library: Hugging Face Transformers

### Validation Results

| Epoch | Training Loss | Validation Loss | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| 1 | 0.7903 | 0.7767 | 69.31% | 0.5950 | 0.6713 |
| 2 | 0.6488 | 0.7872 | 69.31% | 0.6251 | 0.6885 |
| 3 | 0.5280 | 0.8207 | 70.77% | 0.6356 | 0.6999 |

The best checkpoint was selected based on validation accuracy.

## 📊 8. Model Evaluation

The final model was evaluated on the held-out test dataset.

### Test Performance

| Metric | Result |
|---|---:|
| Test Accuracy | **69.78%** |
| Macro F1-score | **0.624** |
| Weighted F1-score | **0.690** |
| Test Loss | 0.8585 |

### Classification Report

| Rating | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 1 Star | 0.79 | 0.86 | 0.82 | 1,886 |
| 2 Stars | 0.43 | 0.38 | 0.40 | 617 |
| 3 Stars | 0.57 | 0.52 | 0.54 | 964 |
| 4 Stars | 0.61 | 0.50 | 0.55 | 1,158 |
| 5 Stars | 0.76 | 0.84 | 0.80 | 2,055 |
| **Macro Average** | **0.63** | **0.62** | **0.62** | **6,680** |
| **Weighted Average** | **0.69** | **0.70** | **0.69** | **6,680** |

### Evaluation Metrics Used

**Accuracy:** Measures the percentage of correctly predicted ratings.

**Precision:** Measures how many predictions for a particular class were correct.

**Recall:** Measures how many actual records of a class the model correctly identified.

**F1-score:** Combines precision and recall into a single metric.

**Macro F1-score:** Calculates the average F1-score across all classes equally.

**Weighted F1-score:** Calculates the average F1-score while considering the support of each class.

The difference between macro and weighted F1 highlights the effect of class imbalance.

## 🏆 9. Comparison With Previous Experiments

Before implementing BERT, multiple NLP and Deep Learning approaches were tested on the customer review dataset.

| Model | Test Accuracy |
|---|---:|
| TF-IDF + ANN | 68.40% |
| Word2Vec + ANN | 64.83% |
| Word2Vec + LSTM | 65.23% |
| Tuned Word2Vec + LSTM | 65.92% |
| **BERT Transformer** | **69.78%** |

BERT achieved the highest reported test accuracy among these experiments.

It improved upon the TF-IDF + ANN result by 1.38 percentage points.

**Comparison note:** The BERT experiment retained 33,396 records, while earlier experiments used 33,346 records after removing 50 empty cleaned reviews. Therefore, these results are indicative comparisons rather than a perfectly controlled benchmark.

## 💾 10. Model Saving and Hosting

After training and evaluation, the final BERT model and tokenizer were saved.

The trained model was uploaded to Hugging Face for external hosting.

**Hugging Face Repository:**

https://huggingface.co/funny007/mcdonalds-review-rating-bert

The repository contains:

- `config.json`
- `model.safetensors`
- `tokenizer.json`
- `tokenizer_config.json`
- `vocab.txt`

The model weights are hosted separately from the GitHub application code because the model file exceeds GitHub's standard 100 MB file limit.

The Streamlit application loads the model directly from Hugging Face using the repository ID.

## 🌐 11. Streamlit Web Application

An interactive web application was developed using Streamlit.

The application enables users to enter customer reviews and obtain predicted ratings.

### Application Features

**1. Review Analysis**

- Enter a customer review.
- Choose from sample reviews.
- Submit text for prediction.
- Receive an instant rating prediction.

**2. Prediction Results**

- Predicted star rating.
- Positive, neutral, or negative sentiment.
- Score distribution across all five rating classes.
- Overall sentiment distribution.

**3. Model Insights**

- Model performance metrics.
- Comparison of previous experiments.
- Dataset rating distribution.

**4. Prediction History**

- Displays recent predictions.
- Stores up to five predictions during the current session.
- Provides an option to clear history.

**5. Interactive User Interface**

- McDonald's-inspired red and yellow theme.
- Animated hero section.
- Interactive result cards.
- Responsive layout.
- Styled prediction visualizations.

### Live Application

https://mcdonaldscustomerreviewratingpredictionusingtransformers-wrq5o.streamlit.app/

## 🛠️ 12. Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| NLP | Hugging Face Transformers |
| Pre-trained Model | BERT-base-uncased |
| Deep Learning | PyTorch |
| Tokenization | BERT Tokenizer |
| Model Evaluation | Scikit-learn |
| Model Hosting | Hugging Face |
| Web Framework | Streamlit |
| Development Environment | Google Colab |
| Version Control | Git and GitHub |
| Deployment | Streamlit Community Cloud |

## 📁 13. Project Structure

```text
McDonalds_Customer_Review_Rating_Prediction_Using_Transformers/
│
├── app.py
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

The trained BERT model is hosted separately on Hugging Face.

## 🚀 14. Installation and Local Setup

Follow these steps to run the project locally.

### Step 1: Clone the repository

```bash
git clone https://github.com/HruthwikThota/McDonalds_Customer_Review_Rating_Prediction_Using_Transformers.git
```

### Step 2: Navigate to the project directory

```bash
cd McDonalds_Customer_Review_Rating_Prediction_Using_Transformers
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

The first launch requires an internet connection to download the model from Hugging Face.

## 📦 15. Requirements

The project uses the following dependencies:

```text
streamlit==1.67.0
torch==2.14.1
transformers==5.22.1
safetensors==0.8.0
```

## ☁️ 16. Deployment Architecture

The application uses three main platforms.

| Platform | Responsibility |
|---|---|
| GitHub | Stores application code and project documentation |
| Hugging Face | Hosts the trained BERT model and tokenizer |
| Streamlit Community Cloud | Runs and serves the interactive web application |

### Application Workflow

```text
              User
                |
                v
       Streamlit Web App
                |
                v
        Customer Review
                |
                v
        BERT Tokenizer
                |
                v
       Fine-tuned BERT
       Hosted on Hugging Face
                |
                v
       Five-Class Prediction
                |
                v
       Predicted Star Rating
                |
                v
       Display Results
```

## ⚠️ 17. Limitations

- The model predicts ratings from review text alone.
- Customer opinions and writing styles differ.
- Some reviews contain mixed positive and negative feedback.
- The dataset has an imbalanced rating distribution.
- The 2-star, 3-star, and 4-star classes are harder to distinguish.
- BERT processes a maximum of 128 tokens in this application. Longer reviews are truncated.
- Softmax scores are model confidence scores and are not calibrated probabilities.
- Model performance depends on the quality and distribution of the training dataset.

## 🔮 18. Future Improvements

Potential improvements include:

- Experimenting with class-weighted loss functions.
- Addressing class imbalance through suitable sampling strategies.
- Evaluating additional Transformer models such as RoBERTa and DistilBERT.
- Testing different sequence lengths.
- Improving classification performance for 2-star, 3-star, and 4-star reviews.
- Performing more extensive hyperparameter optimization.
- Adding explainability features to identify important review terms.
- Testing the model on reviews from different restaurant datasets.
- Improving prediction confidence calibration.

## 👨‍💻 19. Author

**Hruthwik Thota**

AI / Machine Learning Enthusiast

Interested in Natural Language Processing, Deep Learning, Generative AI, and practical AI application development.

GitHub: https://github.com/HruthwikThota

---

## ⭐ 20. Acknowledgements

- Google Research for the BERT architecture.
- Hugging Face for the Transformers library and model hosting.
- PyTorch for deep learning model development.
- Streamlit for application development and deployment.
- Google Colab for GPU-based model training.

---

**If you find this project useful, consider giving the repository a ⭐ on GitHub.**
