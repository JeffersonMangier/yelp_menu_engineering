# Restaurant Menu Engineering & NLP Insights

A machine learning project designed to optimize restaurant menus by analyzing customer sentiment on Yelp. The system identifies "Star" items (high satisfaction) and "Dogs" (operational bottlenecks) using NLP and classification models.

## 📌 Business Case
Traditional star ratings often mask specific operational issues. This project uses sentiment analysis to:
* **Identify Product Consistency:** Find dishes that drive positive/negative feedback.
* **Operational Auditing:** Flag service delays and staff-related issues mentioned in reviews.
* **Menu Optimization:** Provide data-backed recommendations for menu changes (Stars vs. Dogs).

## 🛠️ Tech Stack
* **Language:** Python 3.x
* **NLP:** spaCy (Lemmatization, Entity extraction), TF-IDF (Vectorization)
* **ML:** Logistic Regression (optimized for Recall)
* **Frontend:** Streamlit
* **Data Storage:** SQLite (for scalable preprocessing)git

## 🧠 Model Performance
The model is specifically tuned for **Recall on Negative Reviews** to ensure management never misses a customer complaint.

| Metric | Score |
| :--- | :--- |
| **F-Beta (Beta=2)** | **0.9044** |
| **Recall (Negative)** | **94.1%** |
| **Accuracy** | **95.2%** |

*Note: Class imbalance (77% Pos / 23% Neg) was handled using cost-sensitive learning (`class_weight='balanced'`).*

## 📁 Project Structure
```text
├── yelp_dataset/           # Raw JSON files
├── venv/                   # Virtual environment
├── nlp_menu_engineering.ipynb   # Research & Model Training
├── preparar_db.py          # ETL Script (JSON to SQL)
├── yelp_data.db            # Processed SQLite database
├── modelo_sentimiento.pkl  # Trained LR Model
├── vectorizador_tfidf.pkl  # Fitted TF-IDF Vectorizer
└── app.py                  # Streamlit Dashboard