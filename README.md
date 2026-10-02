# 🍽️ Food Habits & Mess Preferences at IIT Bhilai

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458)
![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-F7931E)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B)

A survey-based data analytics project on the eating habits and mess food preferences of IIT Bhilai students. It covers the full workflow: primary data collection (April 2026), data cleaning, exploratory analysis, visualisation, machine learning, and a 7-page interactive Streamlit dashboard.

🔗 **Live Dashboard:** `ADD LINK AFTER DEPLOYING` · 📄 [Project Report](MajorProject_ReportAndDocumentation.docx) · 🎤 [Presentation](IITBhilai_FoodHabits_Presentation.pptx)

---

## 📌 Problem Statement

Mess food affects the daily routine, health, and satisfaction of every hostel student, yet feedback is usually informal and never analysed in a structured way. This project turns survey responses into data-backed insights that mess committees and administrators can act on.

## 🎯 Objectives

- Understand students' food habits, meal skipping, and spending outside the mess
- Measure satisfaction with mess food quality and price
- Identify which factors relate to students recommending (or not recommending) the mess
- Segment students into groups with similar eating and spending behaviour
- Present everything in an interactive dashboard

---

## 📊 Dataset

| Item | Details |
|---|---|
| Source | Primary online survey of IIT Bhilai students (April 2026) |
| Responses | **110** |
| Raw columns | **23** (survey questions + timestamp) |
| Columns after cleaning | **29** (6 numeric features added) |
| Raw file | `messpreferences_dataset.csv` |
| Cleaned file | `cleaned_data.csv` |

**Who responded:** 89 male / 21 female · 104 B.Tech, 2 M.Sc, 2 M.Tech, 2 PhD · 58 first-year and 42 second-year students (91% in years 1 and 2) · hostels Gopad (47), Kanhar (41), Indravati (21), Shivnath (1) · 64 non-vegetarian / 46 vegetarian.

The survey has no name or email columns.

---

## 🔬 Methodology

**1. Data cleaning** (`code.ipynb`)
- Renamed 22 long survey questions to short column names
- Fixed text-encoding issues in the responses (mis-decoded special characters)
- Checked duplicates (0 found) and missing values (0 found)
- Converted text ratings into numeric features:
  - `quality_score` and `price_score` (1–5), extracted from the rating labels
  - `junk_num` and `zomato_num` (0–5) from frequency answers
  - `skip_mess_num` (0–5) from how often students skip the mess
  - `spending_num` (₹), mapping each spending range to its midpoint (for example "₹50 – ₹100" becomes 75)

**2. Exploratory analysis:** 20 charts across demographics, mess usage and satisfaction, meal habits, spending, and health, plus a correlation heatmap.

**3. Modelling:**
- **Logistic Regression** predicting whether a student recommends the mess (Definitely/Probably Yes versus everything else)
- **K-Means clustering** (k = 3) to segment students by satisfaction and behaviour

**4. Dashboard:** `dashboard.py` with seven pages: Overview, Demographics, Mess Satisfaction, Food Habits, Spending & Delivery, ML Model (Logistic Regression and Random Forest with a live predictor), and Insights.

---

## 🔍 Key Insights

**Satisfaction**
- Average **quality score is 2.65 / 5** and **price score is 2.42 / 5**. Students are more critical of price than quality.
- 38% of students are dissatisfied with food quality (ratings 1–2), against only 15% who are satisfied (4–5).
- 54% find mess prices expensive (ratings 1–2); only 9% find them affordable.
- Only **41.8%** would recommend the mess to a new student: 7 "Definitely Yes", 39 "Probably Yes", 40 "Not Sure", 24 "No".
- Quality scores are close across messes: Sri Sai (Non-veg) is highest at 2.88 and Galav (Veg) lowest at 2.48.

**Meals and habits**
- **Breakfast is the most skipped meal** (64 students, 58%). The top reasons, counting multiple answers, are waking up late and missing mess timing (63 students), disliking the food (60), and sleeping late due to night studies or assignments (33).
- Breakfast is also the meal most students (60) say is the best quality, so skipping looks driven by timing more than taste.
- 58% eat junk food 2–3 times a week or more (64 students).
- 44% rate their own food habits as "not very healthy" or "not healthy at all".
- On average students spend about **₹87 per day** outside the mess (estimated from spending ranges). Spending rises with year of study, from ₹72 in first year to ₹96 in second year.

**What students want improved** (counting multiple answers): better food quality (96 of 110), more variety (77), lower fees (57), cleaner environment (42), faster service (42), better timings (25).

**Correlations**
- Skipping the mess and Zomato/Swiggy ordering: **r = 0.60**
- Junk food and Zomato/Swiggy ordering: r = 0.47
- Zomato/Swiggy ordering and daily spending: r = 0.41
- Quality score and skipping the mess: r = −0.27 (lower quality goes with more skipping)

### 🤖 Model Results

**Logistic Regression: predicting mess recommendation**

| Metric | Value |
|---|---|
| Train / test split | 82 / 28 (stratified) |
| Test accuracy | **64.3%** |
| Precision / recall for "No" | 0.65 / 0.81 |
| Precision / recall for "Yes" | 0.62 / 0.42 |

Strongest features by coefficient size: quality score (0.74), skip-mess frequency (0.28), food preference (0.17), Zomato frequency (0.16), spending (0.07).

> The test set is small (28 rows) and always predicting "No" would already score about 57%, so this model is only modestly better than a baseline. It is best read as an indication that **food quality is the strongest signal**, not as a production-ready predictor.

**K-Means: three student segments**

| Segment | Size | Quality | Price | Junk | Skips mess | Daily spend | Interpretation |
|---|---|---|---|---|---|---|---|
| A | 50 | 2.90 | 2.5 | 1.74 | 1.50 | ₹49 | Mess-reliant, low spenders |
| B | 34 | 2.97 | 3.0 | 2.97 | 2.64 | ₹140 | Higher spenders who still rate the mess fairly |
| C | 26 | 1.73 | 1.5 | 3.73 | 3.28 | ₹93 | Dissatisfied students who eat junk food and skip the mess often |

*Segment descriptions are my interpretation of the cluster averages.*

---

## 🖥️ Dashboard

Run `dashboard.py` to explore the full analysis, including a **live predictor** where you adjust quality, price, junk food, Zomato, and spending sliders to see the model's recommendation probability.

<!-- Add screenshots to a /screenshots folder, then uncomment: -->
<!-- ![Overview](screenshots/overview.png) -->
<!-- ![ML Model](screenshots/ml_model.png) -->
<!-- ![Insights](screenshots/insights.png) -->

---

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data analysis | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Machine learning | scikit-learn (Logistic Regression, Random Forest, K-Means) |
| Dashboard | Streamlit |
| Environment | Jupyter Notebook |

---

## 📁 Repository Structure

```
├── messpreferences_dataset.csv                 # Raw survey data
├── cleaned_data.csv                            # Cleaned dataset (created by the notebook)
├── code.ipynb                                  # Cleaning, EDA, and ML
├── dashboard.py                                # Interactive Streamlit dashboard
├── MajorProject_ReportAndDocumentation.docx    # Full project report
├── IITBhilai_FoodHabits_Presentation.pptx      # Presentation slides
├── requirements.txt                            # Python dependencies
├── charts/                                     # Model charts saved by the notebook
└── README.md
```

---

## ⚙️ How to Run Locally

```bash
# 1. Clone
git clone https://github.com/SanthoshNayak13/Food_Habits-Mess_Preferences_IITBHILAI.git
cd Food_Habits-Mess_Preferences_IITBHILAI

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the analysis notebook
jupyter notebook code.ipynb

# 5. Launch the dashboard
streamlit run dashboard.py
```

**`requirements.txt`**
```
pandas
numpy
matplotlib
seaborn
plotly
scikit-learn
streamlit
jupyter
```

> **Note:** the first cell of `code.ipynb` reads the raw CSV from a local Downloads path. Change it to `pd.read_csv("messpreferences_dataset.csv")` to run it from the repository folder.

---

## 🚀 Deploy the Dashboard (Free)

1. Push the repo to GitHub with `requirements.txt` and `cleaned_data.csv` included
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub
3. Click **New app**, choose this repository, and set the main file to `dashboard.py`
4. Deploy, then paste the live URL at the top of this README

---

## ⚠️ Limitations

- **Small, skewed sample:** 110 responses, 81% male and 91% first- or second-year students, so results may not represent seniors or postgraduates.
- **Self-reported data** is subject to response bias.
- **Spending is approximate:** ranges were converted to midpoints.
- **The ML model is exploratory:** with 28 test samples, accuracy is a rough indicator only.
- Correlations show association, not causation.

---

## 🔭 Future Work

- Collect more responses, with balanced gender and year groups
- Cross-validate the models and add feature explanations such as SHAP
- Add unit tests for the data-cleaning functions with PyTest
- Move the data into a SQL database and write analysis queries
- Set up GitHub Actions for automated checks
- Repeat the survey each semester to track trends

---

## 👤 Author

**Santhosh Nayak** · IIT Bhilai
[GitHub](https://github.com/SanthoshNayak13) · [LinkedIn](https://in.linkedin.com/in/banotu-santhosh-6b965831a) · [Email](mailto:banotu@iitbhilali.ac.in)

*Built as the major project for the course Data Visualization and Analysis.*
