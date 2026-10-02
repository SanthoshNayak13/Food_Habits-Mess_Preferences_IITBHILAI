# 🍽️ Food Habits & Mess Preferences at IIT Bhilai

A survey-based data analytics project that studies what IIT Bhilai students think about their mess food, their eating habits, and what they would like to change. It includes data cleaning, exploratory analysis, and an interactive dashboard.

🔗 **Live Dashboard:** [ADD YOUR DEPLOYED LINK HERE]

---

## 📌 Problem Statement

Mess food affects the daily life, health, and satisfaction of every hostel student. Feedback is usually informal and never analysed properly. This project collects survey responses from students and turns them into clear, data-backed insights that can help improve mess services.

**Key questions explored:**
- What are the most and least preferred meals and food items?
- How satisfied are students with the mess overall?
- Do preferences differ by year, gender, diet type (veg / non-veg), or hostel?
- What are the most common complaints and suggestions?

> Edit these questions to match what your analysis actually covers.

---

## 📊 Dataset

| Item | Details |
|---|---|
| Source | Primary survey conducted among IIT Bhilai students |
| Responses | [N] responses |
| Features | [number] columns (e.g., diet type, meal ratings, mess satisfaction, eating frequency) |
| Raw file | `messpreferences_dataset.csv` |
| Cleaned file | `cleaned_data.csv` |

**Cleaning steps performed:**
- Handled missing and inconsistent values
- Standardised column names and category labels
- [Add anything else you did, e.g., removed duplicates, encoded categorical data]

---

## 🔍 Key Insights

> Replace these with your real findings from the notebook.

1. **[Insight 1]**: e.g., "X% of students rated dinner lower than breakfast."
2. **[Insight 2]**: e.g., "Veg and non-veg students differ in satisfaction by Y points."
3. **[Insight 3]**: e.g., "The most requested improvement was ___."
4. **[Insight 4]**: ...

---

## 🖥️ Dashboard

The interactive dashboard (`dashboard.py`) lets you filter responses and explore the charts.

**Features:**
- [Feature 1, e.g., filter by year / diet type]
- [Feature 2, e.g., satisfaction breakdown by meal]
- [Feature 3, e.g., word cloud of suggestions]

**Screenshots:**

<!-- Add images to a /screenshots folder, then uncomment and edit: -->
<!-- ![Dashboard Overview](screenshots/dashboard_overview.png) -->

---

## 🛠️ Tech Stack

- **Language:** Python
- **Data analysis:** Pandas, NumPy
- **Visualisation:** Matplotlib, Seaborn, Plotly *(keep only what you used)*
- **Dashboard:** Streamlit *(change if you used Dash or something else)*
- **Notebook:** Jupyter

---

## 📁 Repository Structure

```
├── messpreferences_dataset.csv          # Raw survey data
├── cleaned_data.csv                     # Cleaned dataset
├── code.ipynb                           # Data cleaning + exploratory analysis
├── dashboard.py                         # Interactive dashboard
├── MajorProject_ReportAndDocumentation.docx   # Full project report
├── IITBhilai_FoodHabits_Presentation.pptx     # Presentation slides
└── README.md
```

---

## ⚙️ How to Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/SanthoshNayak13/Food_Habits-Mess_Preferences_IITBHILAI.git
   cd Food_Habits-Mess_Preferences_IITBHILAI
   ```

2. **Install dependencies**
   ```bash
   pip install pandas numpy matplotlib seaborn plotly streamlit
   ```

3. **Explore the analysis**
   ```bash
   jupyter notebook code.ipynb
   ```

4. **Launch the dashboard**
   ```bash
   streamlit run dashboard.py
   ```

---

## 🚀 Future Improvements

- Add a machine learning model to predict student satisfaction (scikit-learn)
- Store the data in a SQL database and run analysis queries
- Add unit tests for the data cleaning functions
- Expand the survey to more responses and include meal-wise feedback over time

---

## 👤 Author

**Santhosh Nayak**
IIT Bhilai
[GitHub](https://github.com/SanthoshNayak13) · [LinkedIn](ADD YOUR LINKEDIN URL) · [Email](mailto:ADD_YOUR_EMAIL)

*Built as the major project for the course Data Visualization and Analysis.*
