# 🚑 Football Workload & Injury Prediction Engine

## 📌 Project Overview
In elite sports, player availability is the most critical asset. This project bridges the gap between **Medical Informatics** and **Sports Analytics**. By analyzing simulated GPS tracking and biometric data, this Machine Learning engine predicts the likelihood of non-contact muscle injuries, empowering coaching and medical staffs to intervene before a catastrophic injury occurs.

## 🚀 Key Medical & Sporting Insights
* **ACWR Monitoring:** Engineered a physiological logic engine to calculate the **Acute:Chronic Workload Ratio (ACWR)**, successfully identifying players pushed into the injury "Red Zone" (ACWR > 1.45).
* **Predictive Modeling:** Deployed a `RandomForestClassifier` to evaluate complex feature interactions (Total Distance, High-Speed Running, Fatigue Index, Sleep Quality) to calculate an exact "Injury Probability %" for each player ahead of the upcoming matchweek.
* **Feature Importance:** Visually diagnosed that cumulative Fatigue and ACWR spikes are the primary drivers of squad injuries, shifting the focus from reactive treatment to proactive load management.

## 🛠️ Tech Stack
* **Domain:** Medical Informatics & Sports Science
* **Machine Learning:** Python (`Scikit-learn`: Random Forest, Classification Metrics)
* **Data Manipulation:** `Pandas`, `NumPy`
* **Data Visualization:** `Plotly` (Gauges, Scatter, Horizontal Bars), Standalone Medical-UI Dashboard

## 👤 Author
**Albaraa Ehab**
* **Role:** Data Analyst / Medical Informatics
