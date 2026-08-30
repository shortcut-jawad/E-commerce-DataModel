# E-commerce Data Model & Demand Forecasting

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)
[![DoWhy](https://img.shields.io/badge/Causal%20Inference-DoWhy-green.svg)](https://github.com/py-why/dowhy)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-yellow.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

> **Causal Inference, Customer Segmentation, and Demand Forecasting on Pakistan's Largest E-Commerce Dataset.**

---

## 📖 Description

This repository presents a comprehensive data science and causal inference study performed on **Pakistan's largest e-commerce dataset**, encompassing over 500,000+ transaction records across multiple fiscal years. The project addresses two core business challenges: understanding true causal relationships behind customer buying behavior and accurately forecasting category-level demand.

Unlike standard predictive analytics that rely strictly on observational correlations, this project leverages **Directed Acyclic Graphs (DAGs)** and **Causal Inference** (via Microsoft's `DoWhy` library) to estimate the **Average Treatment Effect (ATE)** of buyer discounts and seller commissions on key business metrics such as order volume and average cart size. Furthermore, machine learning models (Random Forest) and statistical hypothesis testing ($\chi^2$ tests) are integrated to segment customer profiles and forecast long-term demand trends.

---

## 📋 Table of Contents

- [Features](#-features)
- [Demo & Visual Highlights](#-demo--visual-highlights)
- [Installation](#-installation)
- [Usage](#-usage)
- [Configuration & Methodology](#-configuration--methodology)
- [Testing & Statistical Validation](#-testing--statistical-validation)
- [Project Structure](#-project-structure)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [License](#-license)
- [Credits & Acknowledgments](#-credits--acknowledgments)
- [Contact & Support](#-contact--support)

---

## ✨ Features

- 🧹 **Large-Scale Preprocessing & Data Cleaning**: Processed over 500,000 transaction records, converting date formats, handling mixed-type columns (`price`, `qty_ordered`, `grand_total`), removing duplicates, and extracting temporal variables (`Year`, `Month`, `FY`).
- 🎯 **Causal Model Specification (`DoWhy`)**: Modeled structural relationships using Directed Acyclic Graphs (DAGs) to isolate confounding variables such as seasonality, order quantity, and payment methods.
- 📊 **Average Treatment Effect (ATE) Computation**: Built custom ATE calculation functions to measure the isolated impacts of discounts vs. seller commissions on cart size and total order counts.
- 👥 **Customer Frequency Segmentation**: Classified customers into **High-Frequency**, **Moderate-Frequency**, and **Low-Frequency** segments based on historical ordering frequency to identify purchasing patterns.
- 🔬 **Hypothesis Testing**: Performed Chi-Square ($\chi^2$) Tests of Independence to validate whether customer order frequency categories significantly dictate product category preferences.
- 📈 **Machine Learning Demand Forecasting**: Trained Random Forest regression models to forecast monthly product demand, identifying persistent market dominance in categories like *Mobiles & Tablets*.

---

## 🖼️ Demo & Visual Highlights

Below are key visual insights extracted from the study, illustrating the causal pipeline, category trends, customer segmentation, and treatment effect evaluations.

### 1. Causal Model Graph (DoWhy DAG)
The structural graph defines assumptions regarding treatment (`discount_amount`), outcome (`grand_total`), and common causes (`qty_ordered`, `Year`, `Month`, etc.), enabling unconfounded back-door estimand calculations.

![Causal Model Graph](./assets/1.png)

---

### 2. Category Demand Trends & Forecasting
Historical monthly sales and forecasted order volumes across product categories. The data highlights *Mobiles & Tablets* as the consistently dominating revenue driver in Pakistani e-commerce.

![Category Demand Trends & Forecasting](./assets/2.png)

---

### 3. ATE of Sales Commission vs. Discount on Cart Size by Category
Average Treatment Effect of seller commissions and buyer discounts on average cart size across product lines. While discounts tend to lower cart size (encouraging cheaper standalone purchases), commissions encourage higher-value transactions in categories like *Computing*.

![ATE of Sales Commission vs. Discount on Cart Size](./assets/3.png)

---

### 4. Year-over-Year ATE on Order Volume (FY18 Treatment)
Evaluating the impact of Fiscal Year 2018 under three conditioning scenarios:
1. **Discount-Conditioned**: Lowest order count gains.
2. **Commission-Conditioned**: Moderate order count gains.
3. **Unconditioned (Dual Strategy)**: Highest order volume expansion, proving that combining buyer discounts with seller commissions maximizes order volume growth.

![YoY ATE on Order Volume](./assets/4.png)

---

### 5. Customer Count Distribution across Categories
Pie chart illustrating the breakdown of unique customers binned into order frequency tiers (High-Frequency, Moderate-Frequency, Low-Frequency, Most-Frequent).

![Customer Count Distribution](./assets/5.png)

---

### 6. Order Volume Distribution across Customer Categories
Pie chart showing the proportion of total order volume contributed by each customer frequency segment.

![Order Count Distribution](./assets/6.png)

---

### 7. ATE of Customer Frequency Bins on Cart Size
Measuring cart size variation across customer frequency segments. High-frequency buyers average smaller cart sizes (prioritizing convenience/frequent smaller orders), whereas low-frequency buyers yield significantly larger average cart sizes per transaction.

![ATE of Customer Frequency Bins on Cart Size](./assets/7.png)

---

### 8. Multi-Treatment ATE across Customer Categories
Interaction analysis showing how sales commissions, discounts, and dual promotional strategies impact cart sizes across distinct customer order frequency groups.

![Multi-Treatment ATE across Customer Categories](./assets/8.png)

---

## ⚙️ Installation

### Prerequisites

Ensure you have Python 3.8+ installed along with Jupyter Notebook or JupyterLab.

### Step-by-Step Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/shortcut-jawad/E-commerce-DataModel.git
   cd E-commerce-DataModel
   ```

2. **Create and activate a virtual environment (optional but recommended):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Acquire the Dataset:**
   - Download the **Pakistan Largest Ecommerce Dataset** (CSV) from Kaggle or your cloud storage.
   - Place the CSV file in your working directory or Google Drive path referenced in the notebook (`Pakistan Largest Ecommerce Dataset.csv`).

---

## 🚀 Usage

### Running the Notebook

Start Jupyter Notebook or JupyterLab to interact with the code:

```bash
jupyter notebook Project_notebook.ipynb
```

Alternatively, open `Project_notebook.ipynb` directly in [Google Colab](https://colab.research.google.com/).

### Core Code Example: ATE Computation

To calculate the Average Treatment Effect conditioned on specific covariates:

```python
import numpy as np
import pandas as pd

def ate_cal(df, treatment, condition, func='mean'):
    """
    Calculates the Average Treatment Effect (ATE) for a treatment variable
    while conditioning on specified confounding columns.
    """
    possible_treatments = df[treatment].unique()
    # Group and compute conditioned treatment effects
    # (Refer to Project_notebook.ipynb for complete implementation)
    ...

# Example usage: Measure ATE of customer category on cart size
lis_ate, lis_cat = ate_cal(
    df=new_data, 
    treatment="customer_category", 
    condition=["Month", "discount", "payment_method", "sales commision", "Year"], 
    func='mean'
)
```

---

## 🛠️ Configuration & Methodology

The analysis follows a 4-step framework:

1. **Data Preprocessing & Cleaning**:
   - Numerical conversion for `price`, `qty_ordered`, `grand_total`, and `discount_amount`.
   - Date parsing for `Working Date` to derive `Year`, `Month`, and fiscal flags (`FY17`, `FY18`).
2. **Causal Graph & Model Setup (`DoWhy`)**:
   - `treatment`: `discount_amount` or `customer_category` or `sales_commission`.
   - `outcome`: `grand_total` or `order_count`.
   - `common_causes`: `qty_ordered`, `Year`, `Month`, `payment_method`, `category_name_1`.
3. **Customer Segmentation Binning**:
   - Categorizes users based on order frequency count (`1 <= order_frequency <= 5`, etc.).
4. **Demand Forecasting**:
   - Time-series aggregation by month and product category using Random Forest regression.

---

## 🧪 Testing & Statistical Validation

To verify whether customer frequency segments differ significantly in product choice, a **Chi-Square Test of Independence** was conducted:

- **Null Hypothesis ($H_0$)**: Customer order frequency category has no relationship with product category selection.
- **Alternative Hypothesis ($H_1$)**: Customer order frequency category significantly influences product category selection.

### Test Results:
- **Chi-Square Statistic ($\chi^2$)**: `71487.26`
- **Degrees of Freedom ($dof$)**: `98`
- **P-value**: `0.0` ($p < 0.05$)

**Conclusion**: We **reject the null hypothesis**. Customer frequency categories are statistically dependent on product categories, enabling targeted catalog recommendations per customer segment.

---

## 📁 Project Structure

```text
E-commerce-DataModel/
├── assets/
│   ├── 1.png               # DoWhy Causal Directed Acyclic Graph (DAG)
│   ├── 2.png               # Monthly Demand Trends & Category Forecasting
│   ├── 3.png               # ATE of Commission vs Discount on Cart Size
│   ├── 4.png               # YoY ATE on Order Count by Treatment Condition
│   ├── 5.png               # Customer Count Distribution Pie Chart
│   ├── 6.png               # Order Volume Distribution Pie Chart
│   ├── 7.png               # ATE of Customer Frequency Bins on Cart Size
│   └── 8.png               # Multi-Treatment Interaction across Customer Segments
├── Links.docx              # Resource links & dataset references
├── Project_notebook.ipynb  # Main Jupyter Notebook containing complete analysis
├── requirements.txt        # Python package dependencies
└── README.md               # Project documentation
```

---

## 🗺️ Roadmap

- [ ] **Prophet & LSTM Integration**: Incorporate advanced sequential neural networks and Facebook Prophet for long-horizon demand forecasting.
- [ ] **Customer Lifetime Value (CLV) Modeling**: Build predictive CLV models combining order frequency and cart size trends.
- [ ] **Interactive Streamlit Dashboard**: Develop a web interface for business users to run dynamic ATE simulations under custom discount scenarios.

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. **Fork** the repository.
2. Create a feature branch: `git checkout -b feature/YourFeatureName`
3. Commit your changes: `git commit -m "Add YourFeatureName"`
4. Push to the branch: `git push origin feature/YourFeatureName`
5. Open a **Pull Request**.

---

## 📜 License

Distributed under the **MIT License**. See `LICENSE` for more information.

---

## 🙌 Credits & Acknowledgments

### Project Team
- **Abdul Rafey**
- **Arham Bin Imtiaz**
- **Sarfraz Ahmad**
- **Jawad Shakeel**
- **Uzayr Ali**

### Publications & References
- **Medium Article**: [Pakistan’s Largest E-commerce dataset](https://medium.com/@abdulrafey16504/pakistans-largest-e-commerce-dataset-e4c7a0aa0c04?postPublishedType=initial) by Abdul Rafey (Dec 2024).
- **Dataset Source**: Pakistan Largest Ecommerce Dataset (Kaggle).

---

## 📬 Contact & Support

For queries, suggestions, or collaboration opportunities, please open an issue in the [GitHub Issue Tracker](https://github.com/shortcut-jawad/E-commerce-DataModel/issues).
