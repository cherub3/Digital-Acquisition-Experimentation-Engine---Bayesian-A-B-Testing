# 🏦 Enterprise Digital Acquisition: Bayesian A/B Decision Engine

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/DuckDB-In--Memory_SQL-yellow.svg)](https://duckdb.org/)
[![Bayesian Stats](https://img.shields.io/badge/Stats-Bayesian_Beta--Binomial-brightgreen.svg)]()
[![Business Impact](https://img.shields.io/badge/Projected_Lift-$1.58M-success.svg)]()

## 📌 Executive Summary
This project evaluates a redesigned credit card application flow (Variant B) against a legacy baseline (Variant A). Traditional frequentist A/B testing relies on static p-values, which fail to quantify the direct financial impact or the true probability of success for a business stakeholder.

**The Solution:** I engineered an end-to-end experimentation pipeline that moves beyond basic A/B testing by:
1. **Cleaning 500k+ messy enterprise event logs** using an in-memory DuckDB SQL pipeline.
2. **Replacing p-values with a Bayesian Beta-Binomial model**, utilizing informed priors based on historical baselines.
3. **Translates statistical certainty into Business Impact**, outputting 95% High-Density Intervals (HDI) and a Customer Lifetime Value (CLV) sensitivity matrix.

**🏆 The Verdict:** The model guarantees with >99.9% confidence that Variant B outperforms the legacy flow across all segments, projecting an incremental **$1.58 Million** in base Customer Lifetime Value (CLV) revenue.

---

## ⚙️ The Business Problem & Strategy
**The Scenario:** A financial institution rolled out a new "Apply Now" digital experience. Real-world tracking data is rarely clean—it contains ad-blocker failures, duplicate server retries, and system timeouts. 

**The Strategy:**
* **Simulate Reality:** Engineered a synthetic dataset of 500,000 logs with intentional 1-3% enterprise-level anomalies to demonstrate robust ETL capabilities.
* **SQL Quality Gates:** Built an automated multi-CTE SQL pipeline using `DuckDB` to quarantine bad data before it could contaminate the Bayesian priors.
* **Speak in Dollars:** A "winning variant" means nothing without financial context. Uplift was translated into incremental acquired customers and multiplied by a baseline CLV of $150.

---

## 🛠️ Tech Stack & Architecture
* **Language:** Python
* **Data Engineering & ETL:** `DuckDB` (for fast, in-memory SQL aggregation)
* **Statistical Modeling:** `SciPy` (Beta continuous distributions), `NumPy` (Monte Carlo simulations)
* **Experiment Validation:** `statsmodels` (Pre-test Statistical Power analysis)
* **Visualizations:** `Matplotlib` (Posterior probability density plots)

---

## 🧮 The Technical Pipeline

### 1. Pre-Test Power Analysis
Before analyzing the results, I utilized `statsmodels.stats.power` to prove that the sample size (~250k sessions per variant) possessed **100% statistical power** to detect a Minimum Detectable Effect (MDE) of just 1.5%.

### 2. SQL Data Extraction & Asserts
Instead of basic Pandas filtering, the pipeline executes a multi-CTE SQL query to:
* Deduplicate sessions caused by rapid server retries.
* Quarantine records with `NULL` tracking pixels.
* Filter broken UNIX epoch timestamps.
* *Production-Grade Step:* Implemented `assert` statements (`assert len(clean_df) > 0`) to act as a quality gate, ensuring the pipeline crashes safely if invalid traffic counts are detected.

### 3. Bayesian Multi-Armed Bandit & Informed Priors
Rather than using a naive, uninformative `Beta(1,1)` prior, the model was seeded with an **Informed Prior of `Beta(7, 93)`**, reflecting a historical baseline conversion rate of 7% weighted by 100 prior visitors.
* 100,000 Monte Carlo draws were simulated per segment to calculate continuous posterior