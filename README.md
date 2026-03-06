## AI-Driven-Insurance-Fraud-Detection-A-Hybrid-Unsupervised-Supervised-Approach
An end-to-end fraud detection pipeline that combines behavioral feature engineering, Isolation Forest (unsupervised), and XGBoost (supervised). Features a custom cost-benefit optimization matrix to minimize business loss from fraudulent payouts.


# Insurance Fraud Claim Detection

This project implements a sophisticated machine learning pipeline designed to identify fraudulent insurance claims. Rather than relying solely on raw data, this model utilizes behavioral heuristics, unsupervised anomaly detection, and gradient boosting to flag high-risk claims for manual investigation.

# 🚀 Project Overview

Insurance fraud costs the industry billions annually. This project approaches the problem by:Engineering Behavioral Flags: Identifying suspicious patterns (e.g., "Honeymoon" claims filed immediately after policy purchase).Hybrid Modeling: Using an Isolation Forest to generate anomaly scores, which are then fed into an XGBoost classifier as a high-value feature.Business Logic Optimization: Moving beyond simple accuracy to optimize for Total Business Loss, where the cost of a False Negative (missed fraud) is significantly higher than a False Positive (manual review).

# 🛠️ Feature Engineering (The "Secret Sauce")

Data alone isn't enough; context is key. This pipeline creates several "Behavioral Flags":Honeymoon Flag: Claims filed within the first 14 days of a policy.State Mismatch: When the incident occurs in a different state than the policy registration.Police Inconsistency: Claims where authorities were contacted, but no police report is available.Witness Suspicion: Flags cases with zero or an excessive number (>3) of witnesses.Behavioral Fraud Score: A weighted aggregate of the above risks to provide a holistic "suspicion" metric.

# 🤖 The Model Architecture

Part A: Unsupervised Anomaly Detection
Using Isolation Forest, we isolate observations that deviate from the norm. This produces an anomaly_score that captures "weird" data points that might not yet be labeled as fraud.

Part B: Supervised ClassificationAn XGBoost Classifier is trained on both the original features and the newly generated anomaly scores.Imbalance Handling: Uses scale_pos_weight=10 to account for the rarity of fraud cases.Optimization: Uses log-loss as the evaluation metric to ensure probability calibration.

# 💰 Business Impact & Evaluation
Standard metrics like Accuracy are misleading in fraud detection. This project utilizes a Cost-Benefit Matrix:$$\text{Total Loss} = (FP \times \text{Investigation Cost}) + (FN \times \text{Fraud Payout})$$Investigation Cost (FP): $200 (Cost of a manual adjuster review).Missed Fraud (FN): $10,000 (The cost of paying out a fraudulent claim).The model automatically calculates the Optimal Probability Threshold to minimize this loss, rather than defaulting to the standard 0.5.

# 📊 Key Results
Fraud Capture Rate: Calculated for the top 10% of riskiest claims.Financial Savings: Comparison between the "Baseline" (paying all claims) and the "Model-Informed" strategy.Feature Importance: Insights into which variables (like total_claim_amount or behavioral_fraud_score) drive the most risk.
