# Part A — Data Audit and Cleaning Report

## 1. Raw Dataset Overview

The raw orders dataset contains **4,080 rows and 21 columns**. It contains 80 fully duplicated rows, leaving 4,000 unique orders after duplicate removal.

The dataset contains 1,048 customers and includes order details, delivery information, customer information and the refund target.

## 2. Data Types

| Column | Data type |
|---|---|
| order_id | str |
| customer_id | str |
| order_date | str |
| order_hour | int64 |
| city | str |
| city_tier | str |
| cuisine_category | str |
| membership_level | str |
| payment_mode | str |
| weather | str |
| items_count | int64 |
| order_value_inr | int64 |
| delivery_distance_km | float64 |
| promised_eta_min | int64 |
| actual_delivery_min | int64 |
| restaurant_rating | float64 |
| customer_age | float64 |
| customer_tenure_days | int64 |
| orders_last_90d | int64 |
| avg_order_value_inr | int64 |
| refund_requested | int64 |

## 3. Missing Values

| Column | Missing values |
|---|---:|
| restaurant_rating | 169 |
| customer_age | 195 |
| All other columns | 0 |

There are 364 missing values in total across the two affected columns.

## 4. Duplicate Rows

The raw dataset contains **80 fully duplicated rows**.

The cleaning function removes exact duplicate rows using `drop_duplicates(keep="first")`. This leaves 4,000 rows.

## 5. Numeric Summary

| Statistic | order_hour | items_count | order_value_inr | delivery_distance_km | promised_eta_min | actual_delivery_min |
|---|---:|---:|---:|---:|---:|---:|
| Count | 4080 | 4080 | 4080 | 4080 | 4080 | 4080 |
| Mean | 17.28 | 3.59 | 397.34 | 4.13 | 36.51 | 50.96 |
| Std | 3.78 | 1.58 | 370.40 | 2.37 | 9.92 | 18.84 |
| Min | 10 | 1 | 95 | 0.40 | 15 | 13 |
| 25% | 14 | 2 | 244.75 | 2.40 | 29 | 39 |
| 50% | 18 | 3 | 312 | 3.70 | 35 | 49 |
| 75% | 20 | 5 | 430 | 5.40 | 42 | 59 |
| Max | 23 | 9 | 8874 | 14 | 80 | 290 |

| Statistic | restaurant_rating | customer_age | customer_tenure_days | orders_last_90d | avg_order_value_inr | refund_requested |
|---|---:|---:|---:|---:|---:|---:|
| Count | 3911 | 3885 | 4080 | 4080 | 4080 | 4080 |
| Mean | 4.08 | 40.80 | 557.57 | 10.91 | 370.72 | 0.11 |
| Std | 0.49 | 13.89 | 293.42 | 5.78 | 184.17 | 0.31 |
| Min | 2.50 | 18 | 3 | 1 | 156 | 0 |
| 25% | 3.70 | 28 | 417.75 | 5 | 262 | 0 |
| 50% | 4.10 | 41 | 588 | 13 | 298.50 | 0 |
| 75% | 4.40 | 53 | 755 | 15 | 355 | 0 |
| Max | 5 | 65 | 1309 | 22 | 963 | 1 |

## 6. Cleaning Decisions

### Duplicate removal
Exact duplicate rows were removed while retaining the first occurrence. This prevents duplicated orders from affecting analysis and modelling.

### Date conversion
The `order_date` column was converted from text into datetime format using the explicit format `%d-%m-%Y`.

### Missing restaurant ratings
Missing restaurant ratings were filled using the median of 4.1. The median is suitable because it is less sensitive to unusually high or low ratings than the mean.

### Missing customer ages
Missing customer ages were filled using the median of 41 years. The median is a reasonable choice because it is robust to extreme age values.

### High-value orders
An `is_high_value_order` boolean column was created using the 1.5 × IQR rule. These orders were flagged rather than deleted because unusually high order values may represent genuine customer transactions and should remain available for analysis.

## 7. Feature Engineering Decisions

### Delivery distance bands

The following manually selected bins cover the observed distance range of 0.4–14 km:

| Band | Distance range |
|---|---|
| Very Short | 0–2 km |
| Short | Above 2–5 km |
| Medium | Above 5–10 km |
| Long | Above 10–15 km |

### Membership ordinal encoding

The membership mapping is:

- Basic = 0
- Silver = 1
- Gold = 2

Alphabetical integer encoding would be wrong because alphabetical order does not represent membership benefits or level. An explicit ordinal mapping preserves the intended Basic < Silver < Gold relationship.

### Scaling and test-set integrity

Feature scaling is performed later inside the modelling pipeline rather than during feature engineering. This ensures that the scaler is fitted using training data only, keeping the test set honest and avoiding data leakage.

A known simplification is that cleaning and customer segmentation statistics in Parts A and B are computed using all available rows by design.

## 8. Cleaning Validation

The cleaning function was tested on the raw orders dataset.

| Validation | Result |
|---|---:|
| Raw orders | 4,080 |
| Cleaned orders | 4,000 |
| Missing values after cleaning | 0 |
| Unique order IDs | 4,000 |
| Exact duplicate rows removed | 80 |

The cleaned dataset was saved as `data/processed/orders_clean.csv`.

The engineered feature dataset was saved as `data/processed/orders_features.csv` and contains 4,000 rows and 40 columns.

**Conclusion:** The raw data audit, cleaning and feature engineering steps were successfully completed and validated.
