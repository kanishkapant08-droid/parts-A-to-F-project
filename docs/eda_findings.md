# Exploratory Data Analysis (EDA) Findings

## 1. Five-Number Summary

| Statistic | Order Value (INR) | Delivery Distance (km) | Actual Delivery (min) | Restaurant Rating |
|---|---:|---:|---:|---:|
| Minimum | 95 | 0.4 | 13 | 2.5 |
| 25th percentile | 245 | 2.4 | 39 | 3.8 |
| Median | 311 | 3.7 | 49 | 4.1 |
| 75th percentile | 429 | 5.4 | 59 | 4.4 |
| Maximum | 8,874 | 14.0 | 290 | 5.0 |

**Most skewed variable:** `order_value_inr` is the most positively skewed variable, with skewness of 12.59. A small number of unusually high-value orders create a long right tail.

## 2. Skewness

| Variable | Skewness |
|---|---:|
| Order value | 12.5939 |
| Delivery distance | 1.0649 |
| Actual delivery time | 2.5992 |
| Restaurant rating | -0.1438 |

Actual delivery time is also positively skewed, while restaurant ratings are approximately symmetric with a slight negative skew.

## 3. IQR Outlier Analysis

Outliers were identified using the 1.5 × IQR rule.

| Variable | Number of Outliers |
|---|---:|
| Order value (INR) | 410 |
| Delivery distance (km) | 105 |
| Actual delivery time (min) | 105 |
| Restaurant rating | 23 |

Order value has the largest number of IQR outliers. These observations were retained because unusual values may represent genuine orders or delivery situations and should not automatically be deleted.

## 4. Correlation with Refund Requests

Numeric variables are sorted by the absolute value of their correlation with `refund_requested`.

| Variable | Correlation |
|---|---:|
| Actual delivery time | 0.3323 |
| Restaurant rating | -0.1200 |
| Order hour | 0.0784 |
| Items count | 0.0503 |
| Average order value | 0.0366 |
| Orders in last 90 days | -0.0364 |
| Customer tenure | -0.0175 |
| Delivery distance | 0.0161 |
| Promised ETA | 0.0143 |
| Customer age | -0.0072 |
| Order value | 0.0032 |

Actual delivery time has the strongest positive correlation with refund requests. Restaurant rating has a weaker negative correlation. These are associations and do not establish causation.

## 5. Refund Rate by Category

### City Tier

| City Tier | Refund Rate (%) |
|---|---:|
| Metro | 10.05 |
| Tier-2 | 13.10 |

Tier-2 cities have a higher refund rate than Metro cities in this dataset.

### Payment Mode

| Payment Mode | Refund Rate (%) |
|---|---:|
| Card | 10.77 |
| Cash on Delivery | 12.10 |
| UPI | 10.06 |
| Wallet | 11.33 |

Cash on Delivery has the highest refund rate among the payment modes.

### Weather

| Weather | Refund Rate (%) |
|---|---:|
| Clear | 9.72 |
| Rain | 14.68 |

Orders during rainy weather have a higher refund rate than orders during clear weather.

## 6. Key Findings

1. Order value is highly right-skewed, indicating a small number of unusually expensive orders.
2. Actual delivery time has the strongest correlation with refund requests among the numeric variables examined.
3. Tier-2 cities show a higher refund rate than Metro cities.
4. Cash on Delivery has the highest refund rate among payment methods.
5. Rainy weather is associated with a higher refund rate.
6. These findings are exploratory and do not prove that any individual factor causes a refund.
