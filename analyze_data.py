
# ============================================================
# BRAZILIAN E-COMMERCE SALES ANALYSIS
# Olist Public Dataset | 2016–2018
# ============================================================


# 1. IMPORTS AND CONFIGURATION


import os
from pathlib import Path
import pandas as pd


# Project directory
PROJECT_DIR = Path(__file__).resolve().parent

# Dataset directory
DATASET_PATH = Path(
    os.getenv(
        "OLIST_DATASET_PATH",
        PROJECT_DIR / "data" / "brazilian-ecommerce"
    )
)


# 2. LOAD DATASETS

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset directory not found: {DATASET_PATH}\n"
        "Please download the Olist dataset and configure its location."
    )

orders = pd.read_csv(
    DATASET_PATH / "olist_orders_dataset.csv"
)

order_items = pd.read_csv(
    DATASET_PATH / "olist_order_items_dataset.csv"
)

products = pd.read_csv(
    DATASET_PATH / "olist_products_dataset.csv"
)

customers = pd.read_csv(
    DATASET_PATH / "olist_customers_dataset.csv"
)

sellers = pd.read_csv(
    DATASET_PATH / "olist_sellers_dataset.csv"
)

payments = pd.read_csv(
    DATASET_PATH / "olist_order_payments_dataset.csv"
)

reviews = pd.read_csv(
    DATASET_PATH / "olist_order_reviews_dataset.csv"
)


# 3. DATA PREPARATION

# Convert date columns to datetime

date_columns = [
    "order_purchase_timestamp",
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
]

for column in date_columns:
    orders[column] = pd.to_datetime(orders[column])

# Merge order items with product information

sales_products = order_items.merge(
    products,
    on="product_id",
    how="left"
)


# 4. SALES PERFORMANCE

# Calculate total product and shipping revenue

total_product_revenue = order_items["price"].sum()

total_shipping_revenue = order_items["freight_value"].sum()

# Calculate the value of each order

order_totals = order_items.groupby("order_id").agg(
    order_value=("price", "sum"),
    shipping_value=("freight_value", "sum")
)

# Calculate average order value

average_order_value = order_totals["order_value"].mean()

# Calculate average order value including shipping

order_totals["total_value"] = (
    order_totals["order_value"] +
    order_totals["shipping_value"]
)

average_total_value = order_totals["total_value"].mean()

# Monthly order trends

monthly_orders = (
    orders.groupby(
        orders["order_purchase_timestamp"].dt.to_period("M")
    )["order_id"]
    .count()
)

print("\n--- SALES PERFORMANCE ---")

print(f"Total product revenue: R$ {total_product_revenue:,.2f}")
print(f"Total shipping revenue: R$ {total_shipping_revenue:,.2f}")
print(f"Average order value: R$ {average_order_value:,.2f}")
print(
    "Average order value including shipping: "
    f"R$ {average_total_value:,.2f}"
)


# 5. PRODUCT ANALYSIS

# Product sales and revenue by category

category_summary = sales_products.groupby(
    "product_category_name"
).agg(
    total_items_sold=("product_id", "count"),
    total_revenue=("price", "sum"),
    average_price=("price", "mean")
)

category_summary = category_summary.sort_values(
    by="total_revenue",
    ascending=False
)

# Average shipping cost by category

shipping_by_category = (
    sales_products.groupby("product_category_name")["freight_value"]
    .mean()
    .sort_values(ascending=False)
)

# Correlation between product dimensions and shipping cost

product_shipping_correlation = sales_products[
    [
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm"
    ]
].corrwith(sales_products["freight_value"])

product_shipping_correlation = product_shipping_correlation.sort_values(
    ascending=False
)

print("\n--- PRODUCT ANALYSIS ---")

print("\nTop 10 categories by revenue:")
print(category_summary.head(10).to_string())

print("\nTop 10 categories by average shipping cost:")
print(shipping_by_category.head(10).to_string())

print("\nProduct characteristics and shipping cost correlation:")
print(product_shipping_correlation)


# 6. CUSTOMER ANALYSIS

# Count unique customers

unique_customers = customers["customer_unique_id"].nunique()

customer_records = customers["customer_id"].nunique()

# Identify repeat customers

customer_order_counts = customers["customer_unique_id"].value_counts()

repeat_customers = customer_order_counts[
    customer_order_counts > 1
]

repeat_customer_rate = (
    len(repeat_customers) / unique_customers
) * 100

# Unique customers by state

unique_customers_by_state = (
    customers.groupby("customer_state")["customer_unique_id"]
    .nunique()
    .sort_values(ascending=False)
)

# Customer percentage by state

customer_state_percentage = (
    unique_customers_by_state / unique_customers
) * 100

# Unique customers by city

unique_customers_by_city = (
    customers.groupby("customer_city")["customer_unique_id"]
    .nunique()
    .sort_values(ascending=False)
)

# Distribution of orders per customer

orders_per_customer_distribution = (
    customer_order_counts.value_counts().sort_index()
)

print("\n--- CUSTOMER ANALYSIS ---")

print(f"Customer records: {customer_records:,}")
print(f"Unique customers: {unique_customers:,}")
print(f"Repeat customers: {len(repeat_customers):,}")
print(f"Repeat customer rate: {repeat_customer_rate:.2f}%")

print("\nTop 10 states by unique customers:")
print(unique_customers_by_state.head(10))

print("\nTop 10 cities by unique customers:")
print(unique_customers_by_city.head(10))

print("\nOrders per customer distribution:")
print(orders_per_customer_distribution)


# 7. SELLER ANALYSIS

# Calculate seller performance

seller_revenue = order_items.groupby("seller_id").agg(
    total_revenue=("price", "sum"),
    total_items_sold=("order_id", "count"),
    total_orders=("order_id", "nunique")
)

# Calculate average revenue per item sold

seller_revenue["average_item_value"] = (
    seller_revenue["total_revenue"] /
    seller_revenue["total_items_sold"]
)

seller_revenue = seller_revenue.sort_values(
    by="total_revenue",
    ascending=False
)

# Focus on sellers with at least 50 items sold

established_sellers = seller_revenue[
    seller_revenue["total_items_sold"] >= 50
]

top_average_sellers = established_sellers.sort_values(
    by="average_item_value",
    ascending=False
)

# Count sellers by state

sellers_by_state = sellers["seller_state"].value_counts()

# Compare customers and sellers by state

state_analysis = pd.DataFrame({
    "unique_customers": unique_customers_by_state,
    "total_sellers": sellers_by_state
}).fillna(0)

state_analysis["customers_per_seller"] = (
    state_analysis["unique_customers"] /
    state_analysis["total_sellers"].replace(0, pd.NA)
)

state_analysis = state_analysis.sort_values(
    by="customers_per_seller",
    ascending=False
)

print("\n--- SELLER ANALYSIS ---")

print("\nTop 10 sellers by revenue:")
print(seller_revenue.head(10).to_string())

print("\nTop 10 established sellers by average item value:")
print(top_average_sellers.head(10).to_string())

print("\nSellers by state:")
print(sellers_by_state.head(10))

print("\nCustomers per seller by state:")
print(state_analysis.to_string())


# 8. PAYMENT ANALYSIS

# Calculate payment method percentages

payment_percentages = (
    payments["payment_type"].value_counts(normalize=True) * 100
)

# Calculate payment metrics by payment method

payment_summary = payments.groupby("payment_type").agg(
    total_payment_value=("payment_value", "sum"),
    average_payment_value=("payment_value", "mean"),
    number_of_payment_records=("payment_value", "count")
)

# Calculate revenue percentage by payment method

payment_summary["revenue_percentage"] = (
    payment_summary["total_payment_value"] /
    payment_summary["total_payment_value"].sum()
) * 100

payment_summary = payment_summary.sort_values(
    by="total_payment_value",
    ascending=False
)

print("\n--- PAYMENT ANALYSIS ---")

print("\nPayment method percentages:")
print(payment_percentages.round(2))

print("\nPayment summary:")
print(payment_summary.to_string())


# 9. DELIVERY ANALYSIS

# Filter delivered orders

delivered_orders = orders[
    orders["order_status"] == "delivered"
].copy()

# Calculate delivery time in days

delivered_orders["delivery_days"] = (
    delivered_orders["order_delivered_customer_date"] -
    delivered_orders["order_purchase_timestamp"]
).dt.total_seconds() / 86400

# Calculate average, fastest and slowest delivery times

average_delivery_days = delivered_orders["delivery_days"].mean()

fastest_delivery = delivered_orders["delivery_days"].min()

slowest_delivery = delivered_orders["delivery_days"].max()

# Identify late deliveries

delivered_orders["delivery_status"] = (
    delivered_orders["order_delivered_customer_date"] >
    delivered_orders["order_estimated_delivery_date"]
)

late_delivery_rate = (
    delivered_orders["delivery_status"].mean()
) * 100

# Merge delivery information with customer states

orders_with_customers = delivered_orders.merge(
    customers[["customer_id", "customer_state"]],
    on="customer_id",
    how="left"
)

# Average delivery time by state

delivery_by_state = orders_with_customers.groupby(
    "customer_state"
).agg(
    average_delivery_days=("delivery_days", "mean"),
    total_orders=("order_id", "count")
)

delivery_by_state = delivery_by_state.sort_values(
    by="average_delivery_days",
    ascending=False
)

# Late delivery rate by state

delivery_status_by_state = orders_with_customers.groupby(
    "customer_state"
).agg(
    late_orders=("delivery_status", "sum"),
    total_orders=("order_id", "count")
)

delivery_status_by_state["late_delivery_rate"] = (
    delivery_status_by_state["late_orders"] /
    delivery_status_by_state["total_orders"]
) * 100

delivery_status_by_state = delivery_status_by_state.sort_values(
    by="late_delivery_rate",
    ascending=False
)

print("\n--- DELIVERY ANALYSIS ---")

print(f"Average delivery time: {average_delivery_days:.2f} days")
print(f"Fastest delivery: {fastest_delivery:.2f} days")
print(f"Slowest delivery: {slowest_delivery:.2f} days")
print(f"Late delivery rate: {late_delivery_rate:.2f}%")

print("\nStates with the longest average delivery times:")
print(delivery_by_state.head(10).to_string())

print("\nStates with the highest late delivery rates:")
print(delivery_status_by_state.head(10).to_string())


# 10. CUSTOMER REVIEW ANALYSIS

# Review score distribution

review_score_distribution = (
    reviews["review_score"].value_counts().sort_index()
)

review_score_percentage = (
    reviews["review_score"].value_counts(normalize=True).sort_index()
) * 100

# Calculate positive, neutral and negative reviews

positive_reviews = (reviews["review_score"] >= 4).sum()

neutral_reviews = (reviews["review_score"] == 3).sum()

negative_reviews = (reviews["review_score"] <= 2).sum()

total_reviews = reviews["review_score"].count()

positive_percentage = (
    positive_reviews / total_reviews
) * 100

neutral_percentage = (
    neutral_reviews / total_reviews
) * 100

negative_percentage = (
    negative_reviews / total_reviews
) * 100

overall_review_score = reviews["review_score"].mean()

# Merge reviews with delivery information

orders_reviews = orders_with_customers.merge(
    reviews[["order_id", "review_score"]],
    on="order_id",
    how="inner"
)

# Compare average review scores by delivery status

review_by_delivery = orders_reviews.groupby(
    "delivery_status"
).agg(
    average_review_score=("review_score", "mean"),
    total_reviews=("review_score", "count")
)

review_by_delivery["average_review_score"] = (
    review_by_delivery["average_review_score"].round(2)
)

# Review score distribution by delivery status

review_distribution_by_delivery = pd.crosstab(
    orders_reviews["delivery_status"],
    orders_reviews["review_score"],
    normalize="index"
) * 100

print("\n--- CUSTOMER REVIEW ANALYSIS ---")

print(f"Overall average review score: {overall_review_score:.2f}")

print(f"Positive reviews: {positive_percentage:.2f}%")
print(f"Neutral reviews: {neutral_percentage:.2f}%")
print(f"Negative reviews: {negative_percentage:.2f}%")

print("\nReview score distribution:")
print(review_score_distribution)

print("\nAverage review score by delivery status:")
print(review_by_delivery)

print("\nReview distribution by delivery status (%):")
print(review_distribution_by_delivery.round(2))


# ============================================================
# END OF ANALYSIS
# ============================================================
