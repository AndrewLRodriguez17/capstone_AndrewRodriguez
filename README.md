"""
ISM2411 Capstone — Ticket Arena Sales Analysis
Author: Andrew Rodriguez
Date:   [Submission Date]

Project Video: https://usfedu-my.sharepoint.com/personal/andrewluisrodriguez_usf_edu/_layouts/15/download.aspx?UniqueId=e4e315bd-f239-4c64-8469-ae074f56a14f&Translate=false&tempauth=v1.eyJzaXRlaWQiOiIwMjUwNjEwNC05MzVlLTRlMDItODAyNy0wNTgzZDliNzU2NjgiLCJhcHBfZGlzcGxheW5hbWUiOiJNaWNyb3NvZnQgVGVhbXMgV2ViIENsaWVudCIsImFwcGlkIjoiNWUzY2U2YzAtMmIxZi00Mjg1LThkNGItNzVlZTc4Nzg3MzQ2Iiwic25pZCI6IjY5IiwiYXVkIjoiMDAwMDAwMDMtMDAwMC0wZmYxLWNlMDAtMDAwMDAwMDAwMDAwL3VzZmVkdS1teS5zaGFyZXBvaW50LmNvbUA3NDFiZjdkZS1lMmU1LTQ2ZGYtOGQ2Ny04MjYwN2RmOWRlYWEiLCJleHAiOiIxNzk2NDk5NjM3In0.CkQKDGVudHJhX2NsYWltcxI0Q051czBkZ0dFQUFhRm5SUlRVdEZka2N4ZFVWcGMySXpTakJUVDBOcFFWRXFBREFCUUFFPRILCKiNxJypwuk_EAUaDTQ3LjIwMC4yMjIuNTkqLGVyOTdzcFpCeEVwMlk1WEFkc3V3U3AvQzhtZVB0dE4yZFJOOTMrRVk0OGc9MJ0BOAFCEKJVmu78gAEAc1srXvxgMk1KEGhhc2hlZHByb29mdG9rZW5SCFsia21zaSJdaiQwMGFjMjY2YS1lMDk5LTJkNjYtZWRiNy05NTJmNmY3ODVjNGVyKTBoLmZ8bWVtYmVyc2hpcHwxMDAzMjAwNWEzMTQ4N2Q3QGxpdmUuY29tegEyggESCd73G3Tl4t9GEY1ngmB9-d6qkgEGQW5kcmV3mgEJUm9kcmlndWV6ogEbYW5kcmV3bHVpc3JvZHJpZ3VlekB1c2YuZWR1qgEQMTAwMzIwMDVBMzE0ODdEN7IBV2NvbnRhaW5lci5zZWxlY3RlZCBteWZpbGVzLndyaXRlIGFsbHNpdGVzLmZ1bGxjb250cm9sIGFsbHNpdGVzLm1hbmFnZSBhbGxwcm9maWxlcy53cml0ZcgBAdIBJDAyY2JhMjk2LTM2MDctNDljOS1hNDE3LTU2N2JlMDhlOWRlOdoBEgmf_8df1RHiSBGiEy9Wkg8EZtoBEgnSm1dRfur8RhGhjG_zjijjS-IBFnRRTUtFdkcxdUVpc2IzSjBTT0NpQVHqAQdbIkNQMSJd8gEBMQ.WfkaoFR5db5mcZgFyL3F1DCGStXyyLYPzdIldq5Be2w&ApiVersion=2.1&FileDownCorrId=400f098c-2c66-44fb-a504-a2192b8c18f9

Business Questions:
  1. Which event brings in the most revenue, and in which months?
  2. Do last-minute buyers pay more, and how do they buy?
  3. What happened in August?

AI Disclosure: I did use AI to help and teach me what coding meant and tested me on what the code was supposed to look and gave me feedback
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "capstone_ticket_sales.csv"   # ← your dataset's file
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential identifiers
# Reason: cannot attribute revenue without an order date
df = df.dropna(subset=["order_date"])

# Parse order_date — coerce bad dates to NaT
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

# Fix unit_price: strip "$" and ",", convert to float
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float)

# Exclude returns (negative unit_price)
# Reason: question focuses on forward sales; returns analyzed separately
df = df[df["unit_price"] >= 0]

# Remove impossible values that describe() reveals
# Reason: a quantity of 9999 is a placeholder someone typed, not a real order
df = df[df["quantity_sold"] != 9999]

# Fill missing quantity_sold with median (low %, aggregate impact minimal)
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())

# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows
df["product_category"] = df["product_category"].str.strip().str.title()
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)

# Remove duplicates
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))

# 5. Business Questions
# Q1: Which event brings in the most revenue, and in which months?
monthly_revenue = df.groupby(["event_type", "month"])["revenue"].sum().unstack()

month_order = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]

monthly_revenue.plot(kind="bar", stacked=True, figsize=(12, 6))

plt.title("Monthly Revenue by Event Type and Month")
plt.xlabel("Month")
plt.ylabel("Revenue ($)")
plt.xticks(rotation=45)
plt.legend(title="Event Type")
plt.tight_layout()

plt.savefig("revenue_by_event_month.png")
plt.show()
# Analysis:
# The bar chart shows that Concerts generate the highest revenue, particularly in the summer months (June, July, August),
# while Sports events have a more consistent revenue stream throughout the year. Family Shows have lower revenue overall, with peaks in December.

# 6 Additional Question
# Q2: Do last-minute buyers pay more, and how do they buy?

df["buyer_timing"] = df["days_before_event"].apply(lambda x: "Last Minute" if x <= 7 else "Early")

avg_price = df.groupby("buyer_timing")["ticket_price"].mean()

last_minute = df[df["buyer_timing"] == "Last Minute"]


channel_orders = last_minute["sales_channel"].value_counts()

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

avg_price.plot(kind="bar", ax=ax[0])
plt.title("Average Ticket Price by Buyer Timing")
plt.xlabel("Buyer Timing")
plt.ylabel("Average Ticket Price ($)")


channel_orders.plot(kind="bar", ax=ax[1])
plt.title("Last Minute Buyers by Sales Channel")
plt.xlabel("Sales Channel")
plt.ylabel("Number of Orders")

plt.tight_layout()
plt.savefig("last_minute_buyers.png")
plt.show()
# Analysis:
# The analysis shows that last-minute buyers tend to pay a higher average ticket price compared to early buyers. 
# Additionally, the majority of last-minute purchases are made through online channels, indicating a preference for convenience and accessibility when buying tickets close to the event date.

# 7 Additional Question
# Q3: What happened in August?

monthly_totals = df.groupby("month")["revenue"].sum()

monthly_totals = monthly_totals.reindex(month_order)

august_data = df[df["month"] == 8]
august_revenue = august_data.groupby("event_type")["revenue"].sum()

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

monthly_totals.plot(kind="bar", ax=ax[0])
plt.title("Monthly Revenue")
plt.xlabel("Month")
plt.ylabel("Revenue ($)")
plt.xticks(rotation=45)

august_revenue.plot(kind="bar", ax=ax[1])
plt.title("August Revenue by Event Type")
plt.xlabel("Event Type")
plt.ylabel("Revenue ($)")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("august_revenue.png")
plt.show()
# Analysis:
# The analysis indicates that August experienced a significant spike in revenue, primarily driven by Concerts.
