# Capstone Project

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# 1. Load the dataset
DATA_FILE = 'data/capstone_ticket_sales.csv'
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# 2. Data Cleaning
# Document every decision with a comment explaining WHY.

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential identifiers
# Reason: cannot attribute revenue without a purchase date
df = df.dropna(subset=["purchase_date"])

# Parse purchase_date — coerce bad dates to NaT
df["purchase_date"] = pd.to_datetime(df["purchase_date"], errors="coerce")

# Fix ticket_price: strip "$" and ",", convert to float
df["ticket_price"] = df["ticket_price"].str.replace("$", "", regex=False)
df["ticket_price"] = df["ticket_price"].str.replace(",", "", regex=False).astype(float)

# Exclude returns (negative ticket_price)
# Reason: question focuses on forward sales; returns analyzed separately
df = df[df["ticket_price"] >= 0]

# Remove impossible values that describe() reveals
# Reason: a quantity of 9999 is a placeholder someone typed, not a real order
df = df[df["tickets"] != 9999]

# Fill missing tickets with median (low %, aggregate impact minimal)
df["tickets"] = df["tickets"].fillna(df["tickets"].median())

# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows
df["event_type"] = df["event_type"].str.strip().str.title()
df["event_type"] = df["event_type"].replace(
    {"concrt": "Concert", 
     "Family  show": "Family Show"})
df["event_type"] = df["event_type"].str.title()
df["seat_section"] = df["seat_section"].str.strip().str.title()
df["sales_channel"] = df["sales_channel"].str.strip().str.title()
df["fan_type"] = df["fan_type"].str.strip().str.title()


# Remove duplicates
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# 3. Derived columns
df["revenue"] = df["ticket_price"] * df["tickets"]
df["month"] = df["purchase_date"].dt.month
df["quarter"] = df["purchase_date"].dt.quarter

# 4. Descriptive statistics
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by event type:")
print(df.groupby("event_type")["revenue"].sum().sort_values(ascending=False))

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

monthly_totals = monthly_totals.reindex(range(1, 13), fill_value=0)

august_data = df[df["month"] == 8]
august_revenue = august_data.groupby("event_type")["revenue"].sum()

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

monthly_totals.plot(kind="bar", ax=ax[0])
ax[0].set_title("Monthly Revenue")
ax[0].set_xlabel("Month")
ax[0].set_ylabel("Revenue ($)")
ax[0].set_xticks(range(len(month_order)), labels=month_order, rotation=45)

august_revenue.plot(kind="bar", ax=ax[1])
ax[1].set_title("August Revenue by Event Type")
ax[1].set_xlabel("Event Type")
ax[1].set_ylabel("Revenue ($)")
ax[1].set_xticks(range(len(august_revenue.index)), labels=august_revenue.index, rotation=45)

plt.tight_layout()
plt.savefig("august_revenue.png")
plt.show()
# Analysis:
# The analysis indicates that August experienced a significant spike in revenue, primarily driven by Concerts.

# 8 Save Clean Data
df.to_csv("cleaned_ticket_sales.csv", index=False)
print("\nCapstone complete. Cleaned data saved to 'data/cleaned_ticket_sales.csv'.")