import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# data load kiya
df = pd.read_csv('Ride_data.csv', encoding='latin1')

# datetime conversion (important)
df['start_time'] = pd.to_datetime(df['start_time'], errors='coerce', dayfirst=True)
df['end_time'] = pd.to_datetime(df['end_time'], errors='coerce', dayfirst=True)

# galat rows hata di
df = df.dropna(subset=['start_time', 'end_time'])

# missing values handle kiye
df['rating'] = df['rating'].fillna(df['rating'].median())
df['tip'] = df['tip'].fillna(0)

# important null hata diye
df = df.dropna(subset=['city', 'fare'])

# ride duration nikala (minutes me)
df['ride_duration'] = (df['end_time'] - df['start_time']).dt.total_seconds() / 60

# ---------------- analysis ---------------- #

# avg fare city wise
city_summary = df.groupby("city")["fare"].mean().sort_values(ascending=False)

# monthly revenue (FIXED)
monthly_rev = df.set_index("start_time")["fare"].resample("ME").sum()

# top drivers
top_drivers = df.groupby("driver_id")["fare"].sum().sort_values(ascending=False).head(10)

# payment share
pay_share = df['payment_type'].value_counts(normalize=True) * 100

# total revenue by city
fare_total = df.groupby("city")["fare"].sum().sort_values(ascending=False)

# vehicle revenue
vehicle_rev = df.groupby("vehicle_type")["fare"].sum().sort_values(ascending=False)

# ---------------- plotting ---------------- #

sns.set_style("whitegrid")

# dashboard 1
fig, axes = plt.subplots(2, 2, figsize=(14, 8))

# avg fare
sns.barplot(x=city_summary.index, y=city_summary.values, ax=axes[0,0])
axes[0,0].set_title("Average Fare per City")
axes[0,0].tick_params(axis='x', rotation=25)

# monthly revenue
monthly_rev.plot(ax=axes[0,1])
axes[0,1].set_title("Monthly Revenue")

# top drivers
sns.barplot(x=top_drivers.values, y=top_drivers.index, ax=axes[1,0])
axes[1,0].set_title("Top Drivers")

# payment type
axes[1,1].pie(pay_share.values, labels=pay_share.index, autopct='%1.1f%%')
axes[1,1].set_title("Payment Type")

plt.tight_layout()
plt.show()

# dashboard 2
fig, axes = plt.subplots(2, 2, figsize=(14, 8))

# revenue by city
sns.barplot(y=fare_total.index, x=fare_total.values, ax=axes[0,0])
axes[0,0].set_title("Revenue by City")

# vehicle revenue
sns.barplot(x=vehicle_rev.index, y=vehicle_rev.values, ax=axes[0,1])
axes[0,1].set_title("Revenue by Vehicle")

# tip distribution
sns.boxplot(x='payment_type', y='tip', data=df, ax=axes[1,0])
axes[1,0].set_title("Tip Distribution")

# ride duration
sns.histplot(df['ride_duration'], bins=30, ax=axes[1,1])
axes[1,1].set_title("Ride Duration")

plt.tight_layout()
plt.show()