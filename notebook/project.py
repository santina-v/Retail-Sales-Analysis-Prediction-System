import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# -----------------------------
# LOAD DATASET
# -----------------------------

df = pd.read_csv("../dataset/retail_sales_dataset.csv")

print("First 5 Rows")
print(df.head())

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

# -----------------------------
# DATA CLEANING
# -----------------------------

df.drop_duplicates(inplace=True)

# Convert date column
df['Date'] = pd.to_datetime(df['Date'])

# -----------------------------
# VISUALIZATION 1
# Sales by Gender
# -----------------------------

plt.figure(figsize=(6,4))
sns.barplot(x='Gender', y='Total Amount', data=df)

plt.title("Sales by Gender")

plt.savefig("../images/sales_by_gender.png")
plt.show()

# -----------------------------
# VISUALIZATION 2
# Monthly Sales Trend
# -----------------------------

monthly_sales = df.groupby(df['Date'].dt.month)['Total Amount'].sum()

plt.figure(figsize=(10,5))
monthly_sales.plot()

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")

plt.savefig("../images/monthly_sales_trend.png")
plt.show()

# -----------------------------
# MACHINE LEARNING PREDICTION
# -----------------------------

# Feature selection
X = df[['Age', 'Quantity', 'Price per Unit']]
y = df['Total Amount']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMean Absolute Error:", mae)
print("R2 Score:", r2)

# -----------------------------
# ACTUAL VS PREDICTED GRAPH
# -----------------------------

plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")

plt.title("Actual vs Predicted Sales")

plt.savefig("../images/actual_vs_predicted.png")
plt.show()

print("\nReal-World Data Project Completed Successfully!")