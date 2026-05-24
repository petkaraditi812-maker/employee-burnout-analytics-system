import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_employee_burnout.csv")

# -----------------------------------
# DATASET OVERVIEW
# -----------------------------------

print("DATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns)

# -----------------------------------
# BURN RATE DISTRIBUTION
# -----------------------------------

plt.figure(figsize=(8,5))

sns.histplot(df["Burn Rate"], bins=20)

plt.title("Burn Rate Distribution")
plt.xlabel("Burn Rate")
plt.ylabel("Employee Count")

plt.show()

# -----------------------------------
# GENDER VS BURN RATE
# -----------------------------------

plt.figure(figsize=(6,5))

sns.boxplot(x="Gender", y="Burn Rate", data=df)

plt.title("Gender vs Burn Rate")

plt.show()

# -----------------------------------
# MENTAL FATIGUE VS BURN RATE
# -----------------------------------

plt.figure(figsize=(8,5))

sns.scatterplot(
    x="Mental Fatigue Score",
    y="Burn Rate",
    data=df
)

plt.title("Mental Fatigue vs Burn Rate")

plt.show()

# -----------------------------------
# COMPANY TYPE ANALYSIS
# -----------------------------------

plt.figure(figsize=(6,5))

sns.barplot(
    x="Company Type",
    y="Burn Rate",
    data=df
)

plt.title("Company Type vs Burn Rate")

plt.show()