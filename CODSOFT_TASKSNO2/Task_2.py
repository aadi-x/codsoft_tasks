# ==========================================
# CodSoft Internship - Task 2
# Exploratory Data Analysis (EDA)
# Dataset: Titanic
# Created By: Aditya Walvekar
# ==========================================

# ==========================================
# Import Libraries
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("train.csv")

# ==========================================
# Display Dataset
# ==========================================

print("\n========== FIRST 5 ROWS ==========\n")
print(df.head())

print("\n========== LAST 5 ROWS ==========\n")
print(df.tail())

# ==========================================
# Dataset Shape
# ==========================================

print("\n========== DATASET SHAPE ==========\n")
print(df.shape)

# ==========================================
# Dataset Columns
# ==========================================

print("\n========== DATASET COLUMNS ==========\n")
print(df.columns)

# ==========================================
# Dataset Information
# ==========================================

print("\n========== DATASET INFO ==========\n")
print(df.info())

# ==========================================
# Missing Values
# ==========================================

print("\n========== MISSING VALUES ==========\n")
print(df.isnull().sum())

# ==========================================
# Duplicate Rows
# ==========================================

print("\n========== DUPLICATE ROWS ==========\n")
print(df.duplicated().sum())

# ==========================================
# Statistical Summary
# ==========================================

print("\n========== STATISTICAL SUMMARY ==========\n")
print(df.describe())

# ==========================================
# Correlation Matrix
# ==========================================

numeric_df = df.select_dtypes(include=np.number)

print("\n========== CORRELATION ==========\n")
print(numeric_df.corr())

# ==========================================
# GRAPH 1 : Survival Count
# ==========================================

plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.savefig("survival_count.png")
plt.show()

# ==========================================
# GRAPH 2 : Passenger Class
# ==========================================

plt.figure(figsize=(6,4))
sns.countplot(x="Pclass", data=df)
plt.title("Passenger Class Distribution")
plt.savefig("passenger_class.png")
plt.show()

# ==========================================
# GRAPH 3 : Gender Distribution
# ==========================================

plt.figure(figsize=(6,4))
sns.countplot(x="Sex", data=df)
plt.title("Gender Distribution")
plt.savefig("gender_distribution.png")
plt.show()

# ==========================================
# GRAPH 4 : Age Distribution
# ==========================================

plt.figure(figsize=(7,5))
sns.histplot(df["Age"], bins=30, kde=True)
plt.title("Age Distribution")
plt.savefig("age_distribution.png")
plt.show()

# ==========================================
# GRAPH 5 : Fare Distribution
# ==========================================

plt.figure(figsize=(7,5))
sns.histplot(df["Fare"], bins=30, kde=True)
plt.title("Fare Distribution")
plt.savefig("fare_distribution.png")
plt.show()

# ==========================================
# GRAPH 6 : Age Boxplot (Outliers)
# ==========================================

plt.figure(figsize=(6,4))
sns.boxplot(y=df["Age"])
plt.title("Age Outliers")
plt.savefig("age_boxplot.png")
plt.show()

# ==========================================
# GRAPH 7 : Fare Boxplot (Outliers)
# ==========================================

plt.figure(figsize=(6,4))
sns.boxplot(y=df["Fare"])
plt.title("Fare Outliers")
plt.savefig("fare_boxplot.png")
plt.show()

# ==========================================
# GRAPH 8 : Survival by Gender
# ==========================================

plt.figure(figsize=(6,4))
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Survival by Gender")
plt.savefig("survival_gender.png")
plt.show()

# ==========================================
# GRAPH 9 : Survival by Passenger Class
# ==========================================

plt.figure(figsize=(6,4))
sns.countplot(x="Pclass", hue="Survived", data=df)
plt.title("Survival by Passenger Class")
plt.savefig("survival_pclass.png")
plt.show()

# ==========================================
# GRAPH 10 : Correlation Heatmap
# ==========================================

plt.figure(figsize=(10,8))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()

# ==========================================
# Final Report
# ==========================================

print("\n===================================")
print("        EDA REPORT")
print("===================================")

print("1. Dataset contains", df.shape[0], "rows and", df.shape[1], "columns.")
print("2. Missing values are mainly present in Age, Cabin and Embarked.")
print("3. Passenger Class 3 has the highest number of passengers.")
print("4. Female passengers have a higher survival rate than males.")
print("5. Fare contains several outliers.")
print("6. Age also contains some outliers.")
print("7. Passenger Class has a relationship with survival.")
print("8. Correlation Heatmap shows relationships between numerical features.")

print("\n===================================")
print("EDA Completed Successfully")
print("===================================")