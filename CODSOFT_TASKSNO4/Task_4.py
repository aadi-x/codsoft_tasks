import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. DATA PREPARATION (Dummy Data Setup)
# ==========================================
# Note: Agar actual file hai toh isko comment karke pd.read_csv('file.csv') use kar lena
np.random.seed(42)
data = {
    'CustomerID': range(1, 201),
    'Age': np.random.randint(18, 70, 200),
    'Annual_Income_k$': np.random.randint(15, 150, 200),
    'Spending_Score_1_to_100': np.random.randint(1, 100, 200),
    'Purchases_Per_Year': np.random.randint(1, 50, 200)
}
df = pd.DataFrame(data)

print("Data Head:\n", df.head())

# ==========================================
# 2. EDA & PURCHASING BEHAVIOR ANALYSIS
# ==========================================
plt.figure(figsize=(15, 5))

# Plot 1: Age vs Spending Score
plt.subplot(1, 3, 1)
sns.scatterplot(x='Age', y='Spending_Score_1_to_100', data=df, color='blue')
plt.title('Age vs Spending Score')

# Plot 2: Annual Income vs Spending Score
plt.subplot(1, 3, 2)
sns.scatterplot(x='Annual_Income_k$', y='Spending_Score_1_to_100', data=df, color='green')
plt.title('Income vs Spending Score')

# Plot 3: Purchases per Year Distribution
plt.subplot(1, 3, 3)
sns.histplot(df['Purchases_Per_Year'], bins=20, kde=True, color='purple')
plt.title('Distribution of Purchases Per Year')

plt.tight_layout()
plt.show()

# ==========================================
# 3. CUSTOMER SEGMENTATION (K-Means Clustering)
# ==========================================
# Selecting features for segmentation: Age, Income, and Spending Score
features = df[['Age', 'Annual_Income_k$', 'Spending_Score_1_to_100']]

# Standardizing the data
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# Applying K-Means (Assuming 4 distinct customer groups)
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['Customer_Segment'] = kmeans.fit_predict(scaled_features)

# ==========================================
# 4. VISUAL REPORTS & IDENTIFYING VALUABLE GROUPS
# ==========================================
plt.figure(figsize=(10, 6))
sns.scatterplot(
    x='Annual_Income_k$', 
    y='Spending_Score_1_to_100', 
    hue='Customer_Segment', 
    palette='viridis', 
    data=df, 
    s=100
)
plt.title('Customer Segments based on Income and Spending Patterns')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend(title='Segment')
plt.show()

# Identifying the most valuable group
segment_analysis = df.groupby('Customer_Segment').agg({
    'Age': 'mean',
    'Annual_Income_k$': 'mean',
    'Spending_Score_1_to_100': 'mean',
    'Purchases_Per_Year': 'mean',
    'CustomerID': 'count'
}).rename(columns={'CustomerID': 'Total_Customers'}).reset_index()

print("\n--- Segment Analysis ---")
print(segment_analysis)

# Find the segment with the highest spending score and income
most_valuable_segment = segment_analysis.loc[segment_analysis['Spending_Score_1_to_100'].idxmax()]
print(f"\n[!] The Most Valuable Customer Group is Segment {int(most_valuable_segment['Customer_Segment'])}")

# ==========================================
# 5. BONUS: MARKETING STRATEGIES
# ==========================================
print("\n" + "="*50)
print(" BONUS: SUGGESTED MARKETING STRATEGIES ")
print("="*50)
print("""
1. High Income, High Spenders (The VIPs):
   - Strategy: Offer exclusive loyalty programs, early access to premium products, and personalized concierge services. Focus on retention.

2. High Income, Low Spenders (The Untapped Potential):
   - Strategy: Launch targeted campaigns highlighting product value, quality, and luxury. Use personalized email marketing to figure out their specific needs.

3. Low Income, High Spenders (The Brand Enthusiasts):
   - Strategy: Provide bundle discounts, EMI/Installment options, and referral bonuses. Keep them engaged with flash sales and gamified rewards.

4. Low Income, Low Spenders (The Bargain Hunters):
   - Strategy: Send clearance sale alerts and heavy discount coupons. Avoid spending high marketing budgets here; rely on organic or low-cost outreach.
""")