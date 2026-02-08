import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta
import re

class ExpenseAnalyzer:
    """ML-powered expense analysis"""
    
    def __init__(self):
        self.categories = ['Food', 'Transport', 'Shopping', 'Bills', 'Entertainment', 'Health', 'Other']
        
        # Keywords for simple categorization
        self.category_keywords = {
            'Food': ['lunch', 'dinner', 'breakfast', 'food', 'restaurant', 'cafe', 'coffee', 
                     'pizza', 'burger', 'meal', 'snack', 'grocery', 'swiggy', 'zomato'],
            'Transport': ['uber', 'ola', 'taxi', 'metro', 'bus', 'train', 'petrol', 'diesel', 
                         'fuel', 'parking', 'auto', 'rickshaw'],
            'Shopping': ['amazon', 'flipkart', 'clothes', 'shoes', 'shopping', 'mall', 
                        'store', 'purchase', 'buy', 'shirt', 'dress'],
            'Bills': ['electricity', 'water', 'internet', 'phone', 'mobile', 'recharge', 
                     'rent', 'emi', 'loan', 'insurance', 'bill'],
            'Entertainment': ['movie', 'netflix', 'prime', 'spotify', 'game', 'concert', 
                            'party', 'club', 'theater', 'cinema'],
            'Health': ['doctor', 'medicine', 'pharmacy', 'hospital', 'clinic', 'gym', 
                      'fitness', 'medical', 'health'],
        }
    
    def simple_categorize(self, description):
        """Simple keyword-based categorization"""
        description_lower = description.lower()
        
        for category, keywords in self.category_keywords.items():
            for keyword in keywords:
                if keyword in description_lower:
                    return category
        
        return 'Other'
    
    def predict_category(self, description, df):
        """
        Use K-Means clustering to predict category
        Falls back to keyword matching if not enough data
        """
        if len(df) < 10:
            return self.simple_categorize(description)
        
        try:
            # Prepare training data
            descriptions = df['description'].tolist() + [description]
            
            # TF-IDF Vectorization
            vectorizer = TfidfVectorizer(max_features=50, stop_words='english')
            X = vectorizer.fit_transform(descriptions)
            
            # K-Means Clustering
            n_clusters = min(5, len(df) // 3)  # Dynamic cluster count
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            clusters = kmeans.fit_predict(X)
            
            # Get cluster for new description (last item)
            new_cluster = clusters[-1]
            
            # Find most common category in same cluster from historical data
            df_copy = df.copy()
            df_copy['cluster'] = clusters[:-1]
            
            same_cluster = df_copy[df_copy['cluster'] == new_cluster]
            
            if len(same_cluster) > 0:
                predicted_category = same_cluster['category'].mode()[0]
                return predicted_category
            else:
                return self.simple_categorize(description)
                
        except Exception as e:
            # Fallback to keyword matching
            return self.simple_categorize(description)
    
    def detect_anomalies(self, df):
        """
        Detect unusual expenses using Z-score method
        Returns expenses that are >2 standard deviations from mean
        """
        if len(df) < 5:
            return pd.DataFrame()
        
        # Calculate per-category statistics
        anomalies = []
        
        for category in df['category'].unique():
            category_df = df[df['category'] == category].copy()
            
            if len(category_df) < 3:
                continue
            
            mean_amount = category_df['amount'].mean()
            std_amount = category_df['amount'].std()
            
            if std_amount == 0:
                continue
            
            # Calculate Z-scores
            category_df['z_score'] = (category_df['amount'] - mean_amount) / std_amount
            
            # Flag anomalies (|z| > 2)
            category_anomalies = category_df[abs(category_df['z_score']) > 2]
            
            if len(category_anomalies) > 0:
                anomalies.append(category_anomalies)
        
        if anomalies:
            return pd.concat(anomalies)
        else:
            return pd.DataFrame()
    
    def predict_spending(self, df):
        """
        Predict next month's spending using Linear Regression
        """
        if len(df) < 5:
            return df['amount'].mean() * 30  # Simple estimate
        
        try:
            # Convert dates and aggregate by day
            df_copy = df.copy()
            df_copy['date'] = pd.to_datetime(df_copy['date'])
            
            # Group by date
            daily_spending = df_copy.groupby('date')['amount'].sum().reset_index()
            daily_spending = daily_spending.sort_values('date')
            
            # Prepare features (day number)
            start_date = daily_spending['date'].min()
            daily_spending['day_num'] = (daily_spending['date'] - start_date).dt.days
            
            X = daily_spending[['day_num']].values
            y = daily_spending['amount'].values
            
            # Train Linear Regression model
            model = LinearRegression()
            model.fit(X, y)
            
            # Predict for next 30 days
            last_day = daily_spending['day_num'].max()
            future_days = np.array([[last_day + i] for i in range(1, 31)])
            predictions = model.predict(future_days)
            
            # Return sum of predictions for next month
            next_month_prediction = max(predictions.sum(), 0)  # Ensure non-negative
            
            return round(next_month_prediction, 2)
            
        except Exception as e:
            # Fallback: average daily spending * 30
            avg_daily = df['amount'].sum() / max(len(df['date'].unique()), 1)
            return round(avg_daily * 30, 2)
    
    def get_spending_insights(self, df):
        """
        Generate insights about spending patterns
        """
        if len(df) == 0:
            return {}
        
        insights = {}
        
        # Top category
        category_totals = df.groupby('category')['amount'].sum()
        insights['top_category'] = category_totals.idxmax()
        insights['top_category_amount'] = category_totals.max()
        insights['top_category_percentage'] = (category_totals.max() / df['amount'].sum() * 100)
        
        # Average transaction
        insights['avg_transaction'] = df['amount'].mean()
        
        # Most expensive transaction
        max_idx = df['amount'].idxmax()
        insights['max_expense'] = df.loc[max_idx, 'amount']
        insights['max_expense_desc'] = df.loc[max_idx, 'description']
        
        # Spending frequency
        insights['total_transactions'] = len(df)
        
        return insights
    