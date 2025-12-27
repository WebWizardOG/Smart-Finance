# finance_tracker.py - Complete project
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table
from reportlab.lib.styles import getSampleStyleSheet
import os
import warnings
warnings.filterwarnings('ignore')

class FinanceTracker:
    def __init__(self):
        self.expenses = pd.DataFrame()
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.label_encoders = {}
        
    def load_data(self, csv_file='expenses.csv'):
        """Load or create sample expense data"""
        if os.path.exists(csv_file):
            self.expenses = pd.read_csv(csv_file)
        else:
            # Generate realistic sample data
            np.random.seed(42)
            dates = pd.date_range('2025-01-01', periods=200, freq='D')
            categories = np.random.choice(['Food', 'Transport', 'Entertainment', 'Bills', 'Shopping'], 200)
            amounts = np.random.lognormal(3, 1, 200).round(2)
            self.expenses = pd.DataFrame({
                'date': dates,
                'category': categories,
                'amount': amounts,
                'description': [f'Transaction {i}' for i in range(200)]
            })
            self.expenses.to_csv(csv_file, index=False)
        print(f"Loaded {len(self.expenses)} transactions [web:1]")
    
    def preprocess_data(self):
        """Clean and engineer features for ML"""
        self.expenses['date'] = pd.to_datetime(self.expenses['date'])
        self.expenses['month'] = self.expenses['date'].dt.month
        self.expenses['day_of_week'] = self.expenses['date'].dt.dayofweek
        self.expenses['amount_log'] = np.log1p(self.expenses['amount'])
        
        # Encode categories
        le = LabelEncoder()
        self.expenses['category_encoded'] = le.fit_transform(self.expenses['category'])
        self.label_encoders['category'] = le
        
        print("Data preprocessing complete [web:1]")
    
    def train_predictor(self):
        """Train ML model to predict future expenses"""
        features = ['month', 'day_of_week', 'category_encoded']
        X = self.expenses[features]
        y = self.expenses['amount_log']
        
        self.model.fit(X, y)
        self.expenses['predicted_amount'] = np.expm1(self.model.predict(X))
        
        # Predict next 30 days
        future_dates = pd.date_range(self.expenses['date'].max() + timedelta(days=1), 
                                   periods=30, freq='D')
        future_df = pd.DataFrame({
            'date': future_dates,
            'month': future_dates.month,
            'day_of_week': future_dates.dayofweek,
            'category_encoded': np.random.choice(self.expenses['category_encoded'], 30)
        })
        future_df['predicted_amount'] = np.expm1(self.model.predict(future_df[features]))
        self.future_predictions = future_df
        print("ML predictor trained [web:1]")
    
    def create_dashboard(self):
        """Generate interactive Plotly dashboard"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Monthly Spending', 'Category Breakdown', 
                          'Daily Trend', 'Budget Prediction'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Monthly spending
        monthly = self.expenses.groupby('month')['amount'].sum()
        fig.add_trace(go.Bar(x=monthly.index, y=monthly.values, name='Monthly'), row=1, col=1)
        
        # Category breakdown
        cat_spend = self.expenses.groupby('category')['amount'].sum()
        fig.add_trace(go.Pie(labels=cat_spend.index, values=cat_spend.values, name='Categories'), 
                     row=1, col=2)
        
        # Daily trend
        daily_avg = self.expenses.groupby('date')['amount'].sum()
        fig.add_trace(go.Scatter(x=daily_avg.index, y=daily_avg.values, name='Daily'), row=2, col=1)
        
        # Future prediction
        pred_monthly = self.future_predictions.groupby(self.future_predictions['date'].dt.month)['predicted_amount'].sum()
        fig.add_trace(go.Scatter(x=list(pred_monthly.index), y=pred_monthly.values, 
                               name='Predicted', line=dict(color='red', dash='dash')), row=2, col=2)
        
        fig.update_layout(height=800, title_text="Smart Finance Dashboard")
        fig.write_html("finance_dashboard.html")
        print("Dashboard saved as finance_dashboard.html [web:1]")
    
    def generate_report(self):
        """Create professional PDF report"""
        doc = SimpleDocTemplate("finance_report.pdf", pagesize=letter)
        styles = getSampleStyleSheet()
        story = []
        
        total_spent = self.expenses['amount'].sum()
        avg_daily = self.expenses['amount'].mean()
        
        story.append(Paragraph("Finance Summary Report", styles['Title']))
        story.append(Spacer(1, 12))
        story.append(Paragraph(f"Total Spent: ₹{total_spent:,.2f}", styles['Normal']))
        story.append(Paragraph(f"Avg Daily Spend: ₹{avg_daily:.2f}", styles['Normal']))
        
        doc.build(story)
        print("PDF report generated: finance_report.pdf [web:1]")
    
    def run_full_analysis(self):
        """Execute complete pipeline"""
        print("🚀 Starting Smart Finance Analysis...")
        self.load_data()
        self.preprocess_data()
        self.train_predictor()
        self.create_dashboard()
        self.generate_report()
        print("✅ Analysis complete! Check dashboard.html and report.pdf")

# RUN PROJECT
if __name__ == "__main__":
    tracker = FinanceTracker()
    tracker.run_full_analysis()
