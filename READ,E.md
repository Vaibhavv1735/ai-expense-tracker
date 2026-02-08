# 🤖 AI Expense Tracker - Smart Personal Finance Assistant

An intelligent expense tracking chatbot powered by multiple LLM APIs and machine learning, featuring natural language processing for conversational expense management and personalized financial insights.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## ✨ Features

### 💬 Conversational AI Assistant
- **Natural Language Expense Entry**: Add expenses by simply saying "spent 500 on lunch"
- **Intelligent Question Answering**: Ask anything about your spending in plain English
- **Multi-LLM Support**: Integrated with Google Gemini, OpenAI GPT, Anthropic Claude, and Groq
- **RAG Architecture**: Retrieval-Augmented Generation for personalized, context-aware responses

### 📊 Advanced Analytics
- **Real-time Dashboard**: Interactive visualizations with Plotly
- **Category Breakdown**: Automatic expense categorization using ML
- **Spending Trends**: Daily, weekly, monthly, and yearly analysis
- **Anomaly Detection**: AI-powered unusual spending alerts

### 📜 Complete Expense Management
- **Full History View**: Browse all expenses with advanced filtering
- **Date Range Filters**: Today, This Week, This Month, Custom Range
- **Category Filters**: Filter by expense categories
- **Edit & Delete**: Manage expenses with inline editing
- **CSV Export**: Download your expense data

### 🤖 AI-Powered Insights
- **Spending Predictions**: ML-based forecasting using Scikit-learn
- **Budget Recommendations**: Personalized financial advice
- **Pattern Recognition**: Identify spending habits and trends
- **Smart Categorization**: Automatic category prediction with TF-IDF

## 🏗️ Architecture

### RAG (Retrieval-Augmented Generation) Pipeline
```
User Query → Data Retrieval → Context Augmentation → LLM Generation → Response
```

1. **Retrieval**: Fetch relevant expense data from SQLite database
2. **Augmentation**: Prepare comprehensive context with spending patterns, categories, trends
3. **Generation**: LLM generates personalized response based on augmented context

### Tech Stack
- **Frontend**: Streamlit (Python)
- **Backend**: Python 3.8+
- **Database**: SQLite
- **ML/AI**: Scikit-learn, Multiple LLM APIs
- **Visualization**: Plotly
- **NLP**: TF-IDF Vectorization

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/ai-expense-tracker.git
cd ai-expense-tracker
```

2. **Create virtual environment** (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Run the application**
```bash
streamlit run app.py
```

5. **Access the app**
Open your browser and go to `http://localhost:8501`

## 🔑 API Configuration

The app supports multiple LLM providers. Choose one and get a FREE API key:

### Option 1: Google Gemini (Recommended - 100% Free)
1. Visit [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Create API key
3. Enter in app sidebar

### Option 2: Groq (Free)
1. Visit [Groq Console](https://console.groq.com/keys)
2. Sign up and create API key
3. Enter in app sidebar

### Option 3: OpenAI (Paid)
1. Visit [OpenAI Platform](https://platform.openai.com)
2. Add payment method and create API key
3. Enter in app sidebar

### Option 4: Anthropic Claude (Paid)
1. Visit [Anthropic Console](https://console.anthropic.com)
2. Add payment method and create API key
3. Enter in app sidebar

> **Note**: The app works perfectly without any API (uses intelligent rule-based responses)

## 📖 Usage

### Adding Expenses

**Natural Language** (in chat):
```
"spent 500 on lunch"
"paid 200 for uber"
"bought groceries for 1500"
```

**Quick Add Form**:
Use the expandable form in the chat interface

### Asking Questions

Ask anything about your expenses:
```
"How much did I spend this week?"
"What's my biggest expense this month?"
"Show me all food expenses"
"Give me budget advice"
"Compare my weekly vs monthly spending"
"When was my last shopping expense?"
```

### Viewing History
- Navigate to "📜 History" tab
- Filter by date range or category
- Edit or delete expenses
- Export to CSV

### Getting Insights
- Navigate to "📈 Insights" tab
- View anomaly detection
- See spending predictions
- Get personalized recommendations

## 🎯 Key Features Explained

### RAG (Retrieval-Augmented Generation)
Instead of training a custom LLM (costly and time-consuming), this app uses RAG:
- Retrieves your actual expense data
- Augments the LLM prompt with relevant context
- Generates personalized responses based on YOUR data

### Multi-LLM Integration
Supports 4+ LLM providers with intelligent fallback:
- If API fails, falls back to smart rule-based responses
- Choose based on your preference (free vs paid)
- Easy to add new providers

### Machine Learning
- **TF-IDF Vectorization**: For expense categorization
- **Linear Regression**: For spending predictions
- **Z-Score Analysis**: For anomaly detection
- **Cosine Similarity**: For pattern matching

## 📁 Project Structure
```
ai-expense-tracker/
├── app.py                 # Main Streamlit application
├── ml_models.py          # ML models (ExpenseAnalyzer class)
├── requirements.txt      # Python dependencies
├── README.md            # This file
├── .gitignore           # Git ignore rules
└── expenses.db          # SQLite database (created automatically)
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Author

**Your Name**
- GitHub: [@Vaibhav1735](https://github.com/Vaibhav1735)
- Email: vaibhavv1735@gmail.com

## 🙏 Acknowledgments

- Google Gemini API for free LLM access
- Streamlit for the amazing web framework
- Scikit-learn for ML capabilities
- Plotly for beautiful visualizations

## 📸 Screenshots

### Chat Interface
![Chat Interface](screenshots/chat.png)

### Dashboard
![Dashboard](screenshots/dashboard.png)

### Expense History
![History](screenshots/history.png)

---

⭐ **Star this repo if you find it helpful!**