# Installation requirements:
# pip install google-generativeai openai anthropic requests streamlit pandas plotly scikit-learn

import streamlit as st
import sqlite3
import pandas as pd
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from ml_models import ExpenseAnalyzer
import re
import json

# ============================================
# LLM HANDLER CLASS (Proper RAG Implementation)
# ============================================

class ExpenseLLMHandler:
    """Proper LLM integration using RAG pattern"""
    
    def __init__(self, api_key, provider="gemini"):
        self.api_key = api_key
        self.provider = provider.lower()
        self.client = self._initialize_client()
    
    def _initialize_client(self):
        try:
            if "gemini" in self.provider:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                return genai.GenerativeModel('gemini-pro')
            elif "openai" in self.provider or "gpt" in self.provider:
                import openai
                return openai.OpenAI(api_key=self.api_key)
            elif "claude" in self.provider or "anthropic" in self.provider:
                from anthropic import Anthropic
                return Anthropic(api_key=self.api_key)
            return None
        except Exception as e:
            raise Exception(f"Failed to initialize {self.provider}: {str(e)}")
    
    def prepare_context(self, df, question):
        if len(df) == 0:
            return {"has_data": False}
        
        total = df['amount'].sum()
        today = datetime.now().strftime("%Y-%m-%d")
        week_ago = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
        month_ago = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        
        week_data = df[df['date'] >= week_ago]
        month_data = df[df['date'] >= month_ago]
        
        cat_breakdown = df.groupby('category')['amount'].agg(['sum', 'mean', 'count']).round(2)
        cat_breakdown = cat_breakdown.sort_values('sum', ascending=False)
        
        context = {
            "has_data": True,
            "total": float(total),
            "count": int(len(df)),
            "avg": float(df['amount'].mean()),
            "week_total": float(week_data['amount'].sum()),
            "month_total": float(month_data['amount'].sum()),
            "categories": cat_breakdown.to_dict('index'),
            "recent": df.head(5)[['date', 'amount', 'description', 'category']].to_dict('records'),
            "biggest": df.loc[df['amount'].idxmax()].to_dict(),
        }
        return context
    
    def build_prompt(self, context, question):
        if not context.get("has_data"):
            return "The user has no expenses yet. Encourage them to start tracking."
        
        c = context
        prompt = f"""You are a personal finance assistant. Answer based on this expense data:

SUMMARY:
- Total: ₹{c['total']:,.2f} ({c['count']} transactions, avg ₹{c['avg']:.2f})
- This week: ₹{c['week_total']:.2f}
- This month: ₹{c['month_total']:.2f}

CATEGORIES:
"""
        for cat, data in list(c['categories'].items())[:5]:
            prompt += f"- {cat}: ₹{data['sum']:,.2f} ({int(data['count'])} transactions)\n"
        
        prompt += f"\nRECENT EXPENSES:\n"
        for exp in c['recent']:
            prompt += f"- {exp['date']}: ₹{exp['amount']:.2f} - {exp['description']} ({exp['category']})\n"
        
        prompt += f"\nBIGGEST: ₹{c['biggest']['amount']:.2f} - {c['biggest']['description']}\n"
        prompt += f"\nQUESTION: {question}\n\n"
        prompt += "Answer conversationally with specific numbers. Use emojis. Be concise (3-4 sentences)."
        
        return prompt
    
    def get_response(self, df, question):
        context = self.prepare_context(df, question)
        prompt = self.build_prompt(context, question)
        
        try:
            if "gemini" in self.provider:
                response = self.client.generate_content(prompt)
                return response.text.strip()
            
            elif "groq" in self.provider:
                import requests
                response = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json"
                    },
                    json={
                        "model": "llama-3.1-70b-versatile",
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 500
                    },
                    timeout=30
                )
                return response.json()['choices'][0]['message']['content'].strip()
            
            elif "openai" in self.provider:
                response = self.client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=500
                )
                return response.choices[0].message.content.strip()
            
            elif "claude" in self.provider:
                message = self.client.messages.create(
                    model="claude-3-5-sonnet-20241022",
                    max_tokens=500,
                    messages=[{"role": "user", "content": prompt}]
                )
                return message.content[0].text.strip()
        
        except Exception as e:
            raise Exception(f"LLM Error: {str(e)}")

# ============================================
# STREAMLIT APP
# ============================================

st.set_page_config(page_title="AI Expense Tracker", page_icon="💰", layout="wide")

# Session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'llm_enabled' not in st.session_state:
    st.session_state.llm_enabled = False

# Database functions
def init_db():
    conn = sqlite3.connect('expenses.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS expenses
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  amount REAL, description TEXT, category TEXT,
                  date TEXT, timestamp TEXT)''')
    conn.commit()
    conn.close()

def add_expense(amount, description, category, date):
    conn = sqlite3.connect('expenses.db')
    c = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("INSERT INTO expenses VALUES (NULL, ?, ?, ?, ?, ?)",
              (amount, description, category, date, timestamp))
    conn.commit()
    conn.close()

def get_expenses(start=None, end=None, cat=None):
    conn = sqlite3.connect('expenses.db')
    query = "SELECT * FROM expenses WHERE 1=1"
    params = []
    if start:
        query += " AND date >= ?"
        params.append(start)
    if end:
        query += " AND date <= ?"
        params.append(end)
    if cat and cat != 'All':
        query += " AND category = ?"
        params.append(cat)
    query += " ORDER BY date DESC, timestamp DESC"
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    return df

def delete_expense(id):
    conn = sqlite3.connect('expenses.db')
    conn.execute("DELETE FROM expenses WHERE id = ?", (id,))
    conn.commit()
    conn.close()

# Parsing
def parse_expense_input(text):
    patterns = [
        r'spent?\s+(\d+(?:\.\d+)?)\s+(?:on|for|rupees?)?\s*(.+)',
        r'(\d+(?:\.\d+)?)\s+(?:for|on|rupees?)?\s*(.+)',
        r'paid\s+(\d+(?:\.\d+)?)\s+(?:for|on)?\s*(.+)',
    ]
    text = text.lower().strip()
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return float(match.group(1)), match.group(2).strip()
    return None, None

def is_expense_entry(text):
    keywords = ['spent', 'paid', 'bought', 'purchased']
    text_lower = text.lower()
    has_amount = bool(re.search(r'\d+', text_lower))
    has_keyword = any(w in text_lower for w in keywords)
    return has_amount and has_keyword

# Smart response (fallback)
def smart_response(question, df):
    if len(df) == 0:
        return "📭 No expenses yet! Add one like: 'spent 500 on lunch'"
    
    q = question.lower()
    total = df['amount'].sum()
    
    # Time-based
    if 'week' in q:
        week_df = df[df['date'] >= (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")]
        return f"📊 This week: **₹{week_df['amount'].sum():.2f}** ({len(week_df)} transactions)"
    
    if 'month' in q:
        month_df = df[df['date'] >= (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")]
        return f"📈 This month: **₹{month_df['amount'].sum():.2f}** ({len(month_df)} transactions)"
    
    # Category
    for cat in ['food', 'transport', 'shopping', 'bills']:
        if cat in q:
            cat_df = df[df['category'] == cat.capitalize()]
            if len(cat_df) > 0:
                return f"🍔 {cat.capitalize()}: **₹{cat_df['amount'].sum():.2f}** ({len(cat_df)} transactions)"
    
    # Total
    if 'total' in q or 'how much' in q:
        return f"💵 Total: **₹{total:.2f}** ({len(df)} transactions, avg ₹{df['amount'].mean():.2f})"
    
    # Biggest
    if 'biggest' in q or 'most' in q:
        big = df.loc[df['amount'].idxmax()]
        return f"💸 Biggest: **₹{big['amount']:.2f}** - {big['description']} ({big['category']})"
    
    return f"💡 I can tell you about spending by week, month, category, or show totals and biggest expenses!"

# LLM response
def llm_response(question, df, api_key, provider):
    try:
        handler = ExpenseLLMHandler(api_key, provider)
        return handler.get_response(df, question)
    except Exception as e:
        return f"⚠️ {str(e)}\n\nFallback:\n\n" + smart_response(question, df)

# Initialize
init_db()
analyzer = ExpenseAnalyzer()

# Sidebar
st.sidebar.title("💰 AI Expense Tracker")

with st.sidebar.expander("⚙️ AI Settings"):
    provider = st.radio("Provider:", [
        "Smart Bot (No API)",
        "Google Gemini (FREE)",
        "Groq (FREE)",
        "Claude (Anthropic)",
        "GPT (OpenAI)"
    ])
    
    if provider != "Smart Bot (No API)":
        if "FREE" in provider:
            st.success("✅ Free!")
        api_key = st.text_input("API Key:", type="password")
        if api_key:
            st.session_state.llm_enabled = True
            st.session_state.api_key = api_key
            st.session_state.provider = provider
        else:
            st.session_state.llm_enabled = False
    else:
        st.session_state.llm_enabled = False

menu = st.sidebar.radio("Navigate", ["💬 Chat", "📊 Dashboard", "📜 History", "📈 Insights"])

st.sidebar.markdown("---")
df_all = get_expenses()
if len(df_all) > 0:
    st.sidebar.metric("Total", f"₹{df_all['amount'].sum():,.2f}")
    st.sidebar.metric("Count", len(df_all))

# CHAT
if menu == "💬 Chat":
    st.title("💬 Chat Assistant")
    
    if st.session_state.llm_enabled:
        st.success(f"🤖 {st.session_state.provider}")
    else:
        st.info("🤖 Smart Bot Active")
    
    st.markdown("---")
    
    # Display chat
    for chat in st.session_state.chat_history[-10:]:
        if chat['role'] == 'user':
            st.markdown(f"**You:** {chat['msg']}")
        else:
            st.markdown(f"**Bot:** {chat['msg']}")
    
    if len(st.session_state.chat_history) > 0:
        st.markdown("---")
    
    # Input
    col1, col2 = st.columns([5, 1])
    user_input = col1.text_input("Message:", placeholder="Ask anything or add expense", label_visibility="collapsed", key="chat_in")
    send = col2.button("Send", type="primary", use_container_width=True)
    
    if send and user_input:
        st.session_state.chat_history.append({'role': 'user', 'msg': user_input})
        df = get_expenses()
        
        if is_expense_entry(user_input):
            amount, desc = parse_expense_input(user_input)
            if amount and desc:
                cat = analyzer.simple_categorize(desc) if len(df) == 0 else analyzer.predict_category(desc, df)
                add_expense(amount, desc, cat, datetime.now().strftime("%Y-%m-%d"))
                bot_msg = f"✅ Added ₹{amount:.2f} - {desc} ({cat})"
            else:
                bot_msg = "❌ Couldn't parse. Try: 'spent 500 on lunch'"
        else:
            if st.session_state.llm_enabled:
                bot_msg = llm_response(user_input, df, st.session_state.api_key, st.session_state.provider)
            else:
                bot_msg = smart_response(user_input, df)
        
        st.session_state.chat_history.append({'role': 'bot', 'msg': bot_msg})
        st.rerun()
    
    # Quick buttons
    st.markdown("---")
    st.markdown("**Quick Ask:**")
    cols = st.columns(4)
    questions = [
        "How much this week?",
        "Show food expenses",
        "Budget advice",
        "Biggest expense?"
    ]
    
    for col, q in zip(cols, questions):
        if col.button(q, key=f"qb_{q}"):
            st.session_state.chat_history.append({'role': 'user', 'msg': q})
            df = get_expenses()
            if st.session_state.llm_enabled:
                resp = llm_response(q, df, st.session_state.api_key, st.session_state.provider)
            else:
                resp = smart_response(q, df)
            st.session_state.chat_history.append({'role': 'bot', 'msg': resp})
            st.rerun()

# DASHBOARD
elif menu == "📊 Dashboard":
    st.title("📊 Dashboard")
    df = get_expenses()
    
    if len(df) == 0:
        st.warning("No expenses!")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total", f"₹{df['amount'].sum():,.2f}")
        c2.metric("Avg", f"₹{df['amount'].mean():.2f}")
        c3.metric("Count", len(df))
        c4.metric("Top", df.groupby('category')['amount'].sum().idxmax())
        
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("By Category")
            fig = px.pie(df.groupby('category')['amount'].sum().reset_index(),
                        values='amount', names='category')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Daily Trend")
            fig = px.line(df.groupby('date')['amount'].sum().reset_index(),
                         x='date', y='amount', markers=True)
            st.plotly_chart(fig, use_container_width=True)

# HISTORY
elif menu == "📜 History":
    st.title("📜 Expense History")
    
    col1, col2 = st.columns(2)
    filter_type = col1.selectbox("Period:", ["All", "Today", "Week", "Month", "Custom"])
    cats = ["All"] + sorted(get_expenses()['category'].unique().tolist()) if len(get_expenses()) > 0 else ["All"]
    filter_cat = col2.selectbox("Category:", cats)
    
    start, end = None, None
    if filter_type == "Today":
        start = end = datetime.now().strftime("%Y-%m-%d")
    elif filter_type == "Week":
        start = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
    elif filter_type == "Month":
        start = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
    
    df = get_expenses(start, end, filter_cat if filter_cat != "All" else None)
    
    if len(df) == 0:
        st.info("No expenses found")
    else:
        st.metric("Total", f"₹{df['amount'].sum():,.2f}")
        
        for _, row in df.iterrows():
            cols = st.columns([2, 3, 2, 2, 1])
            cols[0].write(f"**₹{row['amount']:.2f}**")
            cols[1].write(row['description'])
            cols[2].write(row['category'])
            cols[3].write(row['date'])
            if cols[4].button("🗑️", key=f"del_{row['id']}"):
                delete_expense(row['id'])
                st.rerun()
            st.markdown("---")

# INSIGHTS
elif menu == "📈 Insights":
    st.title("📈 Insights")
    df = get_expenses()
    
    if len(df) < 5:
        st.warning("Need 5+ expenses for insights")
    else:
        st.subheader("🚨 Anomalies")
        anomalies = analyzer.detect_anomalies(df)
        if len(anomalies) > 0:
            for _, row in anomalies.iterrows():
                st.error(f"⚠️ ₹{row['amount']:.2f} - {row['description']}")
        else:
            st.success("✅ No anomalies")
        
        st.subheader("🔮 Prediction")
        try:
            pred = analyzer.predict_spending(df)
            st.metric("Next Month", f"₹{pred:,.2f}")
        except:
            st.info("Need more data")