# Reddit Sentiment Analyzer Dashboard

An interactive Python dashboard that fetches Reddit posts, analyzes their sentiment, and visualizes trends. Built with **Streamlit**, **TextBlob**, **VADER**, and **Matplotlib**.

---

## Features
- Fetches posts from a specified subreddit
- Analyzes sentiment and subjectivity of posts
- Calculates average sentiment and subjectivity
- Visualizations:
    - Sentiment distribution histogram
    - Sentiment over time line plot
    - Frequency of keywords bar chart
    - Frequency of user-specified keyword over time line plot
- Exports processed data to CSV

---

## User Inputs
- **Subreddit**: subreddit to analyze
- **Number of posts**: number of posts to fetch
- **Keyword (optional)**: keyword to track within subreddit

---

## Dashboard Insights
- Identify popular topics in a community
- Understand sentiment surrounding certain topics
- Track trends for sentiment and keywords over time
- Export data for further analysis

---

## Installation & Usage
1. Install dependencies:  
   ```bash
   pip install -r requirements.txt
2. Run the main analysis script
   python reddit_sentiment.py
3. Launch the dashboard: 
   streamlit run analyzer_app.py

---

## Outcome
- Collected and cleaned 50k+ Reddit posts, handling API rate limits, missing data, and noisy text
- Built an interactive dashboard to visualize sentiment and keyword trends
- Demonstrated practical experience with data collection, NLP, and visualization
