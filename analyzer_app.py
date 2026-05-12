import streamlit as st
from reddit_sentiment import RedditAnalyzer 
from datetime import datetime

st.title("reddit sentiment analyzer")

st.write("choose analysis parameters below:")

subreddit = st.text_input("subreddit", "ex: technology")
limit = st.slider("number of posts to analyze", 10, 100, 50)
keyword = st.text_input("keyword to track (optional)")

st.divider()

if st.button("analyze:"):
    analyzer = RedditAnalyzer(subreddit, limit)
    analyzer.fetch_posts()
    analyzer.analyze_all()
    if keyword:
        analyzer.filter_by_keyword(keyword)

    col1, col2, col3 = st.columns(3)
    col1.metric("average sentiment: ", round(analyzer.average_sentiment(), 3))
    col2.metric("average subjectivity: ", round(analyzer.average_subjectivity(), 3))
    col3.metric("posts analyzed: ", len(analyzer.posts))

    st.subheader("sentiment distribution")
    st.pyplot(analyzer.display_sentiment_histogram())

    st.subheader("sentiment over time")
    st.pyplot(analyzer.display_sentiment_over_time())

    st.subheader("keyword frequency")
    st.pyplot(analyzer.display_keyword_frequencies())

    if keyword:
        st.subheader(f"frequency of {keyword} over time")
        st.pyplot(analyzer.display_keyword_frequency_over_time(keyword))

    csv_data = analyzer.csv_export_data()
    st.download_button(
        label="download csv",
        data=csv_data,
        file_name=f"{subreddit}_reddit_output_{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}.csv",
        mime="text/csv"
    )
