import requests
from textblob import TextBlob
import string
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime, timezone
import unicodedata
import csv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import io

analyzer = SentimentIntensityAnalyzer()

def get_posts(subreddit, limit=20):
    url = f"https://www.reddit.com/r/{subreddit}/hot.json?limit={limit}"
    
    # Reddit requires a real User-Agent or it blocks you
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"
    }

    response = requests.get(url, headers=headers)

    # Print it if there is an error
    if response.status_code != 200:
        print("ERROR:", response.status_code, response.text)
        return []

    json_data = response.json()

    # Navigate to the posts safely
    try:
        posts = json_data["data"]["children"]
        #print(posts)
    except KeyError:
        print("Unexpected JSON structure:")
        print(json_data)
        return []

    return posts

class RedditPost:
    def __init__(self, title, content, score, url, timestamp):
        self.title = title
        self.content = content
        self.score = score
        self.url = url
        self.timestamp = timestamp
        self.polarity = None
        self.subjectivity = None
    
    def analyze_sentiment(self):
        text = self.title + " " + self.content
        blob = TextBlob(text)
        vs = analyzer.polarity_scores(text)
        self.polarity = vs['compound']
        self.subjectivity = blob.sentiment.subjectivity
    
    def display(self):
        print(f"title: {self.title} \ncontent: {self.content} \nscore: {self.score} \ntimestamp: {self.timestamp} \npolarity: {self.polarity} \nsubjectivity: {self.subjectivity}")
        
    def summarize(self):
        if self.content == "":
            return "empty post"
        text = TextBlob(self.content)
        return text.sentences[0]
    
    def is_not_stopword(self, word):
        return word.lower() not in ["is", "and", "the", "for", "a", ",", "'", "to", "of", "in", "an", "with", "by", "as"] and word.lower() not in string.punctuation
    
    def cleaned_word_list(self):
        text = TextBlob(self.title + " " + self.content)
        words = text.words
        cleaned_words = []
        for word in words:
            cleaned = ''.join(
                ch for ch in word 
                if not unicodedata.category(ch).startswith('P')
            ).lower()
            if cleaned.strip() == "":
                continue
            cleaned_words.append(cleaned)
        filtered = filter(self.is_not_stopword, cleaned_words)
        return list(filtered)


    def extract_keywords(self):
        words = self.cleaned_word_list()
        keywords = {}
        for word in words:
            if word in keywords:
                keywords[word] += 1
            else:
                keywords[word] = 1
        keywords = sorted(keywords, key=lambda word:keywords[word], reverse=True)
        return keywords[:2]
    
    def word_frequency(self, keyword):
        words = self.cleaned_word_list()
        keywords = {}
        for word in words:
            if word in keywords:
                keywords[word] += 1
            else:
                keywords[word] = 1
        return keywords[word.lower()]
    
    def contains_keyword(self, keyword):
        text = (self.title + " " + self.content).lower()
        return keyword.lower() in text

class RedditAnalyzer:
    def __init__(self, subreddit, limit):
        self.subreddit = subreddit
        self.limit = limit
        self.posts = []

    def fetch_posts(self):
        temp_posts = get_posts(self.subreddit, self.limit)
        for p in temp_posts:
          self.posts.append(RedditPost(
              title=p["data"]["title"],
              content=p["data"]["selftext"],
              score=p["data"]["score"],
              url=p["data"]["url"],
              timestamp=datetime.fromtimestamp(p["data"]["created_utc"], timezone.utc)
              ))

    def analyze_all(self):
        for p in self.posts:
            p.analyze_sentiment()
        
    def filter_by_keyword(self, keyword):
        matching_posts = []
        for p in self.posts:
            if p.contains_keyword(keyword):
                matching_posts.append(p)
        self.posts = matching_posts

    def top_posts(self, n):
        top_scores = sorted(self.posts, key=lambda post:post.score, reverse=True)
        return top_scores[:n]

    def average_sentiment(self):
        total_sentiment = 0
        total_posts = 0
        for p in self.posts:
            if p.polarity != None:
                total_sentiment += p.polarity
                total_posts += 1
        if total_posts != 0:
            return total_sentiment/total_posts
        else:
            return -100000

    def average_subjectivity(self):
        total_subjectivity = 0
        total_posts = 0
        for p in self.posts:
            if p.subjectivity != None:
                total_subjectivity += p.subjectivity
                total_posts += 1
        if total_posts != 0:
            return total_subjectivity/total_posts
        else:
            return -100000
    
    def keyword_frequency(self):
        keywords = {}
        for p in self.posts:
            for word in p.extract_keywords():
                if word.lower() in list(map(str.lower, keywords)):
                    keywords[word] += p.word_frequency(word)
                else:
                    keywords[word] = p.word_frequency(word)
        #for word, frequency in keywords.items():
            #print(f"the frequency of {word} is {frequency}\n")
        return keywords

    def keyword_sentiment(self, word):
        total_sentiment = 0
        total_posts = 0
        for p in self.posts:
            if p.contains_keyword(word):
                total_sentiment += p.polarity
                total_posts += 1
        return total_sentiment/total_posts
    
    def display_polarity(self):
        fig, ax = plt.subplots()
        count = 0
        post_number = []
        polarities = []
        for p in self.posts:
            post_number.append(count)
            count += 1
            polarities.append(p.polarity)
        ax.scatter(post_number, polarities)
        ax.set_ylabel("polarities")
        ax.set_title("sentiment")
        return fig

    def display_keyword_frequencies(self):
        fig2, ax2 = plt.subplots()
        keyword_freq = self.keyword_frequency()
        keywords = list(keyword_freq.keys())
        frequencies = list(keyword_freq.values())
        ax2.bar(keywords, frequencies)
        plt.xticks(rotation=90)
        ax2.set_title("keyword frequencies")
        return fig2
    
    def display_sentiment_over_time(self):
        fig3, ax3 = plt.subplots()
        times = []
        sentiments = []
        self.posts.sort(key=lambda p: p.timestamp)
        for p in self.posts:
            times.append(p.timestamp)
            sentiments.append(p.polarity)
        ax3.plot(times, sentiments)
        ax3.set_xlabel("date")
        ax3.set_ylabel("sentiment")
        plt.xticks(rotation=90)
        return fig3

    def display_keyword_frequency_over_time(self, keyword):
        fig4, ax4 = plt.subplots()
        times = []
        frequency = []
        count = 0
        self.posts.sort(key=lambda p: p.timestamp)
        for p in self.posts:
            count += p.word_frequency(keyword)
            times.append(p.timestamp)
            frequency.append(count)
        ax4.plot(times, frequency)
        ax4.set_xlabel("date")
        ax4.set_ylabel("frequency")
        ax4.set_title(f"frequency of {keyword} over time")
        return fig4

    def display_sentiment_histogram(self):
        fig5, ax5 = plt.subplots()
        polarities = [p.polarity for p in self.posts]
        ax5.hist(polarities, bins = 10, edgecolor = "black")
        ax5.set_title("sentiment")
        return fig5

    def display_all(self, keyword=None):
        figs, axs = plt.subplots(2, 3, figsize=(12, 8))

        #display polarity scatterplot
        count = 0
        post_number = []
        polarities = []
        for p in self.posts:
            post_number.append(count)
            count += 1
            polarities.append(p.polarity)
        axs[0,0].scatter(post_number, polarities)
        axs[0,0].set_title("polarities")

        #display keyword frequencies
        keyword_freq = self.keyword_frequency()
        keywords = list(keyword_freq.keys())
        frequencies = list(keyword_freq.values())
        axs[1,0].bar(keywords, frequencies)
        axs[1,0].tick_params(axis='x', rotation=90)
        axs[1,0].set_title("keyword frequencies")

        #display sentiment over time
        self.posts.sort(key=lambda p: p.timestamp)
        times = [p.timestamp for p in self.posts]
        sentiments = [p.polarity for p in self.posts]
        axs[0,1].plot(times, sentiments)
        axs[0,1].set_title("sentiment over time")
        axs[0,1].tick_params(axis='x', rotation=90)

        #display keyword frequency over time
        if keyword:
            times = []
            frequency = []
            count = 0
            self.posts.sort(key=lambda p: p.timestamp)
            for p in self.posts:
                count += p.word_frequency(keyword)
                times.append(p.timestamp)
                frequency.append(count)
            axs[1,1].plot(times, frequency)
            axs[1,1].set_title("keyword frequency over time")
            axs[1,1].tick_params(axis="x", rotation=90)
        else:
            axs[1,1].axis("off")
            axs[1,1].set_title("no keyword provided")

        #display sentiment histogram
        polarities = [p.polarity for p in self.posts]
        axs[0,2].hist(polarities, bins = 10, edgecolor = "black")
        axs[0,2].set_title("sentiment histogram")
        axs[0,2].set_xlabel("polarity")

        plt.tight_layout()
        plt.show()
    
    def csv_export(self, subreddit):
        filename = f"{subreddit}_reddit_output_{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}.csv"
        with open(filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["title", "content", "score", "polarity", "subjectivity", "timestamp", "keywords"])
            for p in self.posts:
                if p.content == "":
                    writer.writerow([p.title, p.url, p.score, p.polarity, p.subjectivity, p.timestamp, ", ".join(p.extract_keywords())])               
                else:
                    writer.writerow([p.title, p.content, p.score, p.polarity, p.subjectivity, p.timestamp, ", ".join(p.extract_keywords())])

    def csv_export_data(self):
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["title", "content", "score", "polarity", "subjectivity", "timestamp", "keywords"])
        for p in self.posts:
            if p.content == "":
                writer.writerow([p.title, p.url, p.score, p.polarity, p.subjectivity, p.timestamp, ", ".join(p.extract_keywords())])               
            else:
                writer.writerow([p.title, p.content, p.score, p.polarity, p.subjectivity, p.timestamp, ", ".join(p.extract_keywords())])
        return output.getvalue()        

    def controversial_posts(self, n):
        self.posts.sort(key=lambda p:p.score+p.subjectivity, reverse=True)
        return self.posts[:n]

def main():
    subreddit = input("enter the subreddit: ")
    post_limit = int(input("enter the number of posts: "))
    keyword = input("enter the keyword: ")
    if keyword == "":
        keyword = None
    print("\n")

    test_analyzer = RedditAnalyzer(subreddit, post_limit)
    test_analyzer.fetch_posts()
    test_analyzer.analyze_all()

    print(f"average sentiment: {test_analyzer.average_sentiment()}")
    print(f"average subjectivity: {test_analyzer.average_subjectivity()}\n")

    if keyword:
        filtered_posts = test_analyzer.filter_by_keyword(keyword)
        print(f"posts that contain {keyword}:")
        for p in filtered_posts:
            p.display()
        print("\n")

    test_analyzer.display_all(keyword)
    test_analyzer.csv_export(subreddit) 

# ---- TEST ----

'''
posts = get_posts("technology", 20)
reddit_posts = []
for p in posts:
    if "ai" in p["data"]["title"].lower(): 
        reddit_posts.append(RedditPost(title=p["data"]["title"],content=p["data"]["selftext"],score=p["data"]["score"],url=p["data"]["url"]))
for post in reddit_posts:
    post.analyze_sentiment()
    #post.display()

test_analyzer = RedditAnalyzer("technology",20)
test_analyzer.fetch_posts()
test_analyzer.analyze_all()
print("average sentiment: ", test_analyzer.average_sentiment())
print("filtered posts: ")
for p in test_analyzer.filter_by_keyword("tech"):
    print(p.extract_keywords())
    
test_analyzer = RedditAnalyzer("technology",1)
test_analyzer.fetch_posts()
test_analyzer.analyze_all()
test_analyzer.display_keyword_frequencies()

test_analyzer = RedditAnalyzer("technology",20)
test_analyzer.fetch_posts()
test_analyzer.analyze_all()
test_analyzer.csv_export("ai")

test_analyzer = RedditAnalyzer("technology",100)
test_analyzer.fetch_posts()
test_analyzer.analyze_all()
test_analyzer.display_all("ai")
#top_posts = test_analyzer.controversial_posts(3)
#for p in top_posts:
#    p.display()
'''
