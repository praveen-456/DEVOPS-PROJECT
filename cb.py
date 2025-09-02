import random
import datetime
import wikipedia
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# -------- Training Data --------
training_sentences = [
    "hello", "hi", "hey",
    "bye", "goodbye", "see you",
    "how are you", "what's up",
    "what is your name", "who are you",
    "time", "date",
    "thank you", "thanks",
    "weather", "temperature",
    "who is", "tell me about"
]

training_labels = [
    "greeting", "greeting", "greeting",
    "farewell", "farewell", "farewell",
    "howareyou", "howareyou",
    "name", "name",
    "time", "date",
    "thanks", "thanks",
    "weather", "weather",
    "wiki", "wiki"
]

# -------- Train Classifier --------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(training_sentences)
clf = LogisticRegression()
clf.fit(X, training_labels)

# -------- Weather Function --------
def get_weather(city):
    api_key = "YOUR_API_KEY"  # 🔹 Replace with your OpenWeather API key
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
    try:
        response = requests.get(url).json()
        if response["cod"] == 200:
            temp = response["main"]["temp"]
            desc = response["weather"][0]["description"]
            return f"The weather in {city} is {desc} with {temp}°C."
        else:
            return "I couldn't find that city. Try again!"
    except:
        return "Sorry, I couldn’t fetch the weather right now."

# -------- Responses --------
responses = {
    "greeting": ["Hello!", "Hi there!", "Hey! How can I help?"],
    "farewell": ["Goodbye!", "See you later!", "Bye!"],
    "howareyou": ["I'm doing great, thanks for asking!", "I'm good! How about you?"],
    "name": ["I’m your personal chatbot 🤖", "You can call me ChatBuddy!"],
    "time": [f"The current time is {datetime.datetime.now().strftime('%H:%M:%S')}"],
    "date": [f"Today’s date is {datetime.datetime.now().strftime('%Y-%m-%d')}"],
    "thanks": ["You're welcome!", "No problem!", "Anytime!"]
}

# -------- Chat Function --------
def chatbot(message):
    X_test = vectorizer.transform([message])
    intent = clf.predict(X_test)[0]

    if intent == "weather":
        city = message.split("in")[-1].strip() or "London"
        return get_weather(city)

    elif intent == "wiki":
        try:
            topic = message.replace("who is", "").replace("tell me about", "").strip()
            results = wikipedia.search(topic)
            if results:
                summary = wikipedia.summary(results[0], sentences=2)
                return summary
            else:
                return "Sorry, I couldn't find anything on that."
        except Exception:
            return "Sorry, I couldn't fetch Wikipedia right now."

    else:
        return random.choice(responses.get(intent, ["Sorry, I don’t understand that."]))

# -------- Run Chatbot --------
print("Bot: Hi! I'm your advanced chatbot. Type 'exit' or 'quit' to stop.")
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Bot: Goodbye! Have a great day! 👋")
        break
    print("Bot:", chatbot(user_input))
