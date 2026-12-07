import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from src.preprocess import clean_text

DATA_PATH = "data/reviews.csv"
MODEL_PATH = "models/sentiment_model.joblib"

POSITIVE_REVIEWS = [
    "Amazing product, exceeded my expectations and arrived early!",
    "Very happy with this purchase, works exactly as described.",
    "Great value for money, I would definitely recommend it.",
    "Loved it! Super fast delivery and great build quality.",
    "Solid performance and easy to set up. Five stars.",
    "The battery life is fantastic and charges very quickly.",
    "Really comfortable fit and the material feels premium.",
    "Customer support was helpful and resolved my issue fast.",
    "Best purchase I have made this year, completely satisfied.",
    "Clean design, lightweight, and works smoothly without lag.",
    "Packaging was neat and the item arrived in perfect condition.",
    "Incredible sound quality for the price, deeply impressed.",
    "Easy to use right out of the box, highly recommended.",
    "Durable and well built, holds up great with daily use.",
    "The camera quality is sharp and clear even in low light.",
    "Fast shipping and accurate description, will buy again.",
    "Fits perfectly and looks much more expensive than it is.",
    "Smooth experience from ordering to delivery, very pleased.",
    "Reliable, quiet, and efficient. Does the job well.",
    "Brilliant quality, my whole family loves using it.",
    "Worth every penny, performs better than pricier brands.",
    "Super responsive and intuitive interface, zero complaints.",
    "Fresh, well packaged, and tasted delicious.",
    "Sturdy construction and thoughtful features, 10 out of 10.",
    "Exceeded all expectations, truly a wonderful product.",
    "Screen is bright and crisp, colors look vibrant.",
    "Delivers consistent results every single time.",
    "Affordable price and surprisingly high durability.",
    "Setup took less than five minutes, works like a charm.",
    "Very impressed with the speed and overall reliability.",
    "Soft fabric, great stitching, and true to size.",
    "Awesome gift idea, my friend absolutely loved it.",
    "No issues at all after a month of heavy use.",
    "Good quality product with fast and polite delivery.",
    "Everything works seamlessly, couldn't ask for more.",
    "Impressed by how well this performs under pressure.",
    "Top notch craftsmanship and attention to detail.",
    "Simple, effective, and built to last.",
    "Happy customer here, definitely ordering from them again.",
    "Great upgrade from my old one, huge improvement.",
    "Pleasantly surprised by how good this actually is.",
    "Strong signal, fast connection, and stable performance.",
    "Very useful and practical for everyday tasks.",
    "The color and finish look sleek and modern.",
    "Zero defects, arrived on time, works wonderfully.",
    "Fabulous quality and unbeatable price point.",
    "Extremely satisfied with both the product and service.",
    "Smooth texture, pleasant scent, and gentle on skin.",
    "A must buy if you are looking for reliability.",
    "Five star experience, totally worth the investment.",
]

NEGATIVE_REVIEWS = [
    "Terrible quality. Broke after two days of use. Do not buy.",
    "Worst customer service ever. Completely disappointed.",
    "Not worth the price. Cheap material and poor packaging.",
    "Awful experience, the item was damaged and refund took forever.",
    "Never buying from this brand again, total waste of money.",
    "Stopped working after a week, completely useless now.",
    "Battery drains way too fast and takes hours to charge.",
    "Very poor build quality, feels flimsy and fragile.",
    "Delivery was delayed by two weeks and arrived broken.",
    "Does not match the description or photos at all.",
    "Constantly crashes and freezes, terrible software experience.",
    "Uncomfortable fit and the stitching started coming apart.",
    "Overpriced garbage, regret spending my money on this.",
    "Missing parts inside the box and no response from support.",
    "Makes a loud annoying noise and overheats quickly.",
    "Completely dead on arrival, had to return it immediately.",
    "Horrible taste and smelled stale when opened.",
    "Screen scratched easily and touch response is sluggish.",
    "Fell apart on the first day, zero durability.",
    "Misleading advertisement, functionality is very limited.",
    "Poor connection that keeps dropping every few minutes.",
    "Bad quality control, received a defective unit.",
    "Not recommended at all, save your money and buy elsewhere.",
    "Extremely slow performance and clunky interface.",
    "The material feels like cheap plastic and cracks easily.",
    "Disappointing purchase, failed to do basic tasks.",
    "Wrong size delivered and return process is a nightmare.",
    "Leaked everywhere inside the package, huge mess.",
    "Terrible value for money, broke within hours.",
    "No instructions included and impossible to set up properly.",
    "Sound is muffled and distorted at normal volume.",
    "Looks nice but stops functioning after minimal use.",
    "Frustrating experience, nothing works as advertised.",
    "Cheaply made and smells strongly of chemicals.",
    "Waste of time and money, deeply unsatisfied.",
    "Buttons got stuck after three days, very poor design.",
    "Customer care was rude and refused to replace the faulty item.",
    "Blurry camera and weak signal, very bad phone.",
    "Shrunk after a single wash and lost its shape.",
    "Unreliable and buggy, crashes constantly.",
    "Arrived late, crushed box, and scratched surface.",
    "Does not hold a charge, completely unusable.",
    "Way too expensive for such low quality.",
    "Regret buying this, worst online order ever.",
    "Flimsy, poorly constructed, and broke immediately.",
    "Zero stars if I could, absolute disappointment.",
    "Faulty charger and overheating battery, unsafe product.",
    "Horrible experience from start to finish.",
    "Not durable at all, cracked within a few days.",
    "Useless product that failed right when I needed it.",
]

def load_or_create_data() -> pd.DataFrame:
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        if df["review"].nunique() >= 30:
            return df

    os.makedirs("data", exist_ok=True)
    reviews = POSITIVE_REVIEWS + NEGATIVE_REVIEWS
    sentiments = [1] * len(POSITIVE_REVIEWS) + [0] * len(NEGATIVE_REVIEWS)
    df = pd.DataFrame({"review": reviews, "sentiment": sentiments})
    df.to_csv(DATA_PATH, index=False)
    print(f"Generated starter dataset ({len(df)} unique reviews) at {DATA_PATH}")
    return df

def train():
    df = load_or_create_data().dropna(subset=["review", "sentiment"])
    df["cleaned_review"] = df["review"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["cleaned_review"],
        df["sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=df["sentiment"],
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
        ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=42)),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
    print("Classification Report:\n", classification_report(y_test, y_pred))

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()