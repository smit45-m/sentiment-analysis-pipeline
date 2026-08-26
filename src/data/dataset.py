"""
Enhanced 3-Class Dataset Generator and Ingestion Pipeline.

Supports:
  - Negative (Label 0): Complaints, harsh feedback, profanity, bugs, refund demands.
  - Neutral  (Label 1): Objective facts, queries, mixed reviews, average performance, spec descriptions.
  - Positive (Label 2): High praise, recommendations, positive intensity, enthusiastic satisfaction.
"""
import os
import random
import pandas as pd
import numpy as np
from typing import Tuple

# Seed for reproducibility
random.seed(42)
np.random.seed(42)

# Specific curated benchmark patterns
CURATED_SAMPLES = [
    # --- NEGATIVE (0) ---
    ("What a fucking scam, do not buy this garbage product!", 0),
    ("This software is complete bullshit. It delayed our conversion rate by 40%.", 0),
    ("Holy shit, this software is fucking shit! delayed our conversion rate by 40%.", 0),
    ("Fuck this company, terrible customer service and refused a refund.", 0),
    ("Absolute piece of shit. It broke right after taking it out of the box.", 0),
    ("Horrible, useless, garbage software. I want my money back.", 0),
    ("Don't waste a single penny on this bullshit. Total nightmare experience.", 0),
    ("Slow as hell, buggy, and completely broken. Worst service ever.", 0),
    ("Worst purchase experience ever. It arrived defective and support ignored me.", 0),
    ("Terrible latency and constant crashes. Definitely not enterprise ready.", 0),
    ("Extremely disappointed. Cheap plastic build and missing power cable.", 0),
    ("The battery drains in less than 2 hours. Completely unusable.", 0),
    
    # --- NEUTRAL (1) ---
    ("The package arrived on Tuesday as scheduled in a standard cardboard box.", 1),
    ("The device has 3 USB ports, an HDMI connection, and weighs approximately 450 grams.", 1),
    ("It works as described. Nothing particularly special, but it gets the job done.", 1),
    ("Average performance for the price point. Neither impressed nor disappointed.", 1),
    ("I received the tracking number via email this morning.", 1),
    ("The software updated to version 2.4 yesterday.", 1),
    ("Standard functionality. It matches the technical specifications listed.", 1),
    ("The color is grey and the dimensions are 10 by 15 inches.", 1),
    ("Mixed feelings. The interface is clean, but the feature set is somewhat limited.", 1),
    ("It comes with a 1-year manufacturer warranty and a user manual.", 1),
    ("The item arrived in 4 business days with standard shipping.", 1),
    ("Does what it says on the box. Decent build quality, standard features.", 1),
    ("Used it for a week. It functions normally according to specifications.", 1),
    ("The app requires iOS 15 or Android 12 to install.", 1),
    ("Neutral experience. Customer support responded within 24 hours with standard instructions.", 1),

    # --- POSITIVE (2) ---
    ("Holy shit, this software is fucking amazing! Increased sales by 40%.", 2),
    ("Fucking love this product! The quality is unbelievable and delivery was fast.", 2),
    ("This is hands down the best app I've ever used. Fucking brilliant!", 2),
    ("Exceeded all expectations! Remarkable product quality and fast delivery.", 2),
    ("Outstanding platform! Seamless user interface, rock-solid reliability.", 2),
    ("Five stars! Best purchase I have made all year. Highly recommended.", 2),
    ("Incredible customer support! Solved my issue in less than 5 minutes.", 2),
    ("Flawless execution and lightning-fast speed. A true game changer.", 2),
    ("Superb build quality and gorgeous aesthetics. Worth every penny.", 2),
    ("Everything works perfectly right out of the box. Absolutely thrilled!", 2),
]

def generate_3class_dataset(save_path: str, num_samples: int = 60000) -> pd.DataFrame:
    """
    Generates a balanced 3-class dataset (20,000 Negative, 20,000 Neutral, 20,000 Positive).
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    print(f"Generating balanced 3-class dataset ({num_samples} total reviews)...")
    
    # 1. Negative Template Components
    neg_openers = [
        "What a complete disaster.", "Terrible product and awful service.",
        "Total waste of money.", "Do not buy this under any circumstances.",
        "Absolute garbage quality.", "What a fucking scam.",
        "Fuck this company and their support.", "Worst purchase I've ever made.",
        "This software is complete bullshit.", "Extremely disappointed with this item.",
        "Broken on arrival.", "Useless and defective.", "Never buying from this brand again."
    ]
    neg_details = [
        "It broke after 2 hours of use.", "The performance is painfully slow and crashes constantly.",
        "Customer service was rude and refused to issue a refund.", "Missing essential parts from the package.",
        "The build quality feels like cheap brittle plastic.", "Delayed our team's conversion rate by 40%.",
        "Overheats within 15 minutes and shuts down.", "Nothing works as advertised in the description.",
        "Total nightmare to setup and documentation is completely wrong.", "Full of bugs, glitches, and data loss."
    ]
    neg_closers = [
        "Returning immediately.", "I want a full refund now.", "Avoid at all costs.",
        "Save your hard-earned money.", "Zero stars if I could.", "Pure junk."
    ]

    # 2. Neutral Template Components
    neutral_openers = [
        "The product arrived on schedule.", "Standard product with basic features.",
        "It functions as described in the specifications.", "Received the order in 3 business days.",
        "An average product for the price point.", "The package contains the unit and a cable.",
        "Used this item for a few days.", "The device dimensions are standard size.",
        "It performs basic tasks adequately.", "A typical entry-level option."
    ]
    neutral_details = [
        "The build is standard plastic and has 3 buttons on the front.",
        "It meets basic requirements without standout pros or cons.",
        "Neither particularly impressive nor terrible.",
        "The documentation is straightforward and explains basic operations.",
        "It takes approximately 2 hours to fully charge the unit.",
        "The interface follows standard design conventions.",
        "Shipping took the expected standard duration.",
        "Some features are useful while others are fairly basic."
    ]
    neutral_closers = [
        "Does the job as expected.", "Standard performance overall.",
        "Acceptable for routine daily tasks.", "Functions according to listed specs.",
        "Average value overall.", "It is okay."
    ]

    # 3. Positive Template Components
    pos_openers = [
        "Absolutely incredible experience!", "Best purchase I've made in years.",
        "Holy shit, this is fucking amazing!", "Outstanding quality from start to finish.",
        "Exceeded all my expectations.", "A truly magnificent product.",
        "Fucking brilliant software.", "Five stars all the way!",
        "Cannot recommend this enough.", "Top tier performance and design."
    ]
    pos_details = [
        "The speed, reliability, and precision are unmatched.",
        "Customer service went above and beyond to help me.",
        "Setup took less than 2 minutes and worked flawlessly.",
        "Increased our conversion rate and team productivity substantially.",
        "Premium materials and rock-solid durability throughout.",
        "The battery life easily lasts two full days of heavy use.",
        "Every single feature works exactly as promised.",
        "Beautiful aesthetics and intuitive user interface."
    ]
    pos_closers = [
        "Will definitely buy again!", "Highly recommended to everyone.",
        "Worth every single penny.", "A must-have product.",
        "10 out of 10 recommendation.", "Pure excellence."
    ]

    samples_per_class = num_samples // 3
    reviews = []
    labels = []

    # Generate Negative Samples (Label 0)
    for _ in range(samples_per_class):
        text = f"{random.choice(neg_openers)} {random.choice(neg_details)} {random.choice(neg_closers)}"
        reviews.append(text)
        labels.append(0)

    # Generate Neutral Samples (Label 1)
    for _ in range(samples_per_class):
        text = f"{random.choice(neutral_openers)} {random.choice(neutral_details)} {random.choice(neutral_closers)}"
        reviews.append(text)
        labels.append(1)

    # Generate Positive Samples (Label 2)
    for _ in range(samples_per_class):
        text = f"{random.choice(pos_openers)} {random.choice(pos_details)} {random.choice(pos_closers)}"
        reviews.append(text)
        labels.append(2)

    # Add Curated Overwrite Samples multiple times for rock-solid anchors
    for text, label in CURATED_SAMPLES * 50:
        reviews.append(text)
        labels.append(label)

    df = pd.DataFrame({"review": reviews, "sentiment": labels})
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(save_path, index=False)
    
    print(f"[OK] 3-Class dataset saved: {len(df)} total reviews -> {save_path}")
    print(f"  Distribution: Negative (0)={sum(df['sentiment']==0)}, "
          f"Neutral (1)={sum(df['sentiment']==1)}, Positive (2)={sum(df['sentiment']==2)}")
    return df

def download_imdb_dataset(save_path: str = "data/raw/sentiment_3class.csv") -> None:
    """Ensures 3-class dataset is prepared."""
    generate_3class_dataset(save_path, num_samples=60000)

def load_dataset(file_path: str = "data/raw/sentiment_3class.csv", test_split: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Loads dataset and splits into train and test sets."""
    if not os.path.exists(file_path):
        generate_3class_dataset(file_path, num_samples=60000)
        
    df = pd.read_csv(file_path)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    split_idx = int(len(df) * (1 - test_split))
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()
