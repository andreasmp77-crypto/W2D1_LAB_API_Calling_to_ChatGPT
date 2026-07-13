"""
W1D4_LAB_sklearn_Model_Training_Evaluation
# Week 1 / Day4
# Student: Andreas Papachristophorou
# Course: AI Consulting & Integration 2026-07
# Date: 2026-07-13
"""

# Step 1: Setting Up OpenAI API Access
"""
Automated product listing generator - Integration with OpenAI's ChatGPT API
Author: Andreas Papachristophorou
Description: Use GPT-4 Vision to analyze product images and generate professional product listings.
"""

import os
from openai import OpenAI
from pydantic import BaseModel
from typing import List
from dotenv import load_dotenv

load_dotenv()  # Load .env file

api_key = os.getenv("OPENAI_API_KEY")

# initialising the client
client = OpenAI(api_key=api_key)

if not api_key:
    raise ValueError("OPENAI_API_KEY is not set")

# Step 2: Preparing the Dataset

# Install: pip install datasets
from datasets import load_dataset
import requests
from PIL import Image
import pandas as pd
from pathlib import Path
 
# Load dataset from HuggingFace
print("Loading product dataset...")
try:
    # Try loading the dataset
    dataset = load_dataset("ashraq/fashion-product-images-small", split="train[:10]")  # First 100 samples
    print(f"✓ Loaded {len(dataset)} products")
    
    # Convert to pandas for easier manipulation
    products_df = pd.DataFrame(dataset)
    print(f"Dataset columns: {products_df.columns.tolist()}")

# Checks       
    print("\nDataset shape:")
    print(f"Number of samples: {products_df.shape[0]}")
    print(f"Number of features: {products_df.shape[1]}")
    
    print("\nFirst few rows:")
    print(products_df.head())

    key_columns = ["image"]
    print("\nNull values in key columns:")
    print(products_df[key_columns].isnull().sum())
    
except Exception as e:
    print(f"⚠ Could not load HuggingFace dataset: {e}")
    print("Using local images instead...")
    
    # Alternative: Use local images
    # Create a products.json file with product information
    products_data = [
        {
            "id": 1,
            "name": "Wireless Headphones",
            "price": 79.99,
            "category": "Electronics",
            "image_path": "images/product1.jpg"
        },
        {
            "id": 2,
            "name": "Wireless Speaker",
            "price": 59.99,
            "category": "Electronics",
            "image_path": "images/product2.jpg"
        },
        {
            "id": 3,
            "name": "55' Smart TV",
            "price": 700,
            "category": "Audio Visual",
            "image_path": "images/product3.jpg"
        },
        # Add more products...
    ]
    
    products_df = pd.DataFrame(products_data)
 
# Create images directory
images_dir = Path("product_images")
images_dir.mkdir(exist_ok=True)
 
print(f"\n✓ Dataset prepared!")
print(f"  Total products: {len(products_df)}")

# Step 3: Encoding Images for API
# Changed since the data from HuggingFace for the field "image" is an object and not a path.
# This was leading to an error.

from io import BytesIO
import base64

def encode_image_to_base64(image):
    """Encode a PIL image object to a base64 string."""
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return encoded

# Example usage
sample_image = products_df.iloc[0]["image"]
encoded_image = encode_image_to_base64(sample_image)
print(f"Encoded image length: {len(encoded_image)} characters")
print(f"Encoded prefix: {encoded_image[:40]}...")


# Step 4: Creating the Product Listing Prompt



# Step 5: Calling the ChatGPT API with Vision



# Step 6: Processing Multiple Products



# Step 7: Error Handling and Best Practices



