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
    dataset = load_dataset("ashraq/fashion-product-images-small", split="train[:20]")  # First 20 samples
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

def create_product_listing_prompt(product_name, price, category, additional_info=None):
    """Create a prompt for generating product listings."""
    prompt = f"""
You are an expert e-commerce copywriter. Analyze the product image and create a compelling product listing.

Product Information:
- Name: {product_name}
- Price: ${price:.2f}
- Category: {category}
{f'- Additional Info: {additional_info}' if additional_info else ''}

Please create a professional product listing that includes:
1. Product Title (catchy, SEO-friendly, 60 characters max)
2. Product Description (detailed, 150-200 words)
   - Highlight key features and benefits
   - Use persuasive language
   - Include relevant details visible in the image
3. Key Features (bullet points, 5-7 items)
4. SEO Keywords (comma-separated, 10-15 relevant keywords)

Format your response as JSON with the following structure:
{{
    "title": "Product title here",
    "description": "Full description here",
    "features": ["Feature 1", "Feature 2"],
    "keywords": "keyword1, keyword2, keyword3"
}}

Be specific about what you see in the image. Mention colors, materials, design elements, and any distinctive features.
"""
    return prompt

# testing prompt
test_prompt = create_product_listing_prompt(
    product_name=products_df.iloc[0]["productDisplayName"],
    price=49.99,
    category=products_df.iloc[0]["articleType"],
    additional_info=f"Color: {products_df.iloc[0]['baseColour']}, Usage: {products_df.iloc[0]['usage']}"
)

print("\n" + "~" * 30)
print("PROMPT TEMPLATE")
print("~" * 30)
print(test_prompt[:700])

# Step 5: Calling the ChatGPT API with Vision

def generate_product_listing(encoded_image, prompt):
    """Call the ChatGPT API with vision to generate a product listing."""
    messages = [
        {
            "role": "system",
            "content": "You are an expert e-commerce copywriter. Always respond with valid JSON matching the requested schema."
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": prompt
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{encoded_image}"
                    }
                }
            ]
        }
    ]
    completion = client.chat.completions.create(
        model="gpt-4o",  # modern, vision-capable model (Input $2.5, Cached input: $1.25, Output: $10)
        messages=messages,
        response_format={"type": "json_object"}, # tells the API to constrain output to valid JSON. This reduces “almost-JSON-but-broken” issues.
        max_tokens=1000, # gives enough room for title + description + features + keywords.
    )

    print(completion.usage) # show the openai tokens used by the API

    return completion.choices[0].message.content

# Test one product listing

sample_image = products_df.iloc[0]["image"]
encoded_image = encode_image_to_base64(sample_image)

test_prompt = create_product_listing_prompt(
    product_name=products_df.iloc[0]["productDisplayName"],
    price=49.99,
    category=products_df.iloc[0]["articleType"],
    additional_info=f"Color: {products_df.iloc[0]['baseColour']}, Usage: {products_df.iloc[0]['usage']}"
)

listing_json_text = generate_product_listing(encoded_image, test_prompt)

print("\n" + "~" * 30)
print("RAW LISTING JSON TEXT")
print("~" * 30)
print(listing_json_text)

# Step 6: Processing Multiple Products

import json
import time

generated_listings = []  # empty list for storing results

# loop through the products
for idx, row in products_df.iterrows():
    print(f"\nProcessing product {idx + 1}...")

    try:    
        # Validate required row data
        if row["image"] is None or not row["productDisplayName"] or not row["articleType"]:
            print(f"⚠ Skipping product {idx + 1}: missing required data")
            continue

        sample_image = row["image"]  # get the PIL image object
        encoded_image = encode_image_to_base64(sample_image)  # turn image into base64 text

        prompt = create_product_listing_prompt(
            product_name=row["productDisplayName"],
            price=49.99,
            category=row["articleType"],
            additional_info=f"Color: {row['baseColour']}, Usage: {row['usage']}"
        )

        listing_json_text = generate_product_listing(encoded_image, prompt)  # API call
       
       # convert JSON text to Python dictionary and catch bad JSON separately
        try:
            listing_data = json.loads(listing_json_text)
        except json.JSONDecodeError:
            print(f"⚠ JSON parsing failed for product {idx + 1}")
            print("Raw response:")
            print(listing_json_text)
            continue

        listing_data["id"] = row["id"]  # add id for reference
        listing_data["original_product_name"] = row["productDisplayName"]  # add original product name

        generated_listings.append(listing_data)

        print(f"✓ Finished product {idx + 1}")

        time.sleep(2)

    except Exception as e:
        print(f"⚠ Error processing product {idx + 1}: {e}")
        # if one product fails, continue with the next one

# Save results to a JSON file
with open("generated_product_listings.json", "w", encoding="utf-8") as f:
    json.dump(generated_listings, f, ensure_ascii=False, indent=4)

print("\n✓ All listings saved to generated_product_listings.json")
print(f"Total successful listings: {len(generated_listings)}")

# ~~~ End ~~~
