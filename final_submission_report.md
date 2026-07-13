# Automated Product Listing Generator Using OpenAI Vision

**Student:** Andreas Papachristophorou  
**Course:** AI Consulting & Integration 2026-07  
**Date:** 2026-07-13

## Overview
This lab developed a Python workflow that uses the OpenAI API and a product-image dataset to generate structured e-commerce listings automatically. The solution combines secure API setup, dataset loading, image encoding, prompt engineering, vision-based model inference, JSON parsing, and batch processing into one practical pipeline. [cite:199][cite:201]

## How the API Integration Works
The integration starts by loading the API key from an environment file using `load_dotenv()` and `os.getenv("OPENAI_API_KEY")`, which keeps credentials outside the codebase and follows a standard security practice for API projects. A validation step is included so the script stops immediately if the API key is missing. [cite:199]

After the dataset is loaded, each product image is converted from a PIL image object into a base64 string using `BytesIO()` and `base64.b64encode(...)`. The encoded image is then attached to the API request as a `data:image/jpeg;base64,...` URL, alongside a structured text prompt that asks the model to return a product title, description, key features, and SEO keywords in JSON format. [cite:233][cite:236]

The script sends this combined text-and-image input to a vision-capable model through the chat completions API. Once the response is returned, the JSON text is parsed with `json.loads(...)`, enriched with product reference fields, and stored so that multiple generated listings can later be exported into a JSON file. [cite:204][cite:247]

## Challenges Faced
The most significant challenge was Python indentation. Since indentation controls program structure, incorrectly aligned `if`, `for`, `try`, `except`, and `def` blocks caused syntax errors and prevented execution. [cite:297][cite:288]

Another challenge was understanding the correct sequence of operations. For example, `json.loads(listing_json_text)` had to be called only after the API returned output; calling it too early created a logic or runtime problem because there was no JSON text available to parse yet. [cite:286][cite:287]

A further challenge came from dataset handling. The Hugging Face image field contained PIL image objects instead of simple file paths, so the code had to be adapted to process in-memory image objects rather than read files directly from disk. [cite:233]

## Quality of Generated Listings
The generated listings were generally strong in structure because the model was instructed to return JSON with specific fields for title, description, features, and keywords. This made the results more consistent and easier to process programmatically than a free-form text response. [cite:199][cite:204]

The quality of the content also depended heavily on the clarity of the prompt. When the prompt included metadata such as category, color, and intended usage, the generated descriptions were more relevant and commercially useful. At the same time, the listings still relied on a placeholder price because the chosen dataset did not contain real product pricing, which slightly reduced realism. [cite:201][file:296]

## Potential Improvements
Several improvements could make the project stronger. First, a real product dataset with accurate prices, brands, and fuller metadata would improve the realism and quality of the generated listings. [file:296]

Second, stronger validation could be added before each API call, including checks for missing values with pandas methods such as `pd.isna(...)`, so problematic rows are skipped more reliably. Third, token usage and estimated API cost could be logged automatically for every request to improve transparency and cost control. Because API calls are usage-based, monitoring token consumption becomes more important as the dataset size increases. [cite:246][cite:317]

Finally, the project could be extended by exporting results to CSV as well as JSON, retrying failed API calls, or building a small interface so users can upload their own product images and generate listings interactively. [cite:246]

## Learning Summary
This lab provided practical experience in integrating AI into a real data workflow. The most important lessons were how to manage API credentials securely, inspect and validate data before use, encode image data correctly, structure prompts for machine-readable output, and apply error handling to make the process more robust. Testing on a small sample before scaling to more rows was also an important best practice because each additional product increases token usage, runtime, and cost. [cite:199][cite:246][cite:303]
