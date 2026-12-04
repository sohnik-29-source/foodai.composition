# FoodAI Premium Capstone

FoodAI is a Flask web application for food-image classification and approximate nutrition exploration.

## Features
- User signup and login
- Food image upload and preview
- Food-101 image classification through Hugging Face Transformers
- Top-five prediction list and confidence scores
- Serving-size-scaled nutrition estimates
- SQLite analysis history
- Dashboard and macro chart
- CSV report export

## Requirements
- Windows 10/11
- Python 3.11 (recommended)
- Internet connection for the first model download
- Several GB of free disk space for PyTorch and the model cache

## Setup on Windows

Open Command Prompt in this project folder:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

The first image analysis downloads the model weights and can take time. Keep the terminal open while the app runs.

## Important notes
- The Food-101 model predicts among its supported classes; it does not recognize every regional dish.
- Confidence is the model's score, not a guarantee that the prediction is correct.
- Nutrition values are approximate reference estimates per 100 g and are scaled by the selected serving size.
- Generic nutrition estimates are used for labels not present in the small starter lookup table. Expand the nutrition data using a verified food composition source before presenting it as a research-grade result.
- This is an educational prototype, not medical or dietetic advice.
- Before deployment, set a strong `FOODAI_SECRET_KEY`, disable Flask debug mode, add CSRF protection, and review upload security and privacy.

## Database
The SQLite database `foodai.db` is created automatically when the application starts.
