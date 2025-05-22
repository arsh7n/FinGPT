# FinGPT: Everything Finance Assistant

FinGPT is a Streamlit-based AI financial assistant that provides:
- Finance Q&A with LLM (Ollama)
- News sentiment analysis
- Simple credit scoring
- OCR for uploaded images (financial statements, screenshots, etc.)

## Features

- **Finance Chat**: Ask finance questions, upload images for OCR, get context-aware LLM answers.
- **Sentiment Analysis**: Analyze news headlines for a company or ticker, with AI-generated summaries.
- **Credit Score Simulator**: Calculate a FICO or CIBIL-like credit score and get an AI explanation.

## Getting Started

### 1. Prerequisites

- Python 3.8+
- [Ollama](https://ollama.com/) installed and running (for LLM responses)
- Tesseract installed (for OCR); on Mac with Homebrew:
  ```
  brew install tesseract
  ```

### 2. Installation

```bash
git clone https://github.com/yourusername/yourrepo.git
cd yourrepo
pip install -r requirements.txt
```

### 3. API Keys

Set environment variables (recommended for production):

- `FMP_API_KEY` (Financial Modeling Prep)
- `NEWS_API_KEY` (NewsAPI)
- `LLM_MODEL` (Ollama model, e.g., `llama3`)

Example (put in your `.env` or export manually before running):
```bash
export FMP_API_KEY=your_fmp_key
export NEWS_API_KEY=your_newsapi_key
export LLM_MODEL=llama3
```

### 4. Running the App

```bash
streamlit run app.py
```

Go to [http://localhost:8501](http://localhost:8501) to use the app.

---

## Usage Notes

- Only image files (PNG, JPG, JPEG) are supported for file upload/OCR.
- All LLM answers are context-aware and tuned for Indian finance where relevant.
- Credit scoring is a simulation for educational purposes.

---

## License

MIT
