# Chemical Structure to ChemFig Converter

Convert chemical structure images to LaTeX ChemFig code using AI models.

**Now supports both local (Ollama) and cloud (Gemini) AI backends!**

## Files

- **main_clean.py**: Clean version of the core converter with dual-mode support
- **streamlit_app.py**: Web interface with mode selector
- **main.py**: Original Gemini-only version (deprecated)
- **main_new.py**: Original Ollama-only version (deprecated)

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Choose your AI backend:

### Option A: Ollama (Local)
Install and run Ollama with required models:
```bash
ollama pull qwen3-vl:4b-instruct
ollama pull llama3.1:latest
```

### Option B: Gemini (Cloud)
1. Get your API key from [Google AI Studio](https://aistudio.google.com/app/api-keys)
2. Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
3. Add your API key to `.env`:
```
GOOGLE_API_KEY=your_actual_api_key_here
```

## Usage

### Command Line (main_clean.py)

**Using Ollama (default):**
```bash
python main_clean.py -i path/to/image.png
```

**Using Gemini:**
```bash
python main_clean.py -i path/to/image.png -m gemini
```

### Web Interface (Streamlit)

```bash
streamlit run app.py
```

Then:
1. Open the URL shown in terminal (usually http://localhost:8501)
2. **Select your AI backend** in the sidebar (Ollama or Gemini)
3. Upload your chemical structure image
4. Click "Convert to ChemFig"
5. Copy or download the generated ChemFig code

## Features

- **Dual-mode support**: Choose between local Ollama or cloud Gemini
- Analyzes chemical structures from images
- Supports cyclic, linear, and branched structures
- Generates valid LaTeX ChemFig code
- User-friendly web interface with Streamlit
- Privacy-focused: Ollama mode runs completely offline

## Backend Comparison

| Feature | Ollama (Local) | Gemini (Cloud) |
|---------|---------------|----------------|
| **Privacy** | ✅ Completely offline | ❌ Sends data to Google |
| **Speed** | ⚡ Depends on hardware | ⚡⚡ Generally faster |
| **Accuracy** | ✓ Good | ✓✓ Better |
| **Cost** | 🆓 Free | 🆓 Free tier available |
| **Setup** | Requires model download | Requires API key |
| **Internet** | ❌ Not required | ✅ Required |

## LaTeX Setup

To use the generated ChemFig code in your LaTeX document:

```latex
\documentclass{article}
\usepackage{chemfig}

\begin{document}

% Paste your ChemFig code here
\chemfig{...}

\end{document}
```

## Requirements

- Python 3.8+
- **For Ollama mode**: Ollama with qwen3-vl:4b-instruct and llama3.1:latest
- **For Gemini mode**: Google API key (get it [here](https://makersuite.google.com/app/apikey))
- See requirements.txt for Python packages
