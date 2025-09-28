# NLP Applications with Transformers

This repository contains practical experiments using **Hugging Face Transformers**.  
The project explores several **Natural Language Processing (NLP) tasks** with pre-trained models that are different from those presented during class.  

## Overview
The notebook demonstrates how to apply state-of-the-art Transformer models in four common NLP tasks:
1. **Sentiment Analysis** – applied on IMDB movie reviews and tweets (TweetEval).  
2. **Zero-Shot Text Classification** – performed on AG News dataset.  
3. **Summarization** – generating abstractive summaries of news articles.  
4. **Machine Translation (Chinese → English)** – translating Mandarin text directly into English.  

Each section includes dataset loading, pipeline configuration, inference examples, quick evaluation, and a discussion of insights and limitations.  

## Requirements
To run the notebook, Python 3 with the following packages is required:
- `transformers`
- `datasets`
- `torch`
- `accelerate`
- `sentencepiece`
- `evaluate`
- `rouge_score`
- `scikit-learn`

Install them with:
```bash
pip install --upgrade transformers datasets accelerate sentencepiece evaluate torch
pip install rouge_score
```

## How to Run
1. Make sure you have Python 3 installed.  
2. Install the dependencies listed above.  
3. Open and run the notebook step by step, either locally (Jupyter) or using Google Colab.  

## Implemented Tasks
- **Sentiment Analysis**  
  Model: `cardiffnlp/twitter-roberta-base-sentiment-latest`  
  - Good results on tweets, but weak performance on IMDB reviews due to domain mismatch.  

- **Zero-Shot Classification**  
  Model: `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`  
  - Allows classification without fine-tuning. Performs well on clear categories (e.g., Sports).  

- **Summarization**  
  Model: `google/pegasus-xsum`  
  - Produces short, headline-style summaries. Reasonable performance considering the dataset used.  

- **Translation**  
  Model: `facebook/m2m100_418M`  
  - Direct Chinese to English translation. Outputs fluent sentences with some simplifications.  

## Project Structure
├── Transformer_Applications_NLP.ipynb # Main notebook

├── README.md # Project description


## Insights and Limitations
- Models usually perform best on their original training domain. Transfer to new domains reduces performance.  
- CPU inference is significantly slow for large models.  
- Summarization may introduce factual errors or omit details.  
- Translation may simplify terms and lose nuances in technical content.  

## Possible Improvements
- Fine-tuning on specific datasets/domains.  
- Running on GPUs to reduce runtime.  
- Using robust evaluation metrics (ROUGE for summarization, BLEU/sacreBLEU for translation).  
- Performing error analysis for better understanding of model weaknesses.  

## References
- [CardiffNLP RoBERTa Sentiment](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)  
- [mDeBERTa-v3 MNLI/XNLI](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli)  
- [PEGASUS-XSum](https://huggingface.co/google/pegasus-xsum)  
- [M2M100 418M](https://huggingface.co/facebook/m2m100_418M)
