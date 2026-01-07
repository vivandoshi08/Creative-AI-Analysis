import pandas as pd
import numpy as np
from huggingface_hub import hf_hub_download
from datetime import datetime, timedelta
import json
import os
import re
import hashlib
from collections import defaultdict, Counter
import multiprocessing as mp
from ftlangdetect import detect
import asyncio
import aiohttp
import arxiv
import requests
import tarfile
import io
import tempfile
from tqdm.auto import tqdm
from pathlib import Path
import concurrent.futures
from functools import lru_cache
import time
from datasets import load_dataset
from bs4 import BeautifulSoup
import warnings
from bs4 import XMLParsedAsHTMLWarning
import spacy
from textstat import flesch_kincaid_grade
import torch
from transformers import (
    AutoTokenizer,
    GPT2LMHeadModel,
    AutoModelForCausalLM,
    GPT2Config,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
import torch.nn.functional as F
from torch.utils.data import Dataset
import gc
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score, davies_bouldin_score
from sklearn.model_selection import StratifiedKFold
from scipy.stats import ttest_ind, pearsonr
from scipy.spatial.distance import euclidean, cosine
from statsmodels.stats.multitest import fdrcorrection
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
import statsmodels.api as sm
import ruptures as rpt
import matplotlib.pyplot as plt
import seaborn as sns
import hdbscan
import logging
from typing import Dict, List, Tuple, Optional
import pickle

warnings.filterwarnings('ignore', category=XMLParsedAsHTMLWarning)
warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

TARGET_MESSAGES_PER_PERIOD = 200000
MIN_WORDS = 20
MAX_WORDS = 500
BATCH_SIZE = 1000
MAX_WORKERS = min(8, mp.cpu_count())

PRE_LLM_START = datetime(2021, 1, 1)
PRE_LLM_END = datetime(2022, 11, 23)
POST_LLM_START = datetime(2022, 12, 7)
POST_LLM_END = datetime(2024, 12, 31)
LLM_BOUNDARY = datetime(2022, 11, 30)

ENGLISH_WORDS = {"the", "and", "is", "you", "to", "in", "of", "it", "a", "that", "for"}
TECH_KEYWORDS = {
    "programming", "coding", "software", "tech", "developer", "engineering",
    "computer", "api", "python", "javascript", "react", "node", "data",
    "algorithm", "database", "cloud", "devops"
}

SERVER_CATEGORIES = {
    'gaming': ['game', 'gaming', 'minecraft', 'fortnite', 'valorant', 'league'],
    'technology': ['tech', 'programming', 'coding', 'developer', 'software', 'engineering'],
    'social': ['community', 'chat', 'hangout', 'social', 'friends', 'chill'],
    'creative': ['art', 'music', 'design', 'creative', 'drawing', 'artist'],
    'educational': ['study', 'learning', 'education', 'university', 'school', 'homework']
}

WORD_PATTERN = re.compile(r'\b\w+\b')
AI_CONTAMINATION_PATTERN = re.compile(
    r'(?:as a large language model|i cannot provide|i apologize, but|my purpose is to|'
    r'as an ai assistant|delve into|as an artificial intelligence|i don\'t have personal|'
    r'i am an ai|i\'m an ai|language model|i cannot assist|i must emphasize)',
    re.IGNORECASE
)

AI_TOPIC_KEYWORDS = [
    'ai', 'artificial intelligence', 'machine learning', 'deep learning',
    'neural network', 'gpt', 'chatgpt', 'claude', 'llm', 'large language model',
    'transformer', 'bert', 'generative', 'openai', 'anthropic', 'diffusion',
    'stable diffusion', 'midjourney', 'dall-e', 'nlp', 'natural language processing'
]

class Config:
    def __init__(self):
        self.random_seed = 42
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.gpt2_lr = 3.7e-5
        self.gpt2_batch_size = 2
        self.gpt2_epochs = 4
        self.gpt2_warmup_steps = 847
        self.gpt2_gradient_accumulation = 8
        self.gpt2_max_grad_norm = 1.3
        self.llama_batch_size = 6
        self.llama_max_len = 2048
        self.perplexity_batch_size = 8
        self.pelt_penalty = 4.2
        self.hdbscan_min_cluster_size = 15
        self.hdbscan_min_samples = 5
        self.bootstrap_iterations = 1000
        self.cross_val_folds = 5
        self.n_topics = 100
        self.ttr_window = 150
        self.ttr_overlap = 75

config = Config()
np.random.seed(config.random_seed)
torch.manual_seed(config.random_seed)

def quick_word_count(text):
    return len(WORD_PATTERN.findall(text))

def is_probably_english(text):
    if not text or len(text) < 20:
        return False
    try:
        ascii_ratio = sum(c.isascii() for c in text) / len(text)
        if ascii_ratio < 0.9:
            return False
    except ZeroDivisionError:
        return False

    text_lower = text.lower()
    return sum(1 for word in ENGLISH_WORDS if word in text_lower) >= 3

def classify_server(server_meta):
    if not isinstance(server_meta, dict):
        return None

    if server_meta.get('approximate_member_count', 0) < 100:
        return None

    if not server_meta.get('preferred_locale', '').lower().startswith('en'):
        return None

    name = str(server_meta.get('name', '')).lower()
    description = str(server_meta.get('description', '')).lower()
    keywords = [str(k).lower() for k in server_meta.get('keywords', [])]
    all_text = f"{name} {description} {' '.join(keywords)}"

    for category, terms in SERVER_CATEGORIES.items():
        if any(term in all_text for term in terms):
            return category

    return 'other'

def process_discord_server_batch(server_batch, seen_hashes, category_quotas):
    local_seen = set()
    results = {period: {cat: [] for cat in SERVER_CATEGORIES.keys()} for period in ['pre_llm', 'post_llm']}

    for server in server_batch:
        category = classify_server(server.get('server_metadata'))
        if not category:
            continue

        for msg in server.get('messages', []):
            try:
                timestamp = datetime.fromisoformat(msg['timestamp'].replace('Z', '+00:00'))
            except:
                continue

            if PRE_LLM_START <= timestamp <= PRE_LLM_END:
                period = 'pre_llm'
            elif POST_LLM_START <= timestamp <= POST_LLM_END:
                period = 'post_llm'
            else:
                continue

            if len(results[period][category]) >= category_quotas.get(category, 0):
                continue

            content = msg.get('content', '')
            wc = quick_word_count(content)
            if not (MIN_WORDS <= wc <= MAX_WORDS):
                continue

            if not is_probably_english(content):
                continue

            if AI_CONTAMINATION_PATTERN.search(content):
                continue

            content_hash = hashlib.sha256(content.encode('utf-8', errors='ignore')).hexdigest()
            if content_hash in seen_hashes or content_hash in local_seen:
                continue
            local_seen.add(content_hash)

            results[period][category].append({
                'text': content,
                'timestamp': timestamp.isoformat(),
                'word_count': wc,
                'server_category': category,
                'author_id': hashlib.sha256(str(msg.get('author', {}).get('id', '')).encode()).hexdigest()[:16]
            })

    return results, local_seen

def curate_discord_corpus():
    logger.info("Starting Discord corpus curation")
    repo_id = "DiscordUnveiled/discord-unveiled"
    local_dir = "./discord_data"

    category_quotas = {
        'gaming': int(TARGET_MESSAGES_PER_PERIOD * 0.23),
        'technology': int(TARGET_MESSAGES_PER_PERIOD * 0.31),
        'social': int(TARGET_MESSAGES_PER_PERIOD * 0.28),
        'other': int(TARGET_MESSAGES_PER_PERIOD * 0.18)
    }

    logger.info("Downloading Discord Unveiled dataset")
    downloaded_path = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename="data.jsonl",
        local_dir=local_dir,
        local_dir_use_symlinks=False
    )

    seen_hashes = set()
    results = {period: {cat: [] for cat in SERVER_CATEGORIES.keys()} for period in ['pre_llm', 'post_llm']}

    with open(downloaded_path, 'r', encoding='utf-8') as f:
        server_buffer = []
        for line in tqdm(f, desc="Processing Discord servers"):
            try:
                server = json.loads(line)
                server_buffer.append(server)

                if len(server_buffer) >= BATCH_SIZE:
                    batch_results, local_seen = process_discord_server_batch(
                        server_buffer, seen_hashes, category_quotas
                    )

                    for period in ['pre_llm', 'post_llm']:
                        for cat in SERVER_CATEGORIES.keys():
                            results[period][cat].extend(batch_results[period][cat])

                    seen_hashes.update(local_seen)
                    server_buffer = []

                    all_satisfied = all(
                        len(results[period][cat]) >= category_quotas.get(cat, 0)
                        for period in ['pre_llm', 'post_llm']
                        for cat in SERVER_CATEGORIES.keys()
                    )
                    if all_satisfied:
                        break
            except:
                continue

    dfs = []
    for period in ['pre_llm', 'post_llm']:
        for cat in SERVER_CATEGORIES.keys():
            if results[period][cat]:
                df = pd.DataFrame(results[period][cat][:category_quotas.get(cat, 0)])
                df['source_genre'] = 'social'
                df['temporal_period'] = period
                dfs.append(df)

    final_df = pd.concat(dfs, ignore_index=True)
    logger.info(f"Discord corpus: {len(final_df)} messages collected")
    return final_df

class ArxivProcessor:
    def __init__(self):
        self.search_client = arxiv.Client(page_size=100, delay_seconds=3, num_retries=5)

    async def fetch_paper_text(self, session, paper_id):
        url = f"https://export.arxiv.org/e-print/{paper_id}"
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=30)) as response:
                if response.status == 200:
                    tar_bytes = await response.read()
                    return self.extract_from_tar(tar_bytes)
        except Exception as e:
            logger.debug(f"Failed to fetch {paper_id}: {e}")
        return None

    def extract_from_tar(self, tar_bytes):
        try:
            with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode='r:*') as tar:
                tex_files = [m for m in tar.getmembers() if m.name.endswith('.tex')]
                for member in tex_files:
                    f = tar.extractfile(member)
                    if f:
                        content = f.read().decode('utf-8', errors='ignore')
                        cleaned = self.clean_tex(content)
                        if len(cleaned.split()) >= MIN_WORDS:
                            return cleaned
        except:
            pass
        return None

    def clean_tex(self, tex_content):
        tex_content = re.sub(r'\\begin\{abstract\}.*?\\end\{abstract\}', '', tex_content, flags=re.DOTALL)
        tex_content = re.sub(r'\\begin\{document\}', '', tex_content)
        tex_content = re.sub(r'\\end\{document\}', '', tex_content)
        tex_content = re.sub(r'\\bibliography\{.*?\}', '', tex_content)
        tex_content = re.sub(r'\\cite\{.*?\}', '', tex_content)
        tex_content = re.sub(r'\\ref\{.*?\}', '', tex_content)
        tex_content = re.sub(r'\\label\{.*?\}', '', tex_content)
        tex_content = re.sub(r'\\begin\{equation\}.*?\\end\{equation\}', '', tex_content, flags=re.DOTALL)
        tex_content = re.sub(r'\\begin\{align.*?\}.*?\\end\{align.*?\}', '', tex_content, flags=re.DOTALL)
        tex_content = re.sub(r'\$\$.*?\$\$', '', tex_content, flags=re.DOTALL)
        tex_content = re.sub(r'\$.*?\$', '', tex_content)
        tex_content = re.sub(r'\\[a-zA-Z]+\{.*?\}', '', tex_content)
        tex_content = re.sub(r'\\[a-zA-Z]+', '', tex_content)
        tex_content = re.sub(r'%.*?\n', '\n', tex_content)
        tex_content = re.sub(r'[{}]', '', tex_content)
        tex_content = re.sub(r'\s+', ' ', tex_content)
        return tex_content.strip()

    async def process_papers(self, papers, period_label):
        async with aiohttp.ClientSession() as session:
            tasks = [self.fetch_paper_text(session, paper.entry_id.split('/')[-1]) for paper in papers]
            texts = await asyncio.gather(*tasks)

            results = []
            for paper, text in zip(papers, texts):
                if text:
                    results.append({
                        'text': text,
                        'timestamp': paper.published.isoformat(),
                        'word_count': len(text.split()),
                        'source_genre': 'formal',
                        'temporal_period': period_label,
                        'arxiv_id': paper.entry_id.split('/')[-1],
                        'author_id': hashlib.sha256(str(paper.authors[0]).encode()).hexdigest()[:16] if paper.authors else 'unknown'
                    })
            return results

    def collect_monthly_stratified(self, categories, start_date, end_date, min_per_month, period_label):
        logger.info(f"Collecting arXiv papers for {period_label}")

        current_date = start_date
        all_results = []

        while current_date < end_date:
            month_end = min(current_date + timedelta(days=30), end_date)

            query = f"cat:{categories[0]}"
            for cat in categories[1:]:
                query += f" OR cat:{cat}"

            search = arxiv.Search(
                query=query,
                max_results=min_per_month * 3,
                sort_by=arxiv.SortCriterion.SubmittedDate
            )

            papers_this_month = []
            for result in self.search_client.results(search):
                if current_date <= result.published <= month_end:
                    papers_this_month.append(result)
                if len(papers_this_month) >= min_per_month:
                    break

            month_results = asyncio.run(self.process_papers(papers_this_month, period_label))
            all_results.extend(month_results)

            logger.info(f"Collected {len(month_results)} papers for {current_date.strftime('%Y-%m')}")
            current_date = month_end
            time.sleep(2)

        return all_results

def curate_arxiv_corpus():
    processor = ArxivProcessor()
    categories = ['cs.CL', 'cs.AI', 'cs.LG', 'cs.HC']
    min_per_month = 50

    pre_results = processor.collect_monthly_stratified(
        categories, PRE_LLM_START, PRE_LLM_END, min_per_month, 'pre_llm'
    )

    post_results = processor.collect_monthly_stratified(
        categories, POST_LLM_START, POST_LLM_END, min_per_month, 'post_llm'
    )

    df = pd.concat([pd.DataFrame(pre_results), pd.DataFrame(post_results)], ignore_index=True)
    logger.info(f"arXiv corpus: {len(df)} papers collected")
    return df

def extract_text_from_html(html_content):
    try:
        soup = BeautifulSoup(html_content, 'html.parser')
        return soup.get_text(separator=' ', strip=True)
    except:
        return str(html_content)

def load_ai_reference_corpus():
    logger.info("Loading AI reference corpus")

    logger.info("Loading ShareGPT-90k")
    sharegpt = load_dataset("shareAI/ShareGPT-Chinese-English-90k", split="train")
    sharegpt_df = sharegpt.to_pandas()

    sharegpt_texts = []
    for conversations in tqdm(sharegpt_df['conversations'], desc="Processing ShareGPT"):
        if isinstance(conversations, list):
            for msg in conversations:
                if isinstance(msg, dict) and msg.get('from') == 'gpt':
                    text = extract_text_from_html(msg.get('value', ''))
                    if text and len(text.split()) >= MIN_WORDS:
                        try:
                            lang = detect(text)
                            if lang['lang'] == 'en' and lang['score'] > 0.9:
                                sharegpt_texts.append(text)
                        except:
                            continue

    logger.info("Loading Dolly-15k")
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    dolly_df = dolly.to_pandas()

    dolly_texts = []
    for response in tqdm(dolly_df['response'], desc="Processing Dolly"):
        if response and len(str(response).split()) >= MIN_WORDS:
            dolly_texts.append(str(response))

    ai_df = pd.DataFrame({
        'text': sharegpt_texts + dolly_texts,
        'source_genre': 'ai_reference',
        'temporal_period': 'n/a'
    })

    logger.info(f"AI reference corpus: {len(ai_df)} samples")
    return ai_df

class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=512):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze()
        }

def train_gpt2_prellm_judge(pre_llm_texts, output_dir='./gpt2_prellm_judge'):
    logger.info("Training GPT-2 Medium as Pre-LLM Judge")

    tokenizer = AutoTokenizer.from_pretrained('gpt2-medium')
    tokenizer.pad_token = tokenizer.eos_token

    model = GPT2LMHeadModel.from_pretrained('gpt2-medium')
    model.resize_token_embeddings(len(tokenizer))

    dataset = TextDataset(pre_llm_texts, tokenizer)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )

    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=config.gpt2_epochs,
        per_device_train_batch_size=config.gpt2_batch_size,
        gradient_accumulation_steps=config.gpt2_gradient_accumulation,
        learning_rate=config.gpt2_lr,
        weight_decay=0.01,
        warmup_steps=config.gpt2_warmup_steps,
        max_grad_norm=config.gpt2_max_grad_norm,
        logging_steps=100,
        save_steps=1000,
        save_total_limit=2,
        prediction_loss_only=True,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=4,
        report_to='none'
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator
    )

    logger.info("Starting GPT-2 training")
    trainer.train()

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(f"GPT-2 Pre-LLM Judge saved to {output_dir}")

    return model, tokenizer

def clean_text(text):
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def compute_sliding_ttr(text, window_size=150, overlap=75):
    tokens = [t.lower() for t in WORD_PATTERN.findall(text) if len(t) > 1]
    if len(tokens) < window_size:
        return len(set(tokens)) / len(tokens) if tokens else 0

    ttrs = []
    step = window_size - overlap
    for i in range(0, len(tokens) - window_size + 1, step):
        window = tokens[i:i + window_size]
        ttrs.append(len(set(window)) / len(window))

    return np.mean(ttrs) if ttrs else 0

def compute_stylometric_features(text, nlp):
    text = clean_text(text)
    doc = nlp(text)

    tokens = [token.text.lower() for token in doc if token.is_alpha]
    if not tokens:
        return None

    ttr = compute_sliding_ttr(text, config.ttr_window, config.ttr_overlap)

    sentences = list(doc.sents)
    sent_lengths = [len(list(sent)) for sent in sentences]
    mean_sent_len = np.mean(sent_lengths) if sent_lengths else 0
    std_sent_len = np.std(sent_lengths) if sent_lengths else 0

    try:
        readability = flesch_kincaid_grade(text)
    except:
        readability = 0

    first_person_pronouns = ['i', 'me', 'my', 'mine', 'we', 'us', 'our', 'ours']
    first_person_count = sum(1 for token in doc if token.text.lower() in first_person_pronouns)
    first_person_freq = first_person_count / len(tokens) if tokens else 0

    passive_count = sum(1 for token in doc if token.dep_ == 'nsubjpass')
    passive_ratio = passive_count / len(sentences) if sentences else 0

    punct_count = sum(1 for token in doc if token.is_punct)
    punct_density = punct_count / len(tokens) if tokens else 0

    return {
        'ttr': ttr,
        'mean_sent_len': mean_sent_len,
        'std_sent_len': std_sent_len,
        'readability_score': readability,
        'first_person_freq': first_person_freq,
        'passive_ratio': passive_ratio,
        'punct_density': punct_density
    }

def compute_perplexity_gap_batch(texts, pre_llm_model, pre_llm_tokenizer, current_model, current_tokenizer, device):
    pre_llm_model.eval()
    current_model.eval()

    gaps = []

    for text in texts:
        char_count = len(text)
        if char_count == 0:
            gaps.append(0)
            continue

        pre_inputs = pre_llm_tokenizer(text, return_tensors='pt', truncation=True, max_length=512).to(device)
        curr_inputs = current_tokenizer(text, return_tensors='pt', truncation=True, max_length=2048).to(device)

        with torch.no_grad():
            try:
                pre_outputs = pre_llm_model(**pre_inputs, labels=pre_inputs['input_ids'])
                curr_outputs = current_model(**curr_inputs, labels=curr_inputs['input_ids'])

                pre_loss_normalized = pre_outputs.loss.item() / char_count
                curr_loss_normalized = curr_outputs.loss.item() / char_count

                gap = pre_loss_normalized - curr_loss_normalized
                gaps.append(gap)
            except:
                gaps.append(0)

    return gaps

def build_topic_model(texts, n_topics=100):
    logger.info(f"Building {n_topics}-topic model for residualization")

    vectorizer = TfidfVectorizer(
        max_features=10000,
        min_df=5,
        max_df=0.8,
        ngram_range=(1, 2)
    )

    tfidf_matrix = vectorizer.fit_transform(texts)

    nmf = NMF(
        n_components=n_topics,
        random_state=config.random_seed,
        init='nndsvda',
        max_iter=500
    )

    topic_distributions = nmf.fit_transform(tfidf_matrix)

    logger.info("Topic model built")
    return topic_distributions, vectorizer, nmf

def compute_ai_topic_share(text):
    text_lower = text.lower()
    keyword_count = sum(1 for keyword in AI_TOPIC_KEYWORDS if keyword in text_lower)
    words = text_lower.split()
    return keyword_count / len(words) if words else 0

def extract_all_features(df, nlp, pre_llm_model, pre_llm_tokenizer, current_model, current_tokenizer, device):
    logger.info("Extracting stylometric features")

    feature_records = []
    for text in tqdm(df['text'], desc="Stylometric features"):
        features = compute_stylometric_features(text, nlp)
        feature_records.append(features if features else {})

    for key in ['ttr', 'mean_sent_len', 'std_sent_len', 'readability_score', 'first_person_freq', 'passive_ratio', 'punct_density']:
        df[key] = [r.get(key, 0) for r in feature_records]

    logger.info("Computing perplexity gaps")
    batch_size = config.perplexity_batch_size
    all_gaps = []
    for i in tqdm(range(0, len(df), batch_size), desc="Perplexity gaps"):
        batch_texts = df['text'].iloc[i:i+batch_size].tolist()
        batch_gaps = compute_perplexity_gap_batch(
            batch_texts, pre_llm_model, pre_llm_tokenizer,
            current_model, current_tokenizer, device
        )
        all_gaps.extend(batch_gaps)

    df['perplexity_gap'] = all_gaps

    logger.info("Computing AI topic share")
    df['ai_topic_share'] = df['text'].apply(compute_ai_topic_share)

    logger.info("Building topic model for residualization")
    topic_distributions, vectorizer, nmf = build_topic_model(df['text'].tolist(), config.n_topics)

    for i in range(config.n_topics):
        df[f'topic_{i}'] = topic_distributions[:, i]

    return df, vectorizer, nmf

def apply_within_author_zscore(df):
    logger.info("Applying within-author z-scoring")

    features = ['ttr', 'mean_sent_len', 'std_sent_len', 'readability_score',
                'first_person_freq', 'passive_ratio', 'punct_density', 'perplexity_gap']

    df['timestamp'] = pd.to_datetime(df['timestamp'])

    for feature in features:
        df[f'{feature}_zscore'] = 0.0

    for author_id in tqdm(df['author_id'].unique(), desc="Within-author z-scoring"):
        author_mask = df['author_id'] == author_id
        author_data = df[author_mask]

        boundary_idx = author_data['timestamp'] < LLM_BOUNDARY

        for feature in features:
            author_values = author_data[feature].values
            mean_val = np.mean(author_values[boundary_idx]) if boundary_idx.sum() > 0 else np.mean(author_values)
            std_val = np.std(author_values[boundary_idx]) if boundary_idx.sum() > 0 else np.std(author_values)

            if std_val > 0:
                zscores = (author_values - mean_val) / std_val
                df.loc[author_mask, f'{feature}_zscore'] = zscores

    return df

def compute_fixed_effects_model(df):
    logger.info("Computing fixed effects model with statistical controls")

    df['post_llm'] = (df['temporal_period'] == 'post_llm').astype(int)
    df['text_length'] = df['text'].apply(lambda x: len(x.split()))

    features = ['perplexity_gap', 'ttr', 'readability_score', 'passive_ratio']
    results = {}

    for feature in features:
        y = df[feature].values

        X = pd.DataFrame({
            'post_llm': df['post_llm'],
            'text_length': df['text_length']
        })

        if 'server_category' in df.columns:
            category_dummies = pd.get_dummies(df['server_category'], prefix='cat', drop_first=True)
            X = pd.concat([X, category_dummies], axis=1)

        if 'author_id' in df.columns:
            author_dummies = pd.get_dummies(df['author_id'], prefix='author', drop_first=True)
            X = pd.concat([X, author_dummies.iloc[:, :50]], axis=1)

        X = add_constant(X)

        model = OLS(y, X).fit(cov_type='HC3')

        results[feature] = {
            'coef': model.params.get('post_llm', 0),
            'se': model.bse.get('post_llm', 0),
            'pvalue': model.pvalues.get('post_llm', 1),
            'rsquared': model.rsquared
        }

        logger.info(f"{feature}: coef={results[feature]['coef']:.4f}, p={results[feature]['pvalue']:.4f}")

    pvalues = [r['pvalue'] for r in results.values()]
    rejected, pvals_corrected = fdrcorrection(pvalues, alpha=0.05)

    for i, feature in enumerate(features):
        results[feature]['pvalue_corrected'] = pvals_corrected[i]
        results[feature]['significant'] = rejected[i]

    return results

def detect_changepoints(df, feature, genre):
    logger.info(f"Detecting changepoints for {feature} in {genre}")

    df_genre = df[df['source_genre'] == genre].copy()
    df_genre['timestamp'] = pd.to_datetime(df_genre['timestamp'])
    df_genre = df_genre.sort_values('timestamp')

    ts_monthly = df_genre.set_index('timestamp')[feature].resample('M').mean().dropna()
    ts_quarterly = df_genre.set_index('timestamp')[feature].resample('Q').mean().dropna()

    signal = ts_quarterly.values

    if len(signal) < 5:
        logger.warning(f"Insufficient data for changepoint detection in {genre}")
        return ts_quarterly, []

    algo = rpt.Pelt(model="rbf", min_size=1, jump=2).fit(signal)
    penalty = config.pelt_penalty * np.log(len(signal))
    breakpoints = algo.predict(pen=penalty)

    logger.info(f"Detected {len(breakpoints)} changepoints for {feature} in {genre}")
    return ts_quarterly, breakpoints

def compute_author_change_vectors(df):
    logger.info("Computing author-level change vectors")

    features = ['ttr', 'mean_sent_len', 'readability_score', 'first_person_freq',
                'passive_ratio', 'punct_density', 'perplexity_gap']

    authors = df[df['author_id'].notna()]['author_id'].unique()
    change_vectors = []

    for author in tqdm(authors, desc="Author change vectors"):
        pre = df[(df['author_id'] == author) & (df['temporal_period'] == 'pre_llm')]
        post = df[(df['author_id'] == author) & (df['temporal_period'] == 'post_llm')]

        if len(pre) < 10 or len(post) < 10:
            continue

        pre_mean = pre[features].mean()
        post_mean = post[features].mean()
        delta = post_mean - pre_mean

        ai_topic_delta = post['ai_topic_share'].mean() - pre['ai_topic_share'].mean()

        change_vectors.append({
            'author_id': author,
            **{f'delta_{f}': delta[f] for f in features},
            'delta_ai_topic_share': ai_topic_delta,
            'pre_samples': len(pre),
            'post_samples': len(post)
        })

    logger.info(f"Computed change vectors for {len(change_vectors)} authors")
    return pd.DataFrame(change_vectors)

def cluster_authors_hdbscan(change_vectors_df):
    logger.info("Clustering authors with HDBSCAN")

    features = [c for c in change_vectors_df.columns if c.startswith('delta_') and c != 'delta_ai_topic_share']
    X = change_vectors_df[features].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=config.hdbscan_min_cluster_size,
        min_samples=config.hdbscan_min_samples,
        metric='euclidean',
        cluster_selection_method='eom',
        alpha=1.0
    )

    labels = clusterer.fit_predict(X_scaled)
    change_vectors_df['cluster'] = labels

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)

    logger.info(f"Found {n_clusters} clusters, {n_noise} noise points")

    return change_vectors_df, clusterer, X_scaled, labels

def compute_clustering_metrics(X_scaled, labels):
    logger.info("Computing clustering validation metrics")

    valid_mask = labels != -1
    X_valid = X_scaled[valid_mask]
    labels_valid = labels[valid_mask]

    if len(set(labels_valid)) < 2:
        logger.warning("Insufficient clusters for metrics")
        return {}

    silhouette = silhouette_score(X_valid, labels_valid)
    davies_bouldin = davies_bouldin_score(X_valid, labels_valid)

    metrics = {
        'silhouette': silhouette,
        'davies_bouldin': davies_bouldin,
        'n_clusters': len(set(labels_valid)),
        'n_noise': list(labels).count(-1),
        'noise_ratio': list(labels).count(-1) / len(labels)
    }

    logger.info(f"Silhouette: {silhouette:.3f}, Davies-Bouldin: {davies_bouldin:.3f}")
    return metrics

def bootstrap_clustering_validation(change_vectors_df, n_iterations=1000):
    logger.info(f"Bootstrap validation with {n_iterations} iterations")

    features = [c for c in change_vectors_df.columns if c.startswith('delta_') and c != 'delta_ai_topic_share']

    original_labels = change_vectors_df['cluster'].values
    ari_scores = []
    silhouette_scores = []

    for i in tqdm(range(n_iterations), desc="Bootstrap iterations"):
        sample_idx = np.random.choice(len(change_vectors_df), size=int(len(change_vectors_df) * 0.8), replace=True)
        sample_df = change_vectors_df.iloc[sample_idx]

        X_sample = sample_df[features].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_sample)

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=config.hdbscan_min_cluster_size,
            min_samples=config.hdbscan_min_samples,
            metric='euclidean'
        )
        labels_sample = clusterer.fit_predict(X_scaled)

        valid_mask = (labels_sample != -1) & (original_labels[sample_idx] != -1)
        if valid_mask.sum() > 10:
            ari = adjusted_rand_score(original_labels[sample_idx][valid_mask], labels_sample[valid_mask])
            ari_scores.append(ari)

            if len(set(labels_sample[valid_mask])) > 1:
                sil = silhouette_score(X_scaled[valid_mask], labels_sample[valid_mask])
                silhouette_scores.append(sil)

    results = {
        'ari_mean': np.mean(ari_scores),
        'ari_std': np.std(ari_scores),
        'ari_ci_lower': np.percentile(ari_scores, 2.5),
        'ari_ci_upper': np.percentile(ari_scores, 97.5),
        'silhouette_mean': np.mean(silhouette_scores),
        'silhouette_ci_lower': np.percentile(silhouette_scores, 2.5),
        'silhouette_ci_upper': np.percentile(silhouette_scores, 97.5)
    }

    logger.info(f"Bootstrap ARI: {results['ari_mean']:.3f} (95% CI: {results['ari_ci_lower']:.3f}-{results['ari_ci_upper']:.3f})")
    logger.info(f"Bootstrap Silhouette: {results['silhouette_mean']:.3f} (95% CI: {results['silhouette_ci_lower']:.3f}-{results['silhouette_ci_upper']:.3f})")

    return results

def cross_validate_clustering(change_vectors_df, n_folds=5):
    logger.info(f"{n_folds}-fold cross-validation")

    features = [c for c in change_vectors_df.columns if c.startswith('delta_') and c != 'delta_ai_topic_share']
    X = change_vectors_df[features].values

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=config.random_seed)

    pseudo_labels = change_vectors_df['cluster'].values
    pseudo_labels[pseudo_labels == -1] = max(pseudo_labels) + 1

    consistency_scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, pseudo_labels)):
        X_train, X_val = X[train_idx], X[val_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=config.hdbscan_min_cluster_size,
            min_samples=config.hdbscan_min_samples,
            metric='euclidean'
        )
        labels_train = clusterer.fit_predict(X_train_scaled)
        labels_val = clusterer.fit_predict(X_val_scaled)

        train_valid = labels_train != -1
        val_valid = labels_val != -1

        if train_valid.sum() > 10 and val_valid.sum() > 10:
            consistency = adjusted_rand_score(
                pseudo_labels[train_idx][train_valid],
                labels_train[train_valid]
            )
            consistency_scores.append(consistency)

    cv_mean = np.mean(consistency_scores)
    cv_std = np.std(consistency_scores)

    logger.info(f"Cross-validation consistency: {cv_mean:.3f} ± {cv_std:.3f}")
    return {'cv_mean': cv_mean, 'cv_std': cv_std, 'scores': consistency_scores}

def test_temporal_stability(df, change_vectors_df):
    logger.info("Testing temporal stability of archetypes")

    alternative_boundaries = [
        datetime(2022, 11, 15),
        datetime(2022, 11, 23),
        datetime(2022, 12, 7),
        datetime(2022, 12, 15)
    ]

    original_labels = change_vectors_df['cluster'].values
    stability_scores = []

    for boundary in alternative_boundaries:
        df_temp = df.copy()
        df_temp['temporal_period_alt'] = df_temp['timestamp'].apply(
            lambda x: 'pre_llm' if pd.to_datetime(x) < boundary else 'post_llm'
        )

        temp_vectors = compute_author_change_vectors(df_temp)

        common_authors = set(change_vectors_df['author_id']).intersection(set(temp_vectors['author_id']))

        if len(common_authors) < 50:
            continue

        original_subset = change_vectors_df[change_vectors_df['author_id'].isin(common_authors)]
        temp_subset = temp_vectors[temp_vectors['author_id'].isin(common_authors)]

        features = [c for c in temp_subset.columns if c.startswith('delta_')]
        X = temp_subset[features].values
        X_scaled = StandardScaler().fit_transform(X)

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=config.hdbscan_min_cluster_size,
            min_samples=config.hdbscan_min_samples,
            metric='euclidean'
        )
        labels_temp = clusterer.fit_predict(X_scaled)

        valid_mask = (original_subset['cluster'].values != -1) & (labels_temp != -1)
        if valid_mask.sum() > 10:
            ari = adjusted_rand_score(
                original_subset['cluster'].values[valid_mask],
                labels_temp[valid_mask]
            )
            stability_scores.append(ari)

    stability_mean = np.mean(stability_scores) if stability_scores else 0
    logger.info(f"Temporal stability (ARI across boundaries): {stability_mean:.3f}")

    return {'stability_mean': stability_mean, 'scores': stability_scores}

def save_results(df, change_vectors_df, metrics, output_dir='./results'):
    os.makedirs(output_dir, exist_ok=True)

    logger.info(f"Saving results to {output_dir}")

    df.to_csv(f'{output_dir}/full_corpus_with_features.csv', index=False)
    change_vectors_df.to_csv(f'{output_dir}/author_change_vectors.csv', index=False)

    with open(f'{output_dir}/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2, default=str)

    logger.info("Results saved")

def main():
    logger.info("=" * 80)
    logger.info("PHASE 1: CORPUS CURATION")
    logger.info("=" * 80)

    discord_df = curate_discord_corpus()
    arxiv_df = curate_arxiv_corpus()
    ai_df = load_ai_reference_corpus()

    full_df = pd.concat([discord_df, arxiv_df, ai_df], ignore_index=True)
    logger.info(f"Total corpus size: {len(full_df)} documents")

    logger.info("=" * 80)
    logger.info("PHASE 2: MODEL TRAINING")
    logger.info("=" * 80)

    pre_llm_texts = full_df[full_df['temporal_period'] == 'pre_llm']['text'].tolist()

    if os.path.exists('./gpt2_prellm_judge'):
        logger.info("Loading pre-trained GPT-2 Pre-LLM Judge")
        pre_llm_model = GPT2LMHeadModel.from_pretrained('./gpt2_prellm_judge').to(config.device)
        pre_llm_tokenizer = AutoTokenizer.from_pretrained('./gpt2_prellm_judge')
    else:
        pre_llm_model, pre_llm_tokenizer = train_gpt2_prellm_judge(pre_llm_texts)

    logger.info("Loading Llama-3-8B-base")
    current_tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-3-8B')
    current_model = AutoModelForCausalLM.from_pretrained('meta-llama/Llama-3-8B').to(config.device)

    logger.info("=" * 80)
    logger.info("PHASE 3: FEATURE ENGINEERING")
    logger.info("=" * 80)

    nlp = spacy.load('en_core_web_lg')

    full_df, vectorizer, nmf = extract_all_features(
        full_df, nlp, pre_llm_model, pre_llm_tokenizer,
        current_model, current_tokenizer, config.device
    )

    if 'author_id' in full_df.columns:
        full_df = apply_within_author_zscore(full_df)

    logger.info("=" * 80)
    logger.info("PHASE 4: STATISTICAL ANALYSIS")
    logger.info("=" * 80)

    fixed_effects_results = compute_fixed_effects_model(full_df)

    changepoint_results = {}
    for feature in ['ai_topic_share', 'perplexity_gap']:
        for genre in ['social', 'formal']:
            ts, breakpoints = detect_changepoints(full_df, feature, genre)
            changepoint_results[f'{genre}_{feature}'] = {
                'breakpoints': breakpoints,
                'n_breakpoints': len(breakpoints)
            }

    logger.info("=" * 80)
    logger.info("PHASE 5: AUTHOR CLUSTERING")
    logger.info("=" * 80)

    change_vectors_df = compute_author_change_vectors(full_df)

    if len(change_vectors_df) < 50:
        logger.warning("Insufficient authors for clustering analysis")
        return

    change_vectors_df, clusterer, X_scaled, labels = cluster_authors_hdbscan(change_vectors_df)

    logger.info("=" * 80)
    logger.info("PHASE 6: VALIDATION")
    logger.info("=" * 80)

    clustering_metrics = compute_clustering_metrics(X_scaled, labels)
    bootstrap_results = bootstrap_clustering_validation(change_vectors_df, config.bootstrap_iterations)
    cv_results = cross_validate_clustering(change_vectors_df, config.cross_val_folds)
    stability_results = test_temporal_stability(full_df, change_vectors_df)

    logger.info("=" * 80)
    logger.info("PHASE 7: RESULTS COMPILATION")
    logger.info("=" * 80)

    all_metrics = {
        'corpus_stats': {
            'total_documents': len(full_df),
            'pre_llm': len(full_df[full_df['temporal_period'] == 'pre_llm']),
            'post_llm': len(full_df[full_df['temporal_period'] == 'post_llm']),
            'social': len(full_df[full_df['source_genre'] == 'social']),
            'formal': len(full_df[full_df['source_genre'] == 'formal']),
            'ai_reference': len(full_df[full_df['source_genre'] == 'ai_reference'])
        },
        'fixed_effects': fixed_effects_results,
        'changepoints': changepoint_results,
        'clustering': clustering_metrics,
        'bootstrap': bootstrap_results,
        'cross_validation': cv_results,
        'temporal_stability': stability_results
    }

    save_results(full_df, change_vectors_df, all_metrics)

    logger.info("=" * 80)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 80)

    logger.info("\nKey Findings:")
    logger.info(f"Total authors analyzed: {len(change_vectors_df)}")
    logger.info(f"Clusters identified: {clustering_metrics.get('n_clusters', 0)}")
    logger.info(f"Clustering quality (Silhouette): {clustering_metrics.get('silhouette', 0):.3f}")
    logger.info(f"Bootstrap robustness (ARI): {bootstrap_results.get('ari_mean', 0):.3f}")
    logger.info(f"Temporal stability: {stability_results.get('stability_mean', 0):.3f}")

if __name__ == "__main__":
    main()
