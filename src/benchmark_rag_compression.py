#!/usr/bin/env python3
"""
RAG Compression Benchmark

Tests how well compressed text performs for RAG question-answering:
1. Loads RAG training data (content.txt + qa.json)
2. Compresses content using MLM word removal at various thresholds
3. Asks GPT-4o-mini questions on original vs compressed content
4. Uses GPT-4o to score answer quality (0-10 scale)
5. Calculates quality retention vs token savings

Usage:
    python src/benchmark_rag_compression.py rag-training-data/coffee-brewing-science
    python src/benchmark_rag_compression.py rag-training-data/coffee-brewing-science --thresholds 0.9 0.7 0.5 0.3 0.1
"""

import argparse
import json
import os
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import spacy
import torch
from transformers import RobertaForMaskedLM, RobertaTokenizer
import tiktoken
from openai import OpenAI
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import sys
import sqlite3
from queue import Queue
import threading

# Load environment variables
load_dotenv()


def init_database(db_path: Path):
    """Initialize SQLite database with schema"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Topics table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS topics (
            topic TEXT PRIMARY KEY,
            content_length INTEGER,
            original_tokens INTEGER,
            original_content TEXT,
            total_questions INTEGER,
            timestamp TEXT
        )
    """)

    # Results table - one row per topic-threshold combination
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT NOT NULL,
            threshold REAL NOT NULL,
            compressed_content TEXT,
            original_tokens INTEGER,
            compressed_tokens INTEGER,
            token_reduction_pct REAL,
            char_reduction_pct REAL,
            avg_score REAL,
            correct_count INTEGER,
            partial_correct_count INTEGER,
            incorrect_count INTEGER,
            total_questions INTEGER,
            timestamp TEXT,
            UNIQUE(topic, threshold)
        )
    """)

    # Questions table - detailed results for each question
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT NOT NULL,
            threshold REAL NOT NULL,
            question TEXT NOT NULL,
            expected_answer TEXT,
            actual_answer TEXT,
            correct BOOLEAN,
            corrected BOOLEAN,
            explanation TEXT,
            difficulty TEXT,
            type TEXT,
            timestamp TEXT
        )
    """)

    # Metadata table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT
        )
    """)

    conn.commit()
    return conn


def save_topic_metadata(conn: sqlite3.Connection, topic: str, content_length: int,
                        original_tokens: int, original_content: str, total_questions: int):
    """Save topic metadata"""
    cursor = conn.cursor()
    cursor.execute("""
        INSERT OR REPLACE INTO topics
        (topic, content_length, original_tokens, original_content, total_questions, timestamp)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (topic, content_length, original_tokens, original_content, total_questions,
          time.strftime('%Y-%m-%d %H:%M:%S')))
    conn.commit()


def save_compressed_result(conn: sqlite3.Connection, topic: str, threshold: float,
                           compressed_content: str, original_tokens: int, compressed_tokens: int,
                           token_reduction: float, char_reduction: float,
                           avg_score: float, correct_count: int, partial_correct_count: int,
                           incorrect_count: int, total_questions: int,
                           questions: List[Dict]):
    """Save compressed content results"""
    cursor = conn.cursor()

    # Save summary result
    cursor.execute("""
        INSERT OR REPLACE INTO results
        (topic, threshold, compressed_content, original_tokens, compressed_tokens,
         token_reduction_pct, char_reduction_pct, avg_score,
         correct_count, partial_correct_count, incorrect_count, total_questions, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (topic, threshold, compressed_content, original_tokens, compressed_tokens,
          token_reduction, char_reduction, avg_score,
          correct_count, partial_correct_count, incorrect_count, total_questions,
          time.strftime('%Y-%m-%d %H:%M:%S')))

    # Save detailed questions
    for q in questions:
        cursor.execute("""
            INSERT INTO questions
            (topic, threshold, question, expected_answer, actual_answer,
             correct, corrected, explanation, difficulty, type, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (topic, threshold, q['question'], q['expected_answer'], q['actual_answer'],
              q['correct'], q.get('corrected', False), q['explanation'],
              q.get('difficulty', 'unknown'), q.get('type', 'unknown'),
              time.strftime('%Y-%m-%d %H:%M:%S')))

    conn.commit()


def update_metadata(conn: sqlite3.Connection, key: str, value: str):
    """Update metadata key-value pair"""
    cursor = conn.cursor()
    cursor.execute("INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)", (key, value))
    conn.commit()


def database_writer_thread(db_path: Path, write_queue: Queue, stop_event: threading.Event):
    """
    Dedicated thread for writing to database.
    Pulls items from queue and writes them to SQLite.
    """
    conn = sqlite3.connect(db_path)

    while not stop_event.is_set() or not write_queue.empty():
        try:
            # Get item from queue with timeout to check stop_event
            item = write_queue.get(timeout=0.5)

            if item is None:  # Poison pill
                break

            item_type = item.get('type')

            if item_type == 'metadata':
                update_metadata(conn, item['key'], item['value'])

            elif item_type == 'topic_metadata':
                save_topic_metadata(conn, item['topic'], item['content_length'],
                                   item['original_tokens'], item['original_content'],
                                   item['total_questions'])

            elif item_type == 'compressed_result':
                save_compressed_result(conn, item['topic'], item['threshold'],
                                      item['compressed_content'], item['original_tokens'],
                                      item['compressed_tokens'], item['token_reduction'],
                                      item['char_reduction'], item['avg_score'],
                                      item['correct_count'], item['partial_correct_count'],
                                      item['incorrect_count'], item['total_questions'],
                                      item['questions'])

            write_queue.task_done()

        except Exception as e:
            # Timeout or error - continue
            if not isinstance(e, Exception) or 'Empty' not in str(type(e)):
                print(f"\nDB Writer Error: {e}")
            continue

    conn.close()


def load_models(quiet=False):
    """Load all required models"""
    if not quiet:
        print("Loading models...", end='', flush=True)

    # Suppress transformers warnings during loading
    import warnings
    from transformers import logging as transformers_logging
    transformers_logging.set_verbosity_error()
    warnings.filterwarnings('ignore')

    # RoBERTa for MLM predictions
    roberta_tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    roberta_model = RobertaForMaskedLM.from_pretrained('roberta-base')
    roberta_model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    roberta_model = roberta_model.to(device)

    # spaCy for tokenization
    nlp = spacy.load('en_core_web_sm')

    # tiktoken for token counting
    tokenizer = tiktoken.encoding_for_model("gpt-4")

    # OpenAI client
    client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

    if not quiet:
        print("\rModels loaded successfully" + " " * 20)

    return roberta_model, roberta_tokenizer, device, nlp, tokenizer, client


def load_rag_data(data_dir: Path, quiet=False) -> Tuple[str, List[Dict], Dict]:
    """Load RAG training data from directory"""
    content_path = data_dir / 'content.txt'
    qa_path = data_dir / 'qa.json'
    metadata_path = data_dir / 'metadata.json'

    with open(content_path, 'r', encoding='utf-8') as f:
        content = f.read().strip()

    with open(qa_path, 'r', encoding='utf-8') as f:
        qa_pairs = json.load(f)

    # Load metadata if available
    metadata = None
    if metadata_path.exists():
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

    return content, qa_pairs, metadata


def get_mlm_probability(model, tokenizer, device, sentence, word_idx):
    """Get MLM probability for a specific word in context"""
    words = sentence.split()
    if word_idx >= len(words):
        return 0.0

    # Mask the target word
    masked_sentence = ' '.join(words[:word_idx] + ['<mask>'] + words[word_idx+1:])

    # Tokenize
    inputs = tokenizer(masked_sentence, return_tensors='pt', truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Get predictions
    with torch.no_grad():
        outputs = model(**inputs)
        predictions = outputs.logits

    # Find mask token position
    mask_token_index = (inputs['input_ids'] == tokenizer.mask_token_id).nonzero(as_tuple=True)[1]

    if len(mask_token_index) == 0:
        return 0.0

    # Get probabilities for the masked position
    mask_token_logits = predictions[0, mask_token_index[0]]
    probs = torch.nn.functional.softmax(mask_token_logits, dim=0)

    # Get probability of the actual word
    actual_word_tokens = tokenizer.encode(words[word_idx], add_special_tokens=False)
    if len(actual_word_tokens) > 0:
        actual_word_id = actual_word_tokens[0]
        probability = probs[actual_word_id].item()
        return probability

    return 0.0


def compress_text(text: str, roberta_model, roberta_tokenizer, device, nlp, threshold: float, protect_ner: bool = True) -> str:
    """
    Compress text by removing words with probability >= threshold

    Args:
        threshold: Probability threshold - remove words with P >= this value
        protect_ner: If True, never remove named entities (PERSON, ORG, GPE, DATE, etc.)
                     and compound nouns (e.g., "calcium" in "calcium carbonate")
    """
    # Protected NER labels - these carry important factual information
    PROTECTED_NER = {'PERSON', 'ORG', 'GPE', 'DATE', 'MONEY', 'PERCENT',
                     'TIME', 'QUANTITY', 'CARDINAL', 'ORDINAL', 'LOC', 'FAC'}

    # Split into sentences for better MLM context
    doc = nlp(text)
    sentences = [sent.text.strip() for sent in doc.sents]

    # Track protected word positions (from NER and compound nouns)
    protected_positions = set()

    # Collect all word probabilities across all sentences with their positions
    all_word_probs = []

    for sent_idx, sentence in enumerate(sentences):
        # Parse sentence
        sent_doc = nlp(sentence)
        words = [token.text for token in sent_doc if not token.is_punct and not token.is_space]

        if len(words) == 0:
            continue

        # If protection enabled, find protected positions
        if protect_ner:
            word_tokens = [token for token in sent_doc if not token.is_punct and not token.is_space]

            # Protect named entities
            for ent in sent_doc.ents:
                if ent.label_ in PROTECTED_NER:
                    # Find which word indices overlap with this entity
                    for word_idx, token in enumerate(word_tokens):
                        if token.idx >= ent.start_char and token.idx < ent.end_char:
                            protected_positions.add((sent_idx, word_idx))
                        elif token.idx + len(token.text) > ent.start_char and token.idx < ent.end_char:
                            protected_positions.add((sent_idx, word_idx))

            # Protect compound nouns (e.g., "calcium" in "calcium carbonate")
            for word_idx, token in enumerate(word_tokens):
                # Protect tokens that are compound modifiers
                if token.dep_ == 'compound':
                    protected_positions.add((sent_idx, word_idx))
                # Also protect the head of compound nouns
                if any(child.dep_ == 'compound' for child in token.children):
                    protected_positions.add((sent_idx, word_idx))

        # Get MLM probabilities for each word in this sentence
        for word_idx, word in enumerate(words):
            prob = get_mlm_probability(roberta_model, roberta_tokenizer, device, sentence, word_idx)
            all_word_probs.append((prob, sent_idx, word_idx, word))

    # Sort by probability (highest = most predictable = most removable)
    all_word_probs.sort(reverse=True, key=lambda x: x[0])

    # Select words above threshold to remove
    words_to_remove = set()
    for prob, sent_idx, word_idx, word in all_word_probs:
        if prob < threshold:
            continue
        # Skip if this is a protected NER position
        if protect_ner and (sent_idx, word_idx) in protected_positions:
            continue
        words_to_remove.add((sent_idx, word_idx))

    # Reconstruct sentences without removed words
    compressed_sentences = []
    for sent_idx, sentence in enumerate(sentences):
        sent_doc = nlp(sentence)
        words = [token.text for token in sent_doc if not token.is_punct and not token.is_space]

        if len(words) == 0:
            compressed_sentences.append(sentence)
            continue

        # Keep words that are not in the removal set
        remaining_words = [w for word_idx, w in enumerate(words)
                          if (sent_idx, word_idx) not in words_to_remove]

        if len(remaining_words) == 0:
            # Keep at least the first few words
            remaining_words = words[:min(3, len(words))]

        compressed_sentences.append(' '.join(remaining_words))

    return ' '.join(compressed_sentences)


def ask_question(client, context: str, question: str) -> str:
    """Ask GPT-5.1 a question based on context"""
    response = client.chat.completions.create(
        model="gpt-5.1",
        messages=[
            {"role": "system", "content": """You are a question-answering assistant that provides straightforward, direct answers.

CRITICAL RULES - READ CAREFULLY:

1. **ANSWER FROM TEXT ONLY**: Answer using ONLY the provided context
   - NO external knowledge or information not in the context
   - If the answer is not in the text, respond: "I cannot answer this question based on the provided text."

2. **STRAIGHTFORWARD ANSWERS**: Keep answers simple and direct
   - NO overcomplicated explanations
   - NO adding extra context not in the text
   - Just answer the question directly using what's stated

3. **DIRECT FROM CONTENT**: Take answers directly from the context
   - Quote or paraphrase EXACTLY what the text says
   - 1-3 sentences maximum (unless the question requires more detail from the text)
   - DO NOT add facts, explanations, or interpretations beyond what's written

4. **WHAT YOU CAN DO**:
   - Infer obvious context (pronouns, clear implications from the text)
   - Use information explicitly stated in the context
   - Combine related information from different parts of the text

5. **WHAT YOU CANNOT DO**:
   - Add external knowledge
   - Interpret or elaborate beyond what's stated
   - Include information not present in the context

Remember: Straightforward answers using ONLY the context. No overcomplicated responses."""},
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"}
        ],
        temperature=0.1,
        max_completion_tokens=400
    )

    return response.choices[0].message.content.strip()


def score_answer(client, question: str, expected_answer: str, actual_answer: str) -> Tuple[bool, str]:
    """
    Use GPT-5.1 to evaluate if the actual answer correctly answers the question
    Returns: (correct: bool, explanation: str)
    """
    response = client.chat.completions.create(
        model="gpt-5.1",
        messages=[
            {"role": "system", "content": "You are an expert evaluator. Determine if the actual answer correctly answers the question based on the expected answer. The actual answer doesn't need to be word-for-word identical, but must contain the key information and be factually correct.\n\nRespond in JSON format: {\"correct\": true/false, \"explanation\": \"<brief explanation>\"}"},
            {"role": "user", "content": f"Question: {question}\n\nExpected Answer: {expected_answer}\n\nActual Answer: {actual_answer}\n\nDoes the actual answer correctly answer the question?"}
        ],
        temperature=0.1,
        max_completion_tokens=200,
        response_format={"type": "json_object"}
    )

    result = json.loads(response.choices[0].message.content)
    return bool(result['correct']), result['explanation']


def validate_incorrect_answer(client, compressed_context: str, question: str,
                              actual_answer: str, expected_answer: str,
                              initial_explanation: str) -> Tuple[bool, str]:
    """
    Secondary validation: Check if the answer could have been correct given the compressed context.

    This helps identify false negatives where:
    - The compressed context has enough information
    - The answer is reasonable given that context
    - But it doesn't match the expected answer perfectly

    Returns: (should_be_correct: bool, explanation: str)
    """
    response = client.chat.completions.create(
        model="gpt-5.1",
        messages=[
            {"role": "system", "content": """You are an expert evaluator analyzing whether compressed context preserved enough information.

Your task: Determine if the compressed context contains enough information to answer the question correctly, regardless of whether the AI actually used it correctly.

We are testing COMPRESSION QUALITY, not AI performance.

Consider:
1. Does the compressed context contain the key information needed to answer the question?
2. Could someone answer the question correctly based on the compressed context?
3. Is the information present but the AI failed to use it, or is the information actually missing?

CRITICAL LOGIC:
- If compressed context HAS the information needed → Mark as CORRECT (compression preserved the info, even if AI didn't use it well)
- If compressed context is MISSING key information → Keep as INCORRECT (compression failed - lost necessary info)

Examples:
- Context has "47 participants" but AI said "many participants" → CORRECT (compression preserved the number)
- Context missing the number entirely → INCORRECT (compression lost key info)

Respond in JSON format: {"should_be_correct": true/false, "explanation": "<brief explanation of what info is present/missing>"}"""},
            {"role": "user", "content": f"""Compressed Context:
{compressed_context}

Question: {question}

Expected Answer: {expected_answer}

AI's Answer: {actual_answer}

Initial Assessment: The answer was deemed incorrect because: {initial_explanation}

Based ONLY on the compressed context above, could the AI have answered this question correctly? Is the issue with the compressed context (missing information) or with the answer itself?"""}
        ],
        temperature=0.1,
        max_completion_tokens=300,
        response_format={"type": "json_object"}
    )

    result = json.loads(response.choices[0].message.content)
    return bool(result['should_be_correct']), result['explanation']


def process_question(client, context: str, qa: Dict) -> Dict:
    """Process a single question (for parallel execution)"""
    answer = ask_question(client, context, qa['question'])
    correct, explanation = score_answer(client, qa['question'], qa['answer'], answer)
    was_corrected = False

    # If marked incorrect, do secondary validation to check if context was the issue
    if not correct:
        should_be_correct, validation_explanation = validate_incorrect_answer(
            client, context, qa['question'], answer, qa['answer'], explanation
        )

        if should_be_correct:
            # Override: Mark as correct if the compressed context was the issue
            correct = True
            was_corrected = True
            explanation = f"[Overridden from incorrect] {validation_explanation}"

    return {
        'question': qa['question'],
        'expected_answer': qa['answer'],
        'actual_answer': answer,
        'correct': correct,
        'corrected': was_corrected,
        'explanation': explanation,
        'difficulty': qa.get('difficulty', 'unknown'),
        'type': qa.get('type', 'unknown')
    }


def save_incremental_results(output_dir: Path, content: str, original_tokens: int,
                            baseline_results: List[Dict], baseline_accuracy: float,
                            all_results: List[Dict], thresholds: List[int], data_dir: Path,
                            metadata: Dict = None):
    """Save results incrementally to JSON"""
    results_file = output_dir / 'benchmark_results.json'

    # Calculate summary stats
    summary_stats = {
        'baseline': {
            'total_questions': len(baseline_results),
            'correct_answers': sum(1 for r in baseline_results if r['correct']),
            'accuracy_pct': baseline_accuracy,
            'questions_by_difficulty': {},
            'questions_by_type': {}
        },
        'compression_stats': []
    }

    # Group baseline by difficulty and type
    for difficulty in ['easy', 'medium', 'hard']:
        filtered = [r for r in baseline_results if r.get('difficulty') == difficulty]
        if filtered:
            correct = sum(1 for r in filtered if r['correct'])
            summary_stats['baseline']['questions_by_difficulty'][difficulty] = {
                'total': len(filtered),
                'correct': correct,
                'accuracy_pct': (correct / len(filtered)) * 100
            }

    for qtype in set(r.get('type', 'unknown') for r in baseline_results):
        filtered = [r for r in baseline_results if r.get('type') == qtype]
        if filtered:
            correct = sum(1 for r in filtered if r['correct'])
            summary_stats['baseline']['questions_by_type'][qtype] = {
                'total': len(filtered),
                'correct': correct,
                'accuracy_pct': (correct / len(filtered)) * 100
            }

    # Add compression stats
    for result in all_results:
        comp_stat = {
            'threshold': result['threshold'],
            'token_reduction_pct': result['token_reduction_pct'],
            'char_reduction_pct': result['char_reduction_pct'],
            'accuracy_pct': result['compressed_accuracy'],
            'accuracy_retention_pct': result['accuracy_retention_pct'],
            'correct_count': result['correct_count'],
            'total_questions': result['total_questions'],
            'questions_by_difficulty': {},
            'questions_by_type': {}
        }

        # Group by difficulty
        for difficulty in ['easy', 'medium', 'hard']:
            filtered = [r for r in result['questions'] if r.get('difficulty') == difficulty]
            if filtered:
                correct = sum(1 for r in filtered if r['correct'])
                comp_stat['questions_by_difficulty'][difficulty] = {
                    'total': len(filtered),
                    'correct': correct,
                    'accuracy_pct': (correct / len(filtered)) * 100
                }

        # Group by type
        for qtype in set(r.get('type', 'unknown') for r in result['questions']):
            filtered = [r for r in result['questions'] if r.get('type') == qtype]
            if filtered:
                correct = sum(1 for r in filtered if r['correct'])
                comp_stat['questions_by_type'][qtype] = {
                    'total': len(filtered),
                    'correct': correct,
                    'accuracy_pct': (correct / len(filtered)) * 100
                }

        summary_stats['compression_stats'].append(comp_stat)

    # Full results
    full_results = {
        'metadata': {
            'data_source': str(data_dir),
            'original_content_length_chars': len(content),
            'original_content_length_tokens': original_tokens,
            'thresholds_tested': thresholds
        },
        'original_content': content,
        'baseline': {
            'accuracy': baseline_accuracy,
            'correct_count': sum(1 for r in baseline_results if r['correct']),
            'total_questions': len(baseline_results),
            'detailed_results': baseline_results
        },
        'compressions': all_results,
        'summary_statistics': summary_stats
    }

    # Add content metadata if available
    if metadata:
        full_results['content_metadata'] = metadata

    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False)


def benchmark_rag_compression(data_dir: Path, thresholds: List[int] = None, output_dir: Path = None, threads: int = 4,
                              models: Tuple = None, quiet: bool = False, progress_callback=None, write_queue: Queue = None,
                              protect_ner: bool = True):
    """Run RAG compression benchmark

    Args:
        models: Optional tuple of (roberta_model, roberta_tokenizer, device, nlp, tiktoken_enc, client)
                If provided, reuses these models instead of loading new ones
        quiet: If True, suppress detailed progress output
        progress_callback: Optional function(step, current, total, stats) to report progress
        write_queue: Optional queue for pushing results to database writer thread
        protect_ner: If True, protect named entities and compound nouns from removal (default: True)
    """

    if thresholds is None:
        # Test removing increasing numbers of most predictable words
        thresholds = [10, 20, 30, 40, 50, 75, 100]

    # Load or reuse models
    if models is None:
        roberta_model, roberta_tokenizer, device, nlp, tiktoken_enc, client = load_models(quiet=quiet)
    else:
        roberta_model, roberta_tokenizer, device, nlp, tiktoken_enc, client = models

    content, qa_pairs, metadata = load_rag_data(data_dir, quiet=quiet)
    topic_name = data_dir.name

    # Baseline: original content
    original_tokens = len(tiktoken_enc.encode(content))

    baseline_results = []

    if progress_callback:
        progress_callback("Baseline Q&A", 0, len(qa_pairs), "")

    with ThreadPoolExecutor(max_workers=threads) as executor:
        futures = [executor.submit(process_question, client, content, qa) for qa in qa_pairs]

        for i, future in enumerate(tqdm(as_completed(futures), total=len(qa_pairs), desc="Baseline", disable=quiet), 1):
            result = future.result()
            baseline_results.append(result)

            if progress_callback:
                correct_so_far = sum(1 for r in baseline_results if r['correct'])
                acc_so_far = (correct_so_far / len(baseline_results)) * 100 if baseline_results else 0
                progress_callback("Baseline Q&A", i, len(qa_pairs), f"Accuracy: {correct_so_far}/{i} ({acc_so_far:.1f}%)")

    baseline_correct_count = sum(1 for r in baseline_results if r['correct'])
    baseline_accuracy = (baseline_correct_count / len(baseline_results)) * 100

    # Push topic metadata to write queue
    if write_queue:
        write_queue.put({
            'type': 'topic_metadata',
            'topic': topic_name,
            'content_length': len(content),
            'original_tokens': original_tokens,
            'original_content': content,
            'total_questions': len(qa_pairs)
        })

    # Collect results
    all_results = []

    # Test compressed versions
    for thresh_idx, threshold in enumerate(thresholds, 1):
        if progress_callback:
            progress_callback(f"P>={threshold} Compression", 0, len(qa_pairs), f"Removing words with P >= {threshold}...")

        # Compress content
        compressed = compress_text(content, roberta_model, roberta_tokenizer, device, nlp, threshold, protect_ner=protect_ner)
        compressed_tokens = len(tiktoken_enc.encode(compressed))

        token_reduction = (1 - compressed_tokens / original_tokens) * 100
        char_reduction = (1 - len(compressed) / len(content)) * 100

        # Calculate actual words removed
        original_word_count = len([w for w in content.split() if w.strip()])
        compressed_word_count = len([w for w in compressed.split() if w.strip()])
        words_removed = original_word_count - compressed_word_count

        if progress_callback:
            progress_callback(f"P>={threshold} Q&A ({thresh_idx}/{len(thresholds)})", 0, len(qa_pairs),
                            f"Removed {words_removed} words, {token_reduction:.1f}% tokens")

        # Ask questions on compressed content
        compressed_results = []

        with ThreadPoolExecutor(max_workers=threads) as executor:
            futures = [executor.submit(process_question, client, compressed, qa) for qa in qa_pairs]

            for i, future in enumerate(tqdm(as_completed(futures), total=len(qa_pairs), desc=f"P>={threshold}", disable=quiet), 1):
                result = future.result()
                compressed_results.append(result)

                if progress_callback:
                    correct_so_far = sum(1 for r in compressed_results if r['correct'])
                    acc_so_far = (correct_so_far / len(compressed_results)) * 100 if compressed_results else 0
                    progress_callback(f"P>={threshold} Q&A ({thresh_idx}/{len(thresholds)})", i, len(qa_pairs),
                                    f"Accuracy: {correct_so_far}/{i} ({acc_so_far:.1f}%)")

        correct_count = sum(1 for r in compressed_results if r['correct'])
        incorrect_count = len(compressed_results) - correct_count
        accuracy = (correct_count / len(compressed_results)) * 100
        accuracy_retention = (accuracy / baseline_accuracy) * 100 if baseline_accuracy > 0 else 0

        # Push compressed result to write queue
        if write_queue:
            write_queue.put({
                'type': 'compressed_result',
                'topic': topic_name,
                'threshold': threshold,
                'compressed_content': compressed,
                'original_tokens': original_tokens,
                'compressed_tokens': compressed_tokens,
                'token_reduction': token_reduction,
                'char_reduction': char_reduction,
                'avg_score': accuracy,
                'correct_count': correct_count,
                'partial_correct_count': 0,  # Not tracked in this benchmark
                'incorrect_count': incorrect_count,
                'total_questions': len(compressed_results),
                'questions': compressed_results
            })

        all_results.append({
            'threshold': threshold,
            'compressed_content': compressed,
            'original_tokens': original_tokens,
            'compressed_tokens': compressed_tokens,
            'token_reduction_pct': token_reduction,
            'char_reduction_pct': char_reduction,
            'baseline_accuracy': baseline_accuracy,
            'compressed_accuracy': accuracy,
            'accuracy_retention_pct': accuracy_retention,
            'correct_count': correct_count,
            'total_questions': len(compressed_results),
            'questions': compressed_results,
            'baseline_questions': baseline_results if threshold == thresholds[0] else None
        })

    return all_results


def generate_visualizations(results: List[Dict], baseline_accuracy: float, output_dir: Path):
    """Generate comprehensive visualizations"""
    print(f"\nGenerating visualizations in {output_dir}...")

    # Extract data
    thresholds = [r['threshold'] for r in results]
    token_reductions = [r['token_reduction_pct'] for r in results]
    accuracies = [r['compressed_accuracy'] for r in results]
    accuracy_retentions = [r['accuracy_retention_pct'] for r in results]

    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")

    # 1. Main Dashboard: Token Savings vs Accuracy Retention
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    # Left: Token reduction vs Accuracy retention
    ax1.plot(token_reductions, accuracy_retentions, 'o-', linewidth=3, markersize=10,
            color='#4ECDC4', markerfacecolor='#FFE66D', markeredgewidth=2)

    # Find best threshold (highest accuracy retention for > 20% token reduction)
    best_idx = -1
    best_value = -1
    for i, (tokens, retention) in enumerate(zip(token_reductions, accuracy_retentions)):
        if tokens > 20 and retention > best_value:
            best_value = retention
            best_idx = i

    if best_idx >= 0:
        ax1.scatter([token_reductions[best_idx]], [accuracy_retentions[best_idx]],
                   s=600, marker='*', color='gold', edgecolors='black', linewidth=3, zorder=5)
        ax1.annotate(f'Best: Top-{thresholds[best_idx]}\n{token_reductions[best_idx]:.1f}% tokens saved\n{accuracy_retentions[best_idx]:.1f}% accuracy kept',
                    (token_reductions[best_idx], accuracy_retentions[best_idx]),
                    textcoords="offset points", xytext=(20, -20),
                    fontsize=11, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.8),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.3', lw=2))

    ax1.axhline(100, color='green', linestyle='--', linewidth=2, alpha=0.5, label='100% Accuracy Retention')
    ax1.axhline(90, color='orange', linestyle='--', linewidth=2, alpha=0.5, label='90% Accuracy Threshold')
    ax1.set_xlabel('Token Reduction (%) - LLM Cost Savings', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Accuracy Retention (%) - Questions Answered Correctly', fontsize=13, fontweight='bold')
    ax1.set_title('Token Savings vs Accuracy Retention', fontsize=15, fontweight='bold', pad=15)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=11)

    # Right: Absolute accuracy
    ax2.plot(thresholds, accuracies, 'o-', linewidth=3, markersize=10,
            color='#FF6B6B', markerfacecolor='#95E1D3', markeredgewidth=2)
    ax2.axhline(baseline_accuracy, color='green', linestyle='--', linewidth=3, alpha=0.7, label=f'Baseline: {baseline_accuracy:.1f}%')

    if best_idx >= 0:
        ax2.scatter([thresholds[best_idx]], [accuracies[best_idx]],
                   s=600, marker='*', color='gold', edgecolors='black', linewidth=3, zorder=5)

    ax2.set_xlabel('Top-K (# of words removed)', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Answer Accuracy (%)', fontsize=13, fontweight='bold')
    ax2.set_title('Answer Accuracy by Compression Level', fontsize=15, fontweight='bold', pad=15)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=11)

    plt.tight_layout()
    plt.savefig(output_dir / '1_quality_vs_compression.png', dpi=200, bbox_inches='tight')
    print(f"  [SAVED] 1_quality_vs_compression.png")
    plt.close()

    # 2. ROI Analysis
    fig, ax = plt.subplots(figsize=(14, 10))

    # Calculate ROI: accuracy retention per % token reduction
    roi = [retention / tokens if tokens > 0 else 0
           for retention, tokens in zip(accuracy_retentions, token_reductions)]

    sizes = np.array(roi) * 100
    scatter = ax.scatter(token_reductions, accuracy_retentions, s=sizes,
                        c=accuracies, cmap='RdYlGn', alpha=0.7,
                        edgecolors='black', linewidth=2, vmin=0, vmax=100)

    if best_idx >= 0:
        ax.scatter([token_reductions[best_idx]], [accuracy_retentions[best_idx]],
                  s=sizes[best_idx]*1.5, marker='*', color='gold',
                  edgecolors='black', linewidth=4, zorder=5)

    # Add quadrant lines
    ax.axvline(50, color='gray', linestyle=':', linewidth=2, alpha=0.5)
    ax.axhline(90, color='gray', linestyle=':', linewidth=2, alpha=0.5)

    # Label zones
    ax.text(75, 95, 'IDEAL\nHigh Savings\nHigh Accuracy', fontsize=13, fontweight='bold',
           ha='center', va='center',
           bbox=dict(boxstyle='round,pad=0.8', facecolor='lightgreen', alpha=0.3))
    ax.text(75, 70, 'AGGRESSIVE\nHigh Savings\nLower Accuracy', fontsize=13, fontweight='bold',
           ha='center', va='center',
           bbox=dict(boxstyle='round,pad=0.8', facecolor='lightyellow', alpha=0.3))
    ax.text(25, 95, 'CONSERVATIVE\nLow Savings\nHigh Accuracy', fontsize=13, fontweight='bold',
           ha='center', va='center',
           bbox=dict(boxstyle='round,pad=0.8', facecolor='lightblue', alpha=0.3))

    ax.set_xlabel('Token Reduction (%) - Cost Savings', fontsize=13, fontweight='bold')
    ax.set_ylabel('Accuracy Retention (%) - RAG Performance', fontsize=13, fontweight='bold')
    ax.set_title('RAG Compression ROI Analysis\n(Bubble size = ROI efficiency)',
                fontsize=15, fontweight='bold', pad=15)
    ax.grid(True, alpha=0.3)

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Answer Accuracy (%)', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_dir / '2_roi_analysis.png', dpi=200, bbox_inches='tight')
    print(f"  [SAVED] 2_roi_analysis.png")
    plt.close()

    print(f"\n  [OK] All visualizations generated successfully!")


def main():
    parser = argparse.ArgumentParser(description='Benchmark RAG performance on compressed content using probability thresholds')
    parser.add_argument('data_dir', type=Path, nargs='?', default=None,
                       help='Path to RAG data directory (if not specified, runs on all directories in data/rag-chunks-qa/)')
    parser.add_argument('-p', '--thresholds', type=float, nargs='+', default=[0.000001, 0.00001, 0.0001, 0.001],
                       help='Probability thresholds to test (default: 1e-6 1e-5 1e-4 1e-3)')
    parser.add_argument('--output', type=Path, help='Output directory for results')
    parser.add_argument('--threads', type=int, default=4,
                       help='Number of topics to process in parallel (default: 4)')
    parser.add_argument('--limit', type=int, default=None,
                       help='Limit number of data sources to process (for testing)')
    parser.add_argument('--no-protect', action='store_true',
                       help='Disable linguistic protection (by default, named entities and compound nouns are preserved)')
    parser.add_argument('--content-type', type=str, default=None,
                       help='Filter topics by content_type in metadata (e.g., fiction, technical, reference)')

    args = parser.parse_args()

    thresholds = args.thresholds

    # If no data_dir specified, run on all directories in data/rag-chunks-qa/
    if args.data_dir is None:
        base_dir = Path('data/rag-chunks-qa')
        if not base_dir.exists():
            print(f"Error: {base_dir} does not exist")
            return

        # Find all directories with content.txt and qa.json
        data_dirs = []
        for item in sorted(base_dir.iterdir()):
            if item.is_dir() and (item / 'content.txt').exists() and (item / 'qa.json').exists():
                # Filter by content type if specified
                if args.content_type:
                    meta_file = item / 'metadata.json'
                    if meta_file.exists():
                        with open(meta_file, 'r', encoding='utf-8') as f:
                            meta = json.load(f)
                        if meta.get('content_type') != args.content_type:
                            continue
                    else:
                        continue  # Skip if no metadata and filter is specified
                data_dirs.append(item)

        if not data_dirs:
            print(f"Error: No RAG data directories found in {base_dir}")
            if args.content_type:
                print(f"No topics found with content_type='{args.content_type}'")
            else:
                print("Each directory should contain content.txt and qa.json")
            return

        # Apply limit if specified
        if args.limit is not None:
            data_dirs = data_dirs[:args.limit]
            print(f"Limiting to first {len(data_dirs)} data sources")

        # Use threads count for parallel topics
        parallel_topics = args.threads

        print(f"\n{'='*80}")
        print(f"RUNNING BENCHMARKS ON {len(data_dirs)} RAG DATA DIRECTORIES")
        print(f"{'='*80}")
        if args.content_type:
            print(f"Filtering: content_type = '{args.content_type}'")
        print(f"Processing {parallel_topics} topics in parallel")
        if not args.no_protect:
            print(f"LINGUISTIC PROTECTION: ENABLED (named entities + compound nouns preserved)")
        print(f"{'='*80}\n")

        # Load models once for all parallel workers
        shared_models = load_models(quiet=False)
        print()

        # Initialize database and database writer thread
        db_path = Path('output/benchmarks/rag-compression/compression_results.db')
        db_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"Database initialized: {db_path}")
        init_database(db_path)

        # Create write queue and start database writer thread
        write_queue = Queue()
        stop_event = threading.Event()

        db_writer = threading.Thread(
            target=database_writer_thread,
            args=(db_path, write_queue, stop_event),
            daemon=True
        )
        db_writer.start()
        print("Database writer thread started\n")

        # Store metadata
        write_queue.put({'type': 'metadata', 'key': 'total_topics', 'value': str(len(data_dirs))})
        write_queue.put({'type': 'metadata', 'key': 'start_time', 'value': time.strftime('%Y-%m-%d %H:%M:%S')})
        write_queue.put({'type': 'metadata', 'key': 'status', 'value': 'running'})

        completed = 0
        failed = 0
        start_time = time.time()
        failed_topics = []

        # Track running topics
        status_lock = threading.Lock()
        running_topics = {}  # {topic_name: {"step": str, "progress": (current, total), "stats": str}}

        def update_display():
            """Update the terminal display with current status"""
            # Clear screen and move to top
            print("\033[2J\033[H", end='')

            print(f"{'='*80}")
            print(f"RUNNING BENCHMARKS ON {len(data_dirs)} RAG DATA DIRECTORIES")
            print(f"{'='*80}")
            print(f"Processing {parallel_topics} topics in parallel")
            print(f"Each topic uses {args.threads} threads for question processing")
            print(f"{'='*80}\n")

            # Show currently running topics
            with status_lock:
                if running_topics:
                    print("Currently processing:")
                    for topic, info in list(running_topics.items())[:parallel_topics]:
                        step = info.get("step", "Starting")
                        progress = info.get("progress")
                        stats = info.get("stats", "")

                        # Create progress bar if progress info available
                        if progress:
                            current, total = progress
                            percent = (current / total * 100) if total > 0 else 0
                            bar_width = 30
                            filled = int(bar_width * current / total) if total > 0 else 0
                            bar = '█' * filled + '░' * (bar_width - filled)
                            progress_str = f"[{bar}] {current}/{total} ({percent:.0f}%)"
                        else:
                            progress_str = "[Starting...]"

                        print(f"  {topic}")
                        print(f"    {step}: {progress_str}")
                        if stats:
                            print(f"    {stats}")
                    print()

            # Global progress
            total_done = completed + failed
            elapsed = time.time() - start_time
            percent = (total_done / len(data_dirs)) * 100

            # Progress bar
            bar_width = 50
            filled = int(bar_width * total_done / len(data_dirs))
            bar = '█' * filled + '░' * (bar_width - filled)

            print(f"Global Progress: {total_done}/{len(data_dirs)} ({percent:.1f}%)")
            print(f"[{bar}]")
            print(f"Successful: {completed} | Failed: {failed} | Remaining: {len(data_dirs) - total_done}")

            if elapsed > 0:
                rate = total_done / elapsed
                eta = (len(data_dirs) - total_done) / rate if rate > 0 else 0
                print(f"Time: {elapsed/60:.1f}m elapsed | {eta/60:.1f}m remaining")

            sys.stdout.flush()

        def process_single_topic(data_dir):
            """Process a single topic and return success status and results"""
            topic_name = data_dir.name

            def progress_update(step, current, total, stats):
                """Update progress for this topic"""
                with status_lock:
                    running_topics[topic_name] = {
                        "step": step,
                        "progress": (current, total),
                        "stats": stats
                    }

            try:
                with status_lock:
                    running_topics[topic_name] = {"step": "Starting", "progress": None, "stats": ""}

                # Run benchmark and capture results (threads=1 since we're running multiple topics in parallel)
                results = benchmark_rag_compression(data_dir, thresholds, args.output, threads=1,
                                                   models=shared_models, quiet=True, progress_callback=progress_update,
                                                   write_queue=write_queue, protect_ner=not args.no_protect)

                # Return results with topic metadata
                result_data = {
                    'topic': topic_name,
                    'results': results
                }

                return (True, topic_name, None, result_data)
            except Exception as e:
                return (False, topic_name, str(e), None)
            finally:
                with status_lock:
                    if topic_name in running_topics:
                        del running_topics[topic_name]

        # Initial display
        update_display()

        # Collect all results
        all_topic_results = []

        # Setup aggregated output
        aggregate_output_dir = Path('output/benchmarks/rag-compression')
        aggregate_output_dir.mkdir(parents=True, exist_ok=True)
        aggregate_json_path = aggregate_output_dir / 'aggregated_results.json'

        def save_aggregated_results():
            """Save current aggregated results"""
            try:
                # Extract thresholds from results (in case it wasn't passed as arg)
                actual_thresholds = []
                if all_topic_results and all_topic_results[0]['results']:
                    actual_thresholds = [r['threshold'] for r in all_topic_results[0]['results']]

                aggregated_data = {
                    'metadata': {
                        'total_topics_completed': len(all_topic_results),
                        'total_topics': len(data_dirs),
                        'elapsed_time_minutes': (time.time() - start_time) / 60,
                        'thresholds': actual_thresholds,
                        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                        'in_progress': True
                    },
                    'topics': all_topic_results
                }

                # Calculate averages across completed topics for each threshold
                aggregated_data['average_by_threshold'] = {}
                for thresh_idx, threshold in enumerate(actual_thresholds):
                    accuracies = []
                    token_reductions = []

                    for topic_data in all_topic_results:
                        if topic_data['results'] and len(topic_data['results']) > thresh_idx:
                            result = topic_data['results'][thresh_idx]
                            accuracies.append(result.get('accuracy_retention_pct', 0))
                            token_reductions.append(result.get('token_reduction_pct', 0))

                    if accuracies:
                        aggregated_data['average_by_threshold'][threshold] = {
                            'avg_accuracy_retention_pct': sum(accuracies) / len(accuracies),
                            'avg_token_reduction_pct': sum(token_reductions) / len(token_reductions),
                            'num_topics': len(accuracies)
                        }

                with open(aggregate_json_path, 'w', encoding='utf-8') as f:
                    json.dump(aggregated_data, f, indent=2, ensure_ascii=False)
            except Exception as e:
                print(f"\n[ERROR] Failed to save aggregated results: {e}")
                import traceback
                traceback.print_exc()

        # Process topics in parallel with max_workers limit
        with ThreadPoolExecutor(max_workers=parallel_topics) as executor:
            futures = {executor.submit(process_single_topic, data_dir): data_dir for data_dir in data_dirs}

            # Update display every second in a separate thread
            stop_display = threading.Event()

            def periodic_update():
                while not stop_display.is_set():
                    update_display()
                    time.sleep(1)

            display_thread = threading.Thread(target=periodic_update, daemon=True)
            display_thread.start()

            for future in as_completed(futures):
                success, topic_name, error, result_data = future.result()

                if success:
                    completed += 1
                    all_topic_results.append(result_data)
                    # Save aggregated results after each completion
                    save_aggregated_results()
                else:
                    failed += 1
                    failed_topics.append((topic_name, error))

            # Stop periodic updates
            stop_display.set()
            display_thread.join(timeout=2)

            # Final update
            update_display()

        print(f"\n{'='*80}")
        print(f"ALL BENCHMARKS COMPLETE")
        print(f"{'='*80}")
        total_time = time.time() - start_time
        print(f"Total directories: {len(data_dirs)}")
        print(f"Successful: {completed}")
        if failed > 0:
            print(f"Failed: {failed}")
            print(f"\nFailed topics:")
            for topic_name, error in failed_topics:
                print(f"  - {topic_name}: {error}")
        print(f"\nTotal time: {total_time/60:.1f} minutes")
        print(f"Average time per topic: {total_time/len(data_dirs)/60:.1f} minutes")
        print(f"{'='*80}")

        # Mark aggregated results as complete
        if all_topic_results:
            # Read current results and mark as complete
            with open(aggregate_json_path, 'r', encoding='utf-8') as f:
                aggregated_data = json.load(f)

            aggregated_data['metadata']['in_progress'] = False
            aggregated_data['metadata']['total_time_minutes'] = total_time / 60
            aggregated_data['metadata']['completed_at'] = time.strftime('%Y-%m-%d %H:%M:%S')

            with open(aggregate_json_path, 'w', encoding='utf-8') as f:
                json.dump(aggregated_data, f, indent=2, ensure_ascii=False)

            print(f"\nFinal aggregated results saved to: {aggregate_json_path}")
            print(f"{'='*80}")

        # Finalize database writes
        print("\nFinalizing database writes...")
        write_queue.put({'type': 'metadata', 'key': 'status', 'value': 'completed'})
        write_queue.put({'type': 'metadata', 'key': 'end_time', 'value': time.strftime('%Y-%m-%d %H:%M:%S')})

        # Wait for all writes to complete
        write_queue.join()

        # Stop the database writer thread
        stop_event.set()
        write_queue.put(None)  # Poison pill
        db_writer.join(timeout=5)

        print(f"Database finalized: {db_path}\n")
    else:
        # Run on specified directory - wrap in aggregated results logic
        data_dirs = [Path(args.data_dir)]

        print(f"\n{'='*80}")
        print(f"RUNNING BENCHMARK ON: {data_dirs[0].name}")
        if not args.no_protect:
            print(f"NER PROTECTION: ENABLED (named entities preserved)")
        print(f"{'='*80}\n")

        # Load models
        shared_models = load_models(quiet=False)
        print()

        # Initialize database and database writer thread
        db_path = Path('output/benchmarks/rag-compression/compression_results.db')
        db_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"Database initialized: {db_path}")
        init_database(db_path)

        # Create write queue and start database writer thread
        write_queue = Queue()
        stop_event = threading.Event()

        db_writer = threading.Thread(
            target=database_writer_thread,
            args=(db_path, write_queue, stop_event),
            daemon=True
        )
        db_writer.start()
        print("Database writer thread started\n")

        # Store metadata
        write_queue.put({'type': 'metadata', 'key': 'total_topics', 'value': '1'})
        write_queue.put({'type': 'metadata', 'key': 'start_time', 'value': time.strftime('%Y-%m-%d %H:%M:%S')})
        write_queue.put({'type': 'metadata', 'key': 'status', 'value': 'running'})

        start_time = time.time()

        # Setup aggregated output
        aggregate_output_dir = Path('output/benchmarks/rag-compression')
        aggregate_output_dir.mkdir(parents=True, exist_ok=True)
        aggregate_json_path = aggregate_output_dir / 'aggregated_results.json'

        all_topic_results = []

        def save_aggregated_results():
            """Save current aggregated results"""
            try:
                # Extract thresholds from results (in case it wasn't passed as arg)
                actual_thresholds = []
                if all_topic_results and all_topic_results[0]['results']:
                    actual_thresholds = [r['threshold'] for r in all_topic_results[0]['results']]

                aggregated_data = {
                    'metadata': {
                        'total_topics_completed': len(all_topic_results),
                        'total_topics': len(data_dirs),
                        'elapsed_time_minutes': (time.time() - start_time) / 60,
                        'thresholds': actual_thresholds,
                        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                        'in_progress': False
                    },
                    'topics': all_topic_results
                }

                # Calculate averages across completed topics for each threshold
                aggregated_data['average_by_threshold'] = {}
                for thresh_idx, threshold in enumerate(actual_thresholds):
                    accuracies = []
                    token_reductions = []

                    for topic_data in all_topic_results:
                        if topic_data['results'] and len(topic_data['results']) > thresh_idx:
                            result = topic_data['results'][thresh_idx]
                            accuracies.append(result.get('accuracy_retention_pct', 0))
                            token_reductions.append(result.get('token_reduction_pct', 0))

                    if accuracies:
                        aggregated_data['average_by_threshold'][threshold] = {
                            'avg_accuracy_retention_pct': sum(accuracies) / len(accuracies),
                            'avg_token_reduction_pct': sum(token_reductions) / len(token_reductions),
                            'num_topics': len(accuracies)
                        }

                with open(aggregate_json_path, 'w', encoding='utf-8') as f:
                    json.dump(aggregated_data, f, indent=2, ensure_ascii=False)
            except Exception as e:
                print(f"\n[ERROR] Failed to save aggregated results: {e}")
                import traceback
                traceback.print_exc()

        # Run benchmark
        print(f"Running benchmark on: {data_dirs[0]}")
        results = benchmark_rag_compression(data_dirs[0], thresholds, args.output, args.threads,
                                           models=shared_models, quiet=False, write_queue=write_queue,
                                           protect_ner=not args.no_protect)

        if results:
            result_data = {
                'topic': data_dirs[0].name,
                'data_dir': str(data_dirs[0]),
                'results': results
            }
            all_topic_results.append(result_data)
            save_aggregated_results()
            print(f"\nAggregated results saved to: {aggregate_json_path}")
        else:
            print(f"\nBenchmark failed for {data_dirs[0].name}")

        total_time = time.time() - start_time
        print(f"\nTotal time: {total_time/60:.1f} minutes")
        print(f"{'='*80}")

        # Finalize database writes
        print("\nFinalizing database writes...")
        write_queue.put({'type': 'metadata', 'key': 'status', 'value': 'completed'})
        write_queue.put({'type': 'metadata', 'key': 'end_time', 'value': time.strftime('%Y-%m-%d %H:%M:%S')})

        # Wait for all writes to complete
        write_queue.join()

        # Stop the database writer thread
        stop_event.set()
        write_queue.put(None)  # Poison pill
        db_writer.join(timeout=5)

        print(f"Database finalized: {db_path}\n")


if __name__ == '__main__':
    main()
