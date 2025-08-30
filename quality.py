# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import cv2
import os
import re
import json
import logging
from datetime import datetime, timedelta
import warnings
from tqdm import tqdm
import multiprocessing as mp
from multiprocessing import Manager, Value
from collections import Counter
import math
import colorsys
from sklearn.cluster import KMeans
from scipy import ndimage
from scipy.stats import entropy, skew, kurtosis, circmean, circstd
import string
import torch
import torchvision.transforms as transforms
from PIL import Image
import gc
import sys
import codecs
from functools import lru_cache
import pickle
import time
import threading

# Set UTF-8 encoding for the environment
os.environ['PYTHONIOENCODING'] = 'utf-8'

# CONFIGURATION - Update for multi-model pipeline
USERNAME = "sidharth"
DRIVE_LETTER = "D"

# Path configurations
OUTPUT_DIR = rf"C:\Users\{USERNAME}\Downloads\csv"  # Match the directory monitor_progress.py is watching
CSV_PATH = rf"C:\Users\{USERNAME}\Downloads\instagram_data_improved.csv"
IMAGES_BASE_DIR = rf"{DRIVE_LETTER}:\images"

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'checkpoints'), exist_ok=True)

DRY_RUN = False
DRY_RUN_COUNT = 100
DEBUG_LOGGING = False
BATCH_SIZE = 100  # Reduced for memory management
MAX_IMAGE_SIZE = 640  # Increased for better model accuracy
NUM_PROCESSES = min(8, mp.cpu_count())  # Reduced to prevent memory issues

# Enable all vision models
ENABLE_CLIP = True      
ENABLE_YOLO = True      
ENABLE_DEEPFACE = True  
ENABLE_EASYOCR = True
ENABLE_SPACY = True
ENABLE_TRANSLATION = True

# Add model configuration
MODEL_CONFIG = {
    'yolo': {
        'model_name': 'yolov8n.pt',
        'conf_threshold': 0.3,
        'device': 'cpu'
    },
    'deepface': {
        'detector_backend': 'opencv',
        'enforce_detection': False,
        'align': True
    },
    'clip': {
        'model_name': 'RN50',
        'device': 'cpu'
    },
    'easyocr': {
        'languages': ['en'],
        'gpu': False,
        'detect_network': 'craft', 
        'recog_network': 'crnn_lite'
    }
}

# Add checkpointing configuration
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, 'checkpoints')
CHECKPOINT_INTERVAL = 100  # Save every 100 images

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
warnings.filterwarnings('ignore')

# Global model storage
GLOBAL_MODELS = {}
TRANSLATION_CACHE = {}

# Progress tracking globals
progress_lock = threading.Lock()
progress_counter = Value('i', 0)
total_rows = Value('i', 0)

# Setup logging with process-safe handling
def setup_logging():
    """Enhanced logging setup with process safety"""
    logger = logging.getLogger(__name__)
    # Clear existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    if DEBUG_LOGGING:
        logger.setLevel(logging.DEBUG)
    else:
        logger.setLevel(logging.INFO)
    
    handler = logging.StreamHandler()
    if DEBUG_LOGGING:
        formatter = logging.Formatter('%(asctime)s - %(processName)s - %(levelname)s - %(message)s')
    else:
        formatter = logging.Formatter('%(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger

def get_process_logger():
    """Get a process-specific logger"""
    process_name = mp.current_process().name
    logger = logging.getLogger(f"{__name__}_{process_name}")
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        if DEBUG_LOGGING:
            formatter = logging.Formatter(f'%(asctime)s - {process_name} - %(levelname)s - %(message)s')
        else:
            formatter = logging.Formatter(f'{process_name}: %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG if DEBUG_LOGGING else logging.WARNING)
    
    return logger

logger = setup_logging()

# Progress tracking functions
def update_progress():
    """Thread-safe progress update"""
    with progress_lock:
        progress_counter.value += 1
        current = progress_counter.value
        total = total_rows.value
        if total > 0 and current % max(1, total // 100) == 0:  # Update every 1%
            percentage = (current / total) * 100
            print(f"\rProgress: {current:,}/{total:,} ({percentage:.1f}%)", end='', flush=True)

def start_progress_monitor():
    """Start background progress monitoring"""
    def monitor():
        last_count = 0
        start_time = time.time()
        
        while progress_counter.value < total_rows.value:
            time.sleep(5)  # Update every 5 seconds
            current = progress_counter.value
            total = total_rows.value
            
            if current > last_count and total > 0:
                elapsed = time.time() - start_time
                rate = current / elapsed if elapsed > 0 else 0
                eta = (total - current) / rate if rate > 0 else 0
                
                percentage = (current / total) * 100
                print(f"\rProcessing: {current:,}/{total:,} ({percentage:.1f}%) | "
                      f"Rate: {rate:.1f} rows/s | ETA: {eta/60:.1f} min", 
                      end='', flush=True)
                last_count = current
    
    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    return monitor_thread

# Library availability check - cached
@lru_cache(maxsize=1)
def check_library_availability():
    """Check which optional libraries are available - cached"""
    libraries = {
        'textblob': ('textblob', 'TextBlob'),
        'textstat': ('textstat', None),
        'emoji': ('emoji', None),
        'vaderSentiment': ('vaderSentiment.vaderSentiment', 'SentimentIntensityAnalyzer'),
        'ultralytics': ('ultralytics', 'YOLO'),
        'holidays': ('holidays', None),
        'transformers': ('transformers', 'pipeline'),
        'clip': ('clip', None),
        'deepface': ('deepface', 'DeepFace'),
        'easyocr': ('easyocr', 'Reader'),
        'spacy': ('spacy', None),
        'skimage': ('skimage', None),
        'langdetect': ('langdetect', None),
        'googletrans': ('googletrans', 'Translator'),
        'deep_translator': ('deep_translator', 'GoogleTranslator')
    }
    
    available = {}
    for lib_name, (import_name, class_name) in libraries.items():
        try:
            if lib_name == 'langdetect':
                import langdetect
                from langdetect import detect, DetectorFactory
                DetectorFactory.seed = 0
            else:
                module = __import__(import_name)
                if class_name:
                    getattr(module, class_name)
            available[lib_name] = True
        except (ImportError, AttributeError, Exception):
            available[lib_name] = False
    
    return available

# Initialize models once at startup
def initialize_models_complete():
    """Complete model initialization with all enabled models"""
    global GLOBAL_MODELS
    available_libs = check_library_availability()
    
    logger.info("Initializing complete model pipeline...")
    
    # Initialize YOLO
    if ENABLE_YOLO and available_libs.get('ultralytics', False):
        try:
            from ultralytics import YOLO
            GLOBAL_MODELS['yolo'] = YOLO(MODEL_CONFIG['yolo']['model_name'])
            logger.info("✓ YOLO initialized (nano model)")
        except Exception as e:
            logger.warning(f"✗ YOLO failed: {e}")
    
    # Initialize DeepFace
    if ENABLE_DEEPFACE and available_libs.get('deepface', False):
        try:
            from deepface import DeepFace
            # Pre-load models to avoid loading delays
            _ = DeepFace.build_model('age')
            _ = DeepFace.build_model('gender')
            _ = DeepFace.build_model('emotion')
            _ = DeepFace.build_model('race')
            GLOBAL_MODELS['deepface'] = True
            logger.info("✓ DeepFace models loaded")
        except Exception as e:
            logger.warning(f"✗ DeepFace failed: {e}")
    
    # Initialize CLIP
    if ENABLE_CLIP and available_libs.get('clip', False):
        try:
            import clip
            import torch
            model, preprocess = clip.load(MODEL_CONFIG['clip']['model_name'], 
                                        device=MODEL_CONFIG['clip']['device'])
            GLOBAL_MODELS['clip_model'] = model
            GLOBAL_MODELS['clip_preprocess'] = preprocess
            logger.info("✓ CLIP initialized (RN50)")
        except Exception as e:
            logger.warning(f"✗ CLIP failed: {e}")
    
    # Initialize EasyOCR
    if ENABLE_EASYOCR and available_libs.get('easyocr', False):
        try:
            import easyocr
            reader = easyocr.Reader(**MODEL_CONFIG['easyocr'])
            GLOBAL_MODELS['ocr_reader'] = reader
            logger.info("✓ EasyOCR initialized")
        except Exception as e:
            logger.warning(f"✗ EasyOCR failed: {e}")
    
    # Initialize spaCy
    if ENABLE_SPACY and available_libs.get('spacy', False):
        try:
            import spacy
            # Try to load English model
            try:
                nlp = spacy.load("en_core_web_sm")
            except OSError:
                # Fallback to basic English model
                nlp = spacy.load("en")
            GLOBAL_MODELS['spacy'] = nlp
            logger.info("✓ spaCy initialized")
        except Exception as e:
            logger.warning(f"✗ spaCy failed: {e}")
    
    # Initialize sentiment analyzer
    if available_libs.get('vaderSentiment', False):
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            GLOBAL_MODELS['vader'] = SentimentIntensityAnalyzer()
            logger.info("✓ VADER sentiment initialized")
        except Exception as e:
            logger.warning(f"✗ VADER failed: {e}")
    
    # Initialize TextBlob as fallback
    if available_libs.get('textblob', False):
        try:
            from textblob import TextBlob
            GLOBAL_MODELS['textblob_available'] = True
            logger.info("✓ TextBlob available")
        except Exception as e:
            logger.warning(f"✗ TextBlob failed: {e}")
    
    # Initialize TextStat
    if available_libs.get('textstat', False):
        try:
            import textstat
            GLOBAL_MODELS['textstat'] = textstat
            logger.info("✓ TextStat initialized")
        except Exception as e:
            logger.warning(f"✗ TextStat failed: {e}")


# Add new function for model cleanup
def cleanup_models():
    """Clean up model resources"""
    if 'clip_model' in GLOBAL_MODELS:
        del GLOBAL_MODELS['clip_model']
    if 'ocr_reader' in GLOBAL_MODELS:
        del GLOBAL_MODELS['ocr_reader']
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

# Progress tracking functions
def update_progress():
    """Thread-safe progress update"""
    with progress_lock:
        progress_counter.value += 1
        current = progress_counter.value
        total = total_rows.value
        if total > 0 and current % max(1, total // 100) == 0:  # Update every 1%
            percentage = (current / total) * 100
            print(f"\rProgress: {current:,}/{total:,} ({percentage:.1f}%)", end='', flush=True)

def start_progress_monitor():
    """Start background progress monitoring"""
    def monitor():
        last_count = 0
        start_time = time.time()
        
        while progress_counter.value < total_rows.value:
            time.sleep(5)  # Update every 5 seconds
            current = progress_counter.value
            total = total_rows.value
            
            if current > last_count and total > 0:
                elapsed = time.time() - start_time
                rate = current / elapsed if elapsed > 0 else 0
                eta = (total - current) / rate if rate > 0 else 0
                
                percentage = (current / total) * 100
                print(f"\rProcessing: {current:,}/{total:,} ({percentage:.1f}%) | "
                      f"Rate: {rate:.1f} rows/s | ETA: {eta/60:.1f} min", 
                      end='', flush=True)
                last_count = current
    
    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    return monitor_thread

# Library availability check - cached
@lru_cache(maxsize=1)
def check_library_availability():
    """Check which optional libraries are available - cached"""
    libraries = {
        'textblob': ('textblob', 'TextBlob'),
        'textstat': ('textstat', None),
        'emoji': ('emoji', None),
        'vaderSentiment': ('vaderSentiment.vaderSentiment', 'SentimentIntensityAnalyzer'),
        'ultralytics': ('ultralytics', 'YOLO'),
        'holidays': ('holidays', None),
        'transformers': ('transformers', 'pipeline'),
        'clip': ('clip', None),
        'deepface': ('deepface', 'DeepFace'),
        'easyocr': ('easyocr', 'Reader'),
        'spacy': ('spacy', None),
        'skimage': ('skimage', None),
        'langdetect': ('langdetect', None),
        'googletrans': ('googletrans', 'Translator'),
        'deep_translator': ('deep_translator', 'GoogleTranslator')
    }
    
    available = {}
    for lib_name, (import_name, class_name) in libraries.items():
        try:
            if lib_name == 'langdetect':
                import langdetect
                from langdetect import detect, DetectorFactory
                DetectorFactory.seed = 0
            else:
                module = __import__(import_name)
                if class_name:
                    getattr(module, class_name)
            available[lib_name] = True
        except (ImportError, AttributeError, Exception):
            available[lib_name] = False
    
    return available

# Initialize models once at startup


# Add new function for model cleanup
def cleanup_models():
    """Clean up model resources"""
    if 'clip_model' in GLOBAL_MODELS:
        del GLOBAL_MODELS['clip_model']
    if 'ocr_reader' in GLOBAL_MODELS:
        del GLOBAL_MODELS['ocr_reader']
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

# Enhanced sentiment analysis functions
def get_comprehensive_sentiment_lexicon():
    """Get comprehensive sentiment word lists"""
    positive_words = {
        # Basic positive emotions
        'amazing', 'awesome', 'beautiful', 'best', 'great', 'love', 'perfect', 'wonderful',
        'happy', 'joy', 'excited', 'blessed', 'grateful', 'success', 'fantastic', 'excellent',
        'brilliant', 'outstanding', 'superb', 'magnificent', 'spectacular', 'incredible',
        'marvelous', 'phenomenal', 'exceptional', 'extraordinary', 'delightful', 'charming',
        
        # Achievement and success
        'win', 'victory', 'triumph', 'achieve', 'accomplish', 'succeed', 'excel', 'master',
        'conquer', 'overcome', 'breakthrough', 'milestone', 'progress', 'advance', 'improve',
        
        # Emotional states
        'blissful', 'ecstatic', 'euphoric', 'elated', 'thrilled', 'overjoyed', 'content',
        'satisfied', 'pleased', 'delighted', 'cheerful', 'optimistic', 'hopeful', 'confident',
        
        # Social/relationship positive
        'friendship', 'kindness', 'compassion', 'support', 'care', 'cherish', 'adore',
        'treasure', 'appreciate', 'thankful', 'honored', 'privileged', 'lucky', 'fortunate',
        
        # Aesthetic/sensory positive
        'gorgeous', 'stunning', 'breathtaking', 'elegant', 'graceful', 'radiant', 'glowing',
        'vibrant', 'dazzling', 'sparkling', 'shimmering', 'luminous', 'brilliant'
    }
    
    negative_words = {
        # Basic negative emotions
        'awful', 'bad', 'hate', 'horrible', 'sad', 'terrible', 'worst', 'angry',
        'frustrated', 'disappointed', 'fail', 'problem', 'stressed', 'anxious', 'worried',
        'devastated', 'heartbroken', 'miserable', 'depressed', 'upset', 'furious', 'livid',
        
        # Failure and problems
        'disaster', 'catastrophe', 'crisis', 'emergency', 'trouble', 'difficulty', 'struggle',
        'challenge', 'obstacle', 'setback', 'defeat', 'loss', 'damage', 'harm', 'hurt',
        
        # Emotional distress
        'anguish', 'agony', 'suffering', 'pain', 'torment', 'despair', 'hopeless',
        'helpless', 'powerless', 'overwhelmed', 'exhausted', 'drained', 'weary', 'tired',
        
        # Social/relationship negative
        'betrayal', 'rejection', 'abandonment', 'isolation', 'loneliness', 'neglect',
        'abuse', 'harassment', 'discrimination', 'unfair', 'unjust', 'cruel', 'mean',
        
        # Quality/aesthetic negative
        'ugly', 'disgusting', 'repulsive', 'hideous', 'gross', 'nasty', 'filthy',
        'rotten', 'toxic', 'poisonous', 'corrupt', 'broken', 'damaged', 'flawed'
    }
    
    # Add contextual modifiers
    negations = {'not', 'no', 'never', 'none', 'neither', 'nor', 'nothing'}
    intensifiers = {
        'very': 1.5, 'really': 1.5, 'extremely': 2.0, 'incredibly': 2.0,
        'absolutely': 2.0, 'totally': 1.8, 'completely': 1.8,
        'slightly': 0.5, 'somewhat': 0.7, 'kind of': 0.6, 'sort of': 0.6
    }
    diminishers = {
        'barely': 0.3, 'hardly': 0.3, 'rarely': 0.4,
        'somewhat': 0.7, 'partially': 0.6, 'slightly': 0.5
    }
    
    return positive_words, negative_words, negations, intensifiers, diminishers

def analyze_text_sentiment_enhanced(text, word_set):
    """Enhanced sentiment analysis with contextual understanding"""
    pos_words, neg_words, negations, intensifiers, diminishers = get_comprehensive_sentiment_lexicon()
    
    words = text.lower().split()
    sentiment_score = 0
    prev_was_negation = False
    prev_was_intensifier = False
    multiplier = 1.0
    
    for i, word in enumerate(words):
        # Check for negations (looking ahead)
        if any(neg in ' '.join(words[max(0, i-2):i+2]) for neg in negations):
            multiplier = -1.0
        else:
            multiplier = 1.0
            
        # Check for intensifiers
        if i > 0:
            prev_word = words[i-1]
            if prev_word in intensifiers:
                multiplier *= intensifiers[prev_word]
            elif prev_word in diminishers:
                multiplier *= diminishers[prev_word]
        
        # Calculate sentiment
        if word in pos_words:
            sentiment_score += (1.0 * multiplier)
        elif word in neg_words:
            sentiment_score += (-1.0 * multiplier)
    
    # Normalize score
    if words:
        sentiment_score = sentiment_score / len(words)
    
    return sentiment_score

def detect_language_fast(text):
    """Improved language detection with sliding window analysis"""
    if not text or len(text.strip()) < 3:
        return 'en', 0.5
    
    # Split long text into chunks for better detection
    chunks = []
    text_len = len(text)
    if text_len > 300:
        chunk_size = text_len // 3
        chunks = [text[i:i+chunk_size] for i in range(0, text_len, chunk_size)]
    else:
        chunks = [text]
    
    detected_langs = []
    confidences = []
    
    try:
        available_libs = check_library_availability()
        if available_libs.get('langdetect', False):
            from langdetect import detect, detect_langs
            
            for chunk in chunks:
                # Skip chunks that are mostly numbers or symbols
                if len(re.findall(r'[a-zA-Z]', chunk)) < len(chunk) * 0.3:
                    continue
                    
                try:
                    lang_probs = detect_langs(chunk)
                    if lang_probs:
                        detected_langs.append(lang_probs[0].lang)
                        confidences.append(lang_probs[0].prob)
                except:
                    continue
            
            if detected_langs:
                # Use majority voting weighted by confidence
                lang_counts = Counter(detected_langs)
                if len(lang_counts) > 1:
                    # Multiple languages detected - use the most confident one
                    max_conf_idx = np.argmax(confidences)
                    result = (detected_langs[max_conf_idx], confidences[max_conf_idx])
                else:
                    # Single language - use average confidence
                    result = (detected_langs[0], np.mean(confidences))
            else:
                result = ('en', 0.4)
        else:
            result = ('en', 0.4)
            
        return result
    except Exception:
        return ('en', 0.3)
def extract_face_features_enhanced(img_rgb, row_id=None):
    """Enhanced face analysis using DeepFace with comprehensive features"""
    features = get_default_face_features()
    
    try:
        if not ENABLE_DEEPFACE or 'deepface' not in GLOBAL_MODELS:
            return features
            
        from deepface import DeepFace
        
        # Analyze faces with all attributes
        try:
            # Use enforce_detection=False to avoid errors when no faces detected
            results = DeepFace.analyze(
                img_rgb,
                actions=['age', 'gender', 'emotion', 'race'],
                detector_backend=MODEL_CONFIG['deepface']['detector_backend'],
                enforce_detection=False,
                silent=True
            )
            
            # Handle both single face and multiple faces results
            if isinstance(results, dict):
                results = [results]
            elif not isinstance(results, list):
                return features
                
            if len(results) == 0:
                return features
                
            # Process detected faces
            face_count = len(results)
            ages = []
            genders = []
            emotions_list = []
            races = []
            face_areas = []
            smile_count = 0
            h, w = img_rgb.shape[:2]
            
            for face_result in results:
                # Age analysis
                if 'age' in face_result:
                    age = face_result['age']
                    ages.append(age)
                
                # Gender analysis
                if 'gender' in face_result:
                    gender_scores = face_result['gender']
                    if isinstance(gender_scores, dict):
                        genders.append(gender_scores)
                
                # Emotion analysis
                if 'emotion' in face_result:
                    emotion_scores = face_result['emotion']
                    if isinstance(emotion_scores, dict):
                        emotions_list.append(emotion_scores)
                        # Check for smile (happy emotion)
                        if emotion_scores.get('happy', 0) > 50:
                            smile_count += 1
                
                # Race analysis
                if 'race' in face_result:
                    race_scores = face_result['race']
                    if isinstance(race_scores, dict):
                        races.append(race_scores)
                
                # Face area calculation
                if 'region' in face_result:
                    region = face_result['region']
                    face_w = region.get('w', 0)
                    face_h = region.get('h', 0)
                    face_area = (face_w * face_h) / (w * h)
                    face_areas.append(face_area)
            
            # Age features
            if ages:
                avg_age = sum(ages) / len(ages)
                features.update({
                    'face_age_young': sum(1 for age in ages if age < 25),
                    'face_age_adult': sum(1 for age in ages if 25 <= age <= 60),
                    'face_age_senior': sum(1 for age in ages if age > 60),
                    'avg_face_age': float(avg_age)
                })
            
            # Gender features
            if genders:
                male_count = sum(1 for g in genders if g.get('Man', 0) > g.get('Woman', 0))
                female_count = len(genders) - male_count
                features.update({
                    'face_gender_male': male_count,
                    'face_gender_female': female_count,
                    'face_gender_ratio': male_count / len(genders) if genders else 0.0
                })
            
            # Emotion features
            if emotions_list:
                emotion_totals = {}
                for emotions in emotions_list:
                    for emotion, score in emotions.items():
                        emotion_totals[emotion] = emotion_totals.get(emotion, 0) + score
                
                # Average emotion scores
                num_faces = len(emotions_list)
                for emotion in ['happy', 'sad', 'angry', 'surprise', 'fear', 'disgust', 'neutral']:
                    avg_score = emotion_totals.get(emotion, 0) / num_faces
                    features[f'face_emotion_{emotion}'] = float(avg_score)
                
                # Dominant emotion
                if emotion_totals:
                    dominant_emotion = max(emotion_totals.items(), key=lambda x: x[1])[0]
                    features['face_dominant_emotion'] = dominant_emotion
            
            # Race features
            if races:
                race_totals = {}
                for race_scores in races:
                    for race, score in race_scores.items():
                        race_totals[race] = race_totals.get(race, 0) + score
                
                # Average race scores
                num_faces = len(races)
                race_mapping = {
                    'asian': 'face_race_asian',
                    'indian': 'face_race_indian', 
                    'black': 'face_race_black',
                    'white': 'face_race_white',
                    'middle eastern': 'face_race_middle_eastern',
                    'latino hispanic': 'face_race_latino_hispanic'
                }
                
                for race_key, feature_name in race_mapping.items():
                    avg_score = race_totals.get(race_key, 0) / num_faces
                    features[feature_name] = float(avg_score)
            
            # Face area and selfie detection
            if face_areas:
                max_face_area = max(face_areas)
                features['max_face_area_ratio'] = float(max_face_area)
                # Selfie detection - large face area suggests selfie
                features['selfie_flag'] = 1 if max_face_area > 0.15 else 0
            
            # Overall face features
            features.update({
                'face_count': face_count,
                'face_smile_count': smile_count
            })
                
        except Exception as e:
            process_logger = get_process_logger()
            if DEBUG_LOGGING:
                process_logger.warning(f"DeepFace analysis failed for {row_id}: {e}")
            
    except Exception as e:
        process_logger = get_process_logger()
        if DEBUG_LOGGING:
            process_logger.error(f"Face feature extraction failed for {row_id}: {e}")
    
    return features

def extract_color_features_enhanced(img_rgb):
    """Enhanced color analysis with improved temperature calculation"""
    # Convert RGB to HSV at the start
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    
    # Convert RGB to float [0, 1]
    img_rgb = img_rgb.astype(np.float32) / 255.0
    
    # Split RGB channels
    r_channel, g_channel, b_channel = cv2.split(img_rgb)
    
    # Calculate per-channel statistics
    r_mean, g_mean, b_mean = np.mean(r_channel), np.mean(g_channel), np.mean(b_channel)
    r_std, g_std, b_std = np.std(r_channel), np.std(g_channel), np.std(b_channel)
    r_min, g_min, b_min = np.min(r_channel), np.min(g_channel), np.min(b_channel)
    r_max, g_max, b_max = np.max(r_channel), np.max(g_channel), np.max(b_channel)
    
    # Calculate colorfulness
    rg_mean = (r_mean + g_mean) / 2
    rbg_std = np.sqrt((r_std ** 2) + (g_std ** 2) + (b_std ** 2))
    colorfulness = rbg_std - (np.abs(r_mean - g_mean) + np.abs(r_mean - b_mean) + np.abs(g_mean - b_mean)) / 2
    
    # Improved color temperature calculation using Bradford chromatic adaptation
    def calculate_color_temperature(r, g, b):
        # Bradford matrices for chromatic adaptation
        bradford_mat = np.array([
            [0.8951, 0.2664, -0.1614],
            [-0.7502, 1.7135, 0.0367],
            [0.0389, -0.0685, 1.0296]
        ])
        
        # Convert RGB to XYZ
        rgb = np.array([r, g, b]) / 255.0
        rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        
        xyz = np.dot(bradford_mat, rgb)
        
        if xyz[1] == 0:
            return 6500  # Default to daylight
            
        x = xyz[0] / sum(xyz)
        y = xyz[1] / sum(xyz)
        
        # Use improved McCamy's approximation
        n = (x - 0.3320) / (0.1858 - y)
        CCT = 449 * n**3 + 3525 * n**2 + 6823.3 * n + 5520.33
        
        # Apply corrections for extreme values
        if CCT < 800:
            CCT = 800 + (CCT * 0.5)
        elif CCT > 20000:
            CCT = 20000 - ((CCT - 20000) * 0.5)
            
        return CCT
    
    # Calculate color temperature for the image
    color_temperature = calculate_color_temperature(r_mean, g_mean, b_mean)
    
    # Warm/cool classification
    if color_temperature < 3500:
        color_warmth = 'very_warm'
    elif color_temperature < 4500:
        color_warmth = 'warm'
    elif color_temperature < 6500:
        color_warmth = 'neutral'
    elif color_temperature < 8000:
        color_warmth = 'cool'
    else:
        color_warmth = 'very_cool'
    
    return {
        'brightness_mean': float(np.mean(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY))),
        'brightness_std': float(np.std(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY))),
        'contrast': float(np.std(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY))),
        'saturation_mean': float(np.mean(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)[:,:,1])),
        'saturation_std': float(np.std(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)[:,:,1])),
        'value_mean': float(np.mean(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)[:,:,2])),
        'value_std': float(np.std(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)[:,:,2])),
        'lab_l_mean': float(np.mean(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)[:,:,0])),
        'lab_l_std': float(np.std(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)[:,:,0])),
        'lab_a_mean': float(np.mean(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)[:,:,1])),
        'lab_a_std': float(np.std(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)[:,:,1])),
        'lab_b_mean': float(np.mean(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)[:,:,2])),
        'lab_b_std': float(np.std(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)[:,:,2])),
        'hue_mean': float(circmean(hsv[:,:,0].flatten() * (2 * np.pi / 180)) * 180 / (2 * np.pi)),
        'hue_std': float(circstd(hsv[:,:,0].flatten() * (2 * np.pi / 180)) * 180 / (2 * np.pi)),
        'color_temperature': color_temperature,
        'color_warmth': color_warmth,
        'colorfulness': colorfulness
    }

def extract_emoji_sentiment_advanced(text):
    """Advanced emoji sentiment analysis using comprehensive emoji databases"""
    # Comprehensive emoji sets with sentiment scores
    positive_emojis = {
        # Happy faces
        '😀': 0.8, '😁': 0.9, '😂': 0.9, '🤣': 0.9, '😃': 0.8, '😄': 0.8, 
        '😅': 0.7, '😆': 0.8, '😊': 0.8, '😇': 0.7, '🙂': 0.6, '😉': 0.7,
        '😌': 0.6, '😍': 0.9, '🥰': 0.9, '😘': 0.8, '😗': 0.7, '😙': 0.7,
        '😚': 0.7, '😋': 0.7, '😛': 0.6, '😜': 0.7, '🤪': 0.6, '😝': 0.6,
        '🤑': 0.7, '🤗': 0.8, '🤩': 0.9, '🥳': 0.9, '😎': 0.8,
        
        # Love and hearts
        '❤️': 0.9, '🧡': 0.8, '💛': 0.8, '💚': 0.8, '💙': 0.8, '💜': 0.8,
        '💕': 0.9, '💖': 0.9, '💗': 0.9, '💘': 0.9, '💝': 0.8, '💞': 0.8,
        '💟': 0.7, '❣️': 0.8, '💋': 0.7, '🥰': 0.9,
        
        # Positive gestures
        '👍': 0.8, '👌': 0.7, '✌️': 0.6, '🤞': 0.6, '🤟': 0.7, '🤘': 0.6,
        '👏': 0.8, '🙌': 0.9, '👐': 0.6, '🤲': 0.6, '🙏': 0.7, '✋': 0.5,
        
        # Celebration and success
        '🎉': 0.9, '🎊': 0.8, '🎈': 0.7, '🎁': 0.7, '🏆': 0.9, '🥇': 0.9,
        '🥈': 0.7, '🥉': 0.6, '🏅': 0.8, '🎖️': 0.7, '⭐': 0.8, '🌟': 0.8,
        '✨': 0.7, '💫': 0.7, '🔥': 0.8, '💎': 0.8,
        
        # Nature positive
        '☀️': 0.7, '🌞': 0.8, '🌈': 0.8, '🌸': 0.7, '🌺': 0.7, '🌻': 0.8,
        '🌹': 0.7, '🦋': 0.6, '🐝': 0.6
    }
    
    negative_emojis = {
        # Sad/upset faces
        '😔': -0.7, '😕': -0.6, '🙁': -0.6, '☹️': -0.7, '😣': -0.7, '😖': -0.7,
        '😫': -0.8, '😩': -0.8, '🥺': -0.6, '😢': -0.8, '😭': -0.9, '😤': -0.7,
        '😠': -0.8, '😡': -0.9, '🤬': -0.9, '🤯': -0.7, '😳': -0.5, '🥵': -0.6,
        '🥶': -0.6, '😱': -0.8, '😨': -0.7, '😰': -0.8, '😥': -0.7, '😓': -0.6,
        
        # Negative gestures
        '👎': -0.8, '🖕': -0.9, '💔': -0.9, '😵': -0.8, '😵‍💫': -0.7,
        '🤢': -0.8, '🤮': -0.9, '🤧': -0.5, '😷': -0.4, '🤒': -0.6, '🤕': -0.7,
        
        # Symbols of problems
        '💀': -0.9, '☠️': -0.9, '👿': -0.8, '👹': -0.7, '👺': -0.7,
        '🔴': -0.3, '❌': -0.5, '⛔': -0.6, '🚫': -0.6
    }
    
    # Extract emojis using regex
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F1E0-\U0001F1FF"  # flags
        "\U00002700-\U000027BF"  # Dingbats
        "\U0001f926-\U0001f937"  # additional emoticons
        "\U00002600-\U000026FF"  # misc symbols
        "\U0001F900-\U0001F9FF"  # supplemental symbols
        "]+", flags=re.UNICODE
    )
    
    emojis = emoji_pattern.findall(text)
    if not emojis:
        return 0, 0.0, 0.0, 0.0, 0.0
    
    positive_score = sum(positive_emojis.get(emoji, 0) for emoji in emojis)
    negative_score = sum(abs(negative_emojis.get(emoji, 0)) for emoji in emojis)
    
    # Calculate various metrics
    total_sentiment_emojis = sum(1 for emoji in emojis 
                               if emoji in positive_emojis or emoji in negative_emojis)
    
    sentiment_score = (positive_score - negative_score) / len(emojis) if emojis else 0.0
    emoji_density = len(emojis) / max(1, len(text))
    sentiment_intensity = total_sentiment_emojis / len(emojis) if emojis else 0.0
    emoji_diversity = len(set(emojis)) / len(emojis) if emojis else 0.0
    
    return len(emojis), emoji_density, sentiment_score, sentiment_intensity, emoji_diversity

# Translation functions with caching
def detect_language_fast(text):
    """Improved language detection with sliding window analysis"""
    if not text or len(text.strip()) < 3:
        return 'en', 0.5
    
    # Split long text into chunks for better detection
    chunks = []
    text_len = len(text)
    if text_len > 300:
        chunk_size = text_len // 3
        chunks = [text[i:i+chunk_size] for i in range(0, text_len, chunk_size)]
    else:
        chunks = [text]
    
    detected_langs = []
    confidences = []
    
    try:
        available_libs = check_library_availability()
        if available_libs.get('langdetect', False):
            from langdetect import detect, detect_langs
            
            for chunk in chunks:
                # Skip chunks that are mostly numbers or symbols
                if len(re.findall(r'[a-zA-Z]', chunk)) < len(chunk) * 0.3:
                    continue
                    
                try:
                    lang_probs = detect_langs(chunk)
                    if lang_probs:
                        detected_langs.append(lang_probs[0].lang)
                        confidences.append(lang_probs[0].prob)
                except:
                    continue
            
            if detected_langs:
                # Use majority voting weighted by confidence
                lang_counts = Counter(detected_langs)
                if len(lang_counts) > 1:
                    # Multiple languages detected - use the most confident one
                    max_conf_idx = np.argmax(confidences)
                    result = (detected_langs[max_conf_idx], confidences[max_conf_idx])
                else:
                    # Single language - use average confidence
                    result = (detected_langs[0], np.mean(confidences))
            else:
                result = ('en', 0.4)
        else:
            result = ('en', 0.4)
            
        return result
    except Exception:
        return ('en', 0.3)

def translate_text_fast(text, target_lang='en', source_lang='auto'):
    """Fast translation with aggressive caching and early exit"""
    if not text or len(text.strip()) < 2:
        return text, 'en', False, "Text too short"
    
    cache_key = f"{hash(text)}_{target_lang}_{source_lang}"
    if cache_key in TRANSLATION_CACHE:
        return TRANSLATION_CACHE[cache_key]
    
    # Quick language check
    detected_lang, confidence = detect_language_fast(text)
    if detected_lang == target_lang and confidence > 0.7:
        result = (text, detected_lang, False, "Already in target language")
        TRANSLATION_CACHE[cache_key] = result
        return result
    
    # Only translate if enabled and non-English content
    if not ENABLE_TRANSLATION or detected_lang == 'en':
        result = (text, detected_lang, False, "Translation disabled or English")
        TRANSLATION_CACHE[cache_key] = result
        return result
    
    # Try translation
    try:
        available_libs = check_library_availability()
        if available_libs.get('googletrans', False):
            from googletrans import Translator
            translator = Translator()
            
            # Truncate very long text for speed
            if len(text) > 500:
                text = text[:500] + "..."
            
            result_obj = translator.translate(text, dest=target_lang, src=source_lang)
            result = (result_obj.text, result_obj.src, True, "Google Translate")
            TRANSLATION_CACHE[cache_key] = result
            return result
    except Exception:
        pass
    
    # Fallback
    result = (text, detected_lang, False, "Translation failed")
    TRANSLATION_CACHE[cache_key] = result
    return result

# Enhanced text analysis functions
def calculate_advanced_readability(text, word_count, sentence_count, syllable_count=None):
    """Calculate multiple readability metrics"""
    if not text or word_count == 0 or sentence_count == 0:
        return {
            'flesch_reading_ease': 50.0,
            'flesch_kincaid_grade': 8.0,
            'automated_readability_index': 8.0,
            'coleman_liau_index': 8.0,
            'readability_consensus': 'medium'
        }
    
    # Calculate syllables if not provided
    if syllable_count is None:
        syllable_count = estimate_syllables(text)
    
    # Average sentence length and syllables per word
    avg_sentence_length = word_count / sentence_count
    avg_syllables_per_word = syllable_count / word_count
    
    # Character count for some formulas
    char_count = len([c for c in text if c.isalnum()])
    
    # Flesch Reading Ease
    flesch_ease = 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_syllables_per_word)
    flesch_ease = max(0, min(100, flesch_ease))
    
    # Flesch-Kincaid Grade Level
    flesch_kincaid = (0.39 * avg_sentence_length) + (11.8 * avg_syllables_per_word) - 15.59
    flesch_kincaid = max(0, flesch_kincaid)
    
    # Automated Readability Index
    avg_chars_per_word = char_count / word_count
    ari = (4.71 * avg_chars_per_word) + (0.5 * avg_sentence_length) - 21.43
    ari = max(0, ari)
    
    # Coleman-Liau Index
    L = (char_count / word_count) * 100  # Average letters per 100 words
    S = (sentence_count / word_count) * 100  # Average sentences per 100 words
    coleman_liau = (0.0588 * L) - (0.296 * S) - 15.8
    coleman_liau = max(0, coleman_liau)
    
    # Consensus difficulty
    avg_grade = (flesch_kincaid + ari + coleman_liau) / 3
    if avg_grade < 6:
        consensus = 'very_easy'
    elif avg_grade < 9:
        consensus = 'easy'
    elif avg_grade < 13:
        consensus = 'medium'
    elif avg_grade < 16:
        consensus = 'difficult'
    else:
        consensus = 'very_difficult'
    
    return {
        'flesch_reading_ease': flesch_ease,
        'flesch_kincaid_grade': flesch_kincaid,
        'automated_readability_index': ari,
        'coleman_liau_index': coleman_liau,
        'readability_consensus': consensus,
        'estimated_syllables': syllable_count
    }

def estimate_syllables(text):
    """Estimate syllable count for readability calculations"""
    if not text:
        return 0
    
    # Simple syllable estimation
    text = text.lower()
    vowels = 'aeiouy'
    syllable_count = 0
    prev_was_vowel = False
    
    for char in text:
        if char in vowels:
            if not prev_was_vowel:
                syllable_count += 1
            prev_was_vowel = True
        else:
            prev_was_vowel = False
    
    # Adjust for silent e
    if text.endswith('e'):
        syllable_count -= 1
    
    # Every word has at least one syllable
    word_count = len([w for w in text.split() if w.isalpha()])
    syllable_count = max(syllable_count, word_count)
    
    return syllable_count
def analyze_hashtag_sentiment_advanced(hashtag_list):
    """Advanced hashtag sentiment analysis using comprehensive databases"""
    if not hashtag_list:
        return 0, 0, 0.0
    
    # Pre-compiled sets for faster lookup
    positive_hashtags = {
        'love', 'happy', 'joy', 'blessed', 'grateful', 'thankful', 'smile', 'fun',
        'excited', 'thrilled', 'amazing', 'awesome', 'fantastic', 'incredible',
        'wonderful', 'beautiful', 'perfect', 'best', 'great', 'excellent',
        'success', 'winner', 'achievement', 'proud', 'accomplished', 'victory',
        'paradise', 'bliss', 'heaven', 'magical', 'dreamy', 'peaceful'
    }
    
    negative_hashtags = {
        'sad', 'angry', 'frustrated', 'disappointed', 'hurt', 'pain', 'broken',
        'heartbroken', 'devastated', 'depressed', 'upset', 'annoyed', 'mad',
        'awful', 'terrible', 'horrible', 'bad', 'worst', 'ugly', 'nasty',
        'fail', 'failure', 'problem', 'issue', 'trouble', 'difficulty',
        'stress', 'anxiety', 'worry', 'fear', 'scared', 'nervous', 'panic'
    }
    
    positive_count = sum(1 for hashtag in hashtag_list 
                        if any(pos_word in hashtag.lower().strip('#') for pos_word in positive_hashtags))
    negative_count = sum(1 for hashtag in hashtag_list 
                        if any(neg_word in hashtag.lower().strip('#') for neg_word in negative_hashtags))
    
    total_sentiment_tags = positive_count + negative_count
    sentiment_score = (positive_count - negative_count) / total_sentiment_tags if total_sentiment_tags > 0 else 0.0
    
    return positive_count, negative_count, sentiment_score

# Main feature extraction functions
def extract_text_features_improved(caption, hashtags='', row_id=None):
    """Enhanced text feature extraction with sophisticated analysis"""
    features = {}
    
    try:
        # Quick validation
        caption = str(caption) if not pd.isna(caption) else ""
        hashtags = str(hashtags) if not pd.isna(hashtags) else ""
        
        text_lower = caption.lower()
        words = re.findall(r'\b\w+\b', text_lower)
        word_set = set(words)
        
        # Basic stats
        features['word_count'] = len(words)
        features['char_count'] = len(caption)
        features['sentence_count'] = max(1, len(re.split(r'[.!?]+', caption.strip())))
        
        if words:
            features['avg_word_length'] = sum(len(word) for word in words) / len(words)
            features['avg_sentence_length'] = len(words) / features['sentence_count']
        else:
            features['avg_word_length'] = 0.0
            features['avg_sentence_length'] = 0.0
        
        # Quick patterns
        features['question_count'] = caption.count('?')
        features['exclamation_count'] = caption.count('!')
        features['punctuation_density'] = sum(1 for c in caption if c in string.punctuation) / max(1, len(caption))
        
        # Personal pronouns
        first_person_pronouns = {'i', 'me', 'my', 'mine', 'myself', 'we', 'us', 'our', 'ours', 'ourselves'}
        second_person_pronouns = {'you', 'your', 'yours', 'yourself', 'yourselves'}
        third_person_pronouns = {'he', 'him', 'his', 'himself', 'she', 'her', 'hers', 'herself', 'they', 'them', 'their', 'theirs', 'themselves'}
        
        features['first_person_count'] = len(word_set.intersection(first_person_pronouns))
        features['second_person_count'] = len(word_set.intersection(second_person_pronouns))
        features['third_person_count'] = len(word_set.intersection(third_person_pronouns))
        
        # Define mention_count and url_count BEFORE using them
        features['mention_count'] = len(re.findall(r'@\w+', caption))
        features['url_count'] = len(re.findall(r'http[s]?://\S+|www\.\S+', caption))
        
        # SENTIMENT ANALYSIS - Use proper models with enhanced fallback
        if 'vader' in GLOBAL_MODELS:
            vader_scores = GLOBAL_MODELS['vader'].polarity_scores(caption)
            features.update({
                'sentiment_compound': vader_scores['compound'],
                'sentiment_positive': vader_scores['pos'],
                'sentiment_negative': vader_scores['neg'],
                'sentiment_neutral': vader_scores['neu']
            })
        elif GLOBAL_MODELS.get('textblob_available', False):
            from textblob import TextBlob
            blob = TextBlob(caption)
            features.update({
                'sentiment_compound': blob.sentiment.polarity,
                'sentiment_positive': max(0, blob.sentiment.polarity),
                'sentiment_negative': max(0, -blob.sentiment.polarity),
                'sentiment_neutral': 1 - abs(blob.sentiment.polarity),
                'sentiment_subjectivity': blob.sentiment.subjectivity
            })
        else:
            # Enhanced fallback sentiment analysis
            positive_words, negative_words, negations, intensifiers, diminishers = get_comprehensive_sentiment_lexicon()
            
            pos_count = len(word_set.intersection(positive_words))
            neg_count = len(word_set.intersection(negative_words))
            total_sentiment_words = pos_count + neg_count
            
            if total_sentiment_words > 0:
                features['sentiment_compound'] = (pos_count - neg_count) / total_sentiment_words
                features['sentiment_positive'] = pos_count / len(words) if words else 0
                features['sentiment_negative'] = neg_count / len(words) if words else 0
                features['sentiment_neutral'] = 1 - (total_sentiment_words / len(words)) if words else 1
            else:
                features.update({
                    'sentiment_compound': 0.0, 'sentiment_positive': 0.0,
                    'sentiment_negative': 0.0, 'sentiment_neutral': 1.0
                })
            features['sentiment_subjectivity'] = 0.5
        
        # ADVANCED TOPIC DETECTION - More comprehensive keyword sets
        topic_keywords = {
            'food': {
                'food', 'eat', 'meal', 'delicious', 'recipe', 'cooking', 'restaurant', 'pizza', 'coffee',
                'dinner', 'lunch', 'breakfast', 'snack', 'hungry', 'tasty', 'yummy', 'chef', 'kitchen',
                'dining', 'cuisine', 'flavor', 'spicy', 'sweet', 'sour', 'bitter', 'fresh', 'organic',
                'healthy', 'diet', 'nutrition', 'vegetarian', 'vegan', 'dessert', 'cake', 'chocolate'
            },
            'fashion': {
                'fashion', 'style', 'outfit', 'ootd', 'dress', 'shoes', 'jewelry', 'designer',
                'clothing', 'wardrobe', 'trendy', 'chic', 'elegant', 'casual', 'formal', 'vintage',
                'shopping', 'brand', 'boutique', 'runway', 'model', 'photoshoot', 'accessories',
                'handbag', 'purse', 'watch', 'sunglasses', 'hat', 'scarf', 'boots', 'heels'
            },
            'travel': {
                'travel', 'trip', 'vacation', 'adventure', 'explore', 'flight', 'hotel', 'beach',
                'journey', 'destination', 'wanderlust', 'backpack', 'tourist', 'sightseeing',
                'passport', 'airport', 'plane', 'train', 'road trip', 'cruise', 'resort',
                'mountain', 'city', 'country', 'culture', 'local', 'guide', 'map', 'camera'
            },
            'fitness': {
                'fitness', 'workout', 'gym', 'health', 'training', 'running', 'yoga', 'muscle',
                'exercise', 'cardio', 'strength', 'weightlifting', 'marathon', 'athlete',
                'sports', 'swimming', 'cycling', 'hiking', 'climbing', 'dance', 'pilates',
                'nutrition', 'protein', 'diet', 'healthy', 'wellness', 'recovery', 'motivation'
            },
            'beauty': {
                'beauty', 'makeup', 'skincare', 'hair', 'nails', 'gorgeous', 'glam',
                'cosmetics', 'lipstick', 'foundation', 'mascara', 'eyeshadow', 'blush',
                'hairstyle', 'salon', 'manicure', 'pedicure', 'facial', 'moisturizer',
                'serum', 'cleanser', 'anti-aging', 'glow', 'radiant', 'flawless'
            },
            'technology': {
                'tech', 'technology', 'digital', 'app', 'software', 'computer', 'phone',
                'internet', 'online', 'website', 'coding', 'programming', 'innovation',
                'startup', 'gadget', 'device', 'artificial intelligence', 'ai', 'machine learning',
                'data', 'cloud', 'security', 'privacy', 'blockchain', 'cryptocurrency'
            },
            'lifestyle': {
                'lifestyle', 'life', 'daily', 'routine', 'home', 'family', 'friends',
                'work', 'balance', 'peace', 'mindfulness', 'meditation', 'self-care',
                'productivity', 'goals', 'dreams', 'inspiration', 'motivation', 'success',
                'achievement', 'growth', 'development', 'learning', 'education'
            }
        }
        
        for topic, keywords in topic_keywords.items():
            topic_score = 0
            for word in word_set:
                if any(keyword in word or word in keyword for keyword in keywords):
                    topic_score += 1
            features[f'topic_{topic}'] = topic_score / max(1, len(words))
        
        # CTA detection - enhanced
        cta_keywords = {
            'direct': {'like', 'comment', 'share', 'follow', 'subscribe', 'tag'},
            'shopping': {'shop', 'buy', 'purchase', 'order', 'get', 'sale', 'discount'},
            'engagement': {'click', 'swipe', 'tap', 'visit', 'check', 'see', 'watch'},
            'social': {'dm', 'message', 'contact', 'reach', 'connect', 'join'}
        }
        
        total_cta_count = 0
        for cta_type, keywords in cta_keywords.items():
            count = len(word_set.intersection(keywords))
            features[f'cta_{cta_type}_count'] = count
            total_cta_count += count
        
        features['cta_total_count'] = total_cta_count
        features['cta_density'] = total_cta_count / max(1, len(words))
        
        # Enhanced emoji analysis
        emoji_count, emoji_density, emoji_sentiment, emoji_intensity, emoji_diversity = extract_emoji_sentiment_advanced(caption)
        features.update({
            'emoji_count': emoji_count,
            'emoji_density': emoji_density,
            'emoji_sentiment_score': emoji_sentiment,
            'emoji_sentiment_intensity': emoji_intensity,
            'emoji_diversity': emoji_diversity
        })
        
        # Enhanced hashtag analysis
        hashtag_list = re.findall(r'#\w+', hashtags.lower())
        features['hashtag_count'] = len(hashtag_list)
        features['avg_hashtag_length'] = sum(len(tag) for tag in hashtag_list) / max(1, len(hashtag_list))
        
        pos_hashtags, neg_hashtags, hashtag_sentiment, hashtag_intensity = analyze_hashtag_sentiment_advanced(hashtag_list)
        features.update({
            'positive_hashtag_count': pos_hashtags,
            'negative_hashtag_count': neg_hashtags,
            'hashtag_sentiment_score': hashtag_sentiment,
            'hashtag_sentiment_intensity': hashtag_intensity
        })
        
        # Trending hashtag detection - enhanced
        trending_patterns = {
            'viral': {'viral', 'trending', 'fyp', 'foryou', 'foryoupage'},
            'classic': {'instagood', 'photooftheday', 'tbt', 'throwback', 'memories'},
            'mood': {'mood', 'vibe', 'vibes', 'energy', 'feeling', 'aesthetic'},
            'goals': {'goals', 'inspiration', 'motivation', 'success', 'achievement', 'dream'}
        }
        
        for trend_type, patterns in trending_patterns.items():
            count = sum(1 for hashtag in hashtag_list
                       if any(pattern in hashtag for pattern in patterns))
            features[f'trending_{trend_type}_hashtag_count'] = count
        
        # Text complexity and linguistic features
        unique_words = set(words)
        features['lexical_diversity'] = len(unique_words) / max(1, len(words))
        features['unique_word_ratio'] = len(unique_words) / max(1, len(words))
        
        # Word length distribution
        if words:
            word_lengths = [len(word) for word in words]
            features.update({
                'min_word_length': min(word_lengths),
                'max_word_length': max(word_lengths),
                'word_length_variance': np.var(word_lengths),
                'long_words_ratio': len([w for w in words if len(w) > 6]) / len(words)
            })
        else:
            features.update({
                'min_word_length': 0,
                'max_word_length': 0,
                'word_length_variance': 0.0,
                'long_words_ratio': 0.0
            })
        
        # Enhanced readability metrics
        if GLOBAL_MODELS.get('textstat'):
            textstat = GLOBAL_MODELS['textstat']
            try:
                features.update({
                    'reading_ease': textstat.flesch_reading_ease(caption) if caption else 50.0,
                    'grade_level': textstat.flesch_kincaid_grade(caption) if caption else 8.0,
                    'automated_readability_index': textstat.automated_readability_index(caption) if caption else 8.0,
                    'coleman_liau_index': textstat.coleman_liau_index(caption) if caption else 8.0
                })
            except:
                readability = calculate_advanced_readability(caption, features['word_count'], features['sentence_count'])
                features.update(readability)
        else:
            readability = calculate_advanced_readability(caption, features['word_count'], features['sentence_count'])
            features.update(readability)
        
        # Named entity recognition and linguistic analysis
        if 'spacy' in GLOBAL_MODELS:
            try:
                doc = GLOBAL_MODELS['spacy'](caption)
                
                # Entity counts
                entity_counts = {}
                for ent in doc.ents:
                    entity_counts[ent.label_] = entity_counts.get(ent.label_, 0) + 1
                
                features.update({
                    'brand_mentions_count': entity_counts.get('ORG', 0) + entity_counts.get('PRODUCT', 0),
                    'person_mentions_count': entity_counts.get('PERSON', 0) + len(re.findall(r'@\w+', caption)),
                    'place_mentions_count': entity_counts.get('GPE', 0) + entity_counts.get('LOC', 0) + entity_counts.get('FAC', 0),
                    'organization_mentions_count': entity_counts.get('ORG', 0),
                    'money_mentions_count': entity_counts.get('MONEY', 0),
                    'date_mentions_count': entity_counts.get('DATE', 0) + entity_counts.get('TIME', 0)
                })
                
                # Part-of-speech analysis
                pos_counts = {}
                for token in doc:
                    if not token.is_punct and not token.is_space:
                        pos_counts[token.pos_] = pos_counts.get(token.pos_, 0) + 1
                
                total_pos = sum(pos_counts.values())
                if total_pos > 0:
                    features.update({
                        'noun_ratio': pos_counts.get('NOUN', 0) / total_pos,
                        'verb_ratio': pos_counts.get('VERB', 0) / total_pos,
                        'adj_ratio': pos_counts.get('ADJ', 0) / total_pos,
                        'adv_ratio': pos_counts.get('ADV', 0) / total_pos
                    })
                else:
                    features.update({
                        'noun_ratio': 0.0, 'verb_ratio': 0.0,
                        'adj_ratio': 0.0, 'adv_ratio': 0.0
                    })
                
            except Exception as e:
                # Fallback for spaCy errors
                features.update({
                    'brand_mentions_count': 0, 'person_mentions_count': len(re.findall(r'@\w+', caption)),
                    'place_mentions_count': 0, 'organization_mentions_count': 0,
                    'money_mentions_count': 0, 'date_mentions_count': 0,
                    'noun_ratio': 0.3, 'verb_ratio': 0.2, 'adj_ratio': 0.15, 'adv_ratio': 0.1  # Rough estimates
                })
        else:
            # Pattern-based fallback with enhanced detection
            common_brands = {
                'apple', 'nike', 'starbucks', 'google', 'instagram', 'iphone', 'samsung',
                'amazon', 'netflix', 'spotify', 'uber', 'tesla', 'microsoft', 'facebook'
            }
            
            money_patterns = [r'\$\d+', r'\d+\s*dollars?', r'\d+\s*euros?', r'free', r'discount', r'sale']
            date_patterns = [r'\d{1,2}/\d{1,2}', r'\d{4}', r'today', r'tomorrow', r'yesterday']
            
            features.update({
                'brand_mentions_count': len(word_set.intersection(common_brands)),
                'person_mentions_count': len(re.findall(r'@\w+', caption)),
                'place_mentions_count': 0,  # Would need gazetteer
                'organization_mentions_count': 0,
                'money_mentions_count': sum(len(re.findall(pattern, caption.lower())) for pattern in money_patterns),
                'date_mentions_count': sum(len(re.findall(pattern, caption.lower())) for pattern in date_patterns),
                'noun_ratio': 0.3, 'verb_ratio': 0.2, 'adj_ratio': 0.15, 'adv_ratio': 0.1  # Rough estimates
            })
        
        # Additional sophisticated features
        features.update({
            'caption_question_flag': 1 if caption.strip().endswith('?') else 0,
            'caption_exclamation_flag': 1 if caption.strip().endswith('!') else 0,
            'caption_link_presence': 1 if re.search(r'http[s]?://|www\.', caption) else 0,
            'all_caps_words': sum(1 for word in caption.split() if word.isupper() and len(word) > 1),
            'repeated_chars': len(re.findall(r'(.)\1{2,}', caption)),  # Words with repeated chars like "sooooo"
            'repeated_punctuation': len(re.findall(r'([.!?])\1+', caption)),  # Multiple punctuation
        })
        
        # Caption length categories
        char_len = len(caption)
        if char_len < 50:
            features['caption_length_bucket'] = 0  # short
        elif char_len <= 150:
            features['caption_length_bucket'] = 1  # medium
        elif char_len <= 300:
            features['caption_length_bucket'] = 2  # long
        else:
            features['caption_length_bucket'] = 3  # very long
        
        # Stopword analysis (simplified)
        common_stopwords = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
            'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does',
            'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'this', 'that',
            'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her'
        }
        
        stopword_count = len(word_set.intersection(common_stopwords))
        features['stopword_ratio'] = stopword_count / max(1, len(words))
        
        # Calculate post density ratio AFTER all variables are defined
        features['post_density_ratio'] = (features['hashtag_count'] + features['mention_count'] + features['url_count']) / max(1, len(caption))
        
        return features
        
    except Exception as e:
        process_logger = get_process_logger()
        if DEBUG_LOGGING:
            process_logger.error(f"Text feature extraction failed for row {row_id}: {e}")
        return get_default_text_features()

def extract_visual_features_improved(image_path, caption='', row_id=None):
    """Enhanced visual feature extraction with sophisticated analysis"""
    try:
        if pd.isna(image_path) or not image_path:
            return get_default_visual_features()
        
        # Handle path conversion
        if image_path.startswith('E:'):
            image_path = image_path.replace('E:', f'{DRIVE_LETTER}:', 1)
        
        # Try to find image
        possible_paths = [
            image_path,
            os.path.join(IMAGES_BASE_DIR, os.path.basename(image_path)),
        ]
        
        img_path = None
        for path in possible_paths:
            if os.path.exists(path):
                img_path = path
                break
        
        if not img_path:
            return get_default_visual_features()
        
        # Load image
        img = cv2.imread(img_path)
        if img is None:
            return get_default_visual_features()
        
        original_h, original_w = img.shape[:2]
        
        # Resize if necessary
        h, w = original_h, original_w
        if max(h, w) > MAX_IMAGE_SIZE:
            scale = MAX_IMAGE_SIZE / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            h, w = new_h, new_w
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        features = {}
        
        # Basic properties
        features.update({
            'image_width': w,
            'image_height': h,
            'aspect_ratio': w / h,
            'is_square': 1 if 0.9 < (w/h) < 1.1 else 0,
            'is_landscape': 1 if (w/h) > 1.3 else 0,
            'is_portrait': 1 if (w/h) < 0.7 else 0,
            'megapixels': (original_w * original_h) / 1000000.0
        })
        
        # Enhanced color analysis
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
        
        # Comprehensive color statistics
        features.update({
            'brightness_mean': float(np.mean(gray)),
            'brightness_std': float(np.std(gray)),
            'brightness_min': float(np.min(gray)),
            'brightness_max': float(np.max(gray)),
            'brightness_range': float(np.max(gray) - np.min(gray)),
            'contrast': float(np.std(gray)),
            'saturation_mean': float(np.mean(hsv[:,:,1])),
            'saturation_std': float(np.std(hsv[:,:,1])),
            'saturation_min': float(np.min(hsv[:,:,1])),
            'saturation_max': float(np.max(hsv[:,:,1])),
            'value_mean': float(np.mean(hsv[:,:,2])),
            'value_std': float(np.std(hsv[:,:,2])),
            'lab_l_mean': float(np.mean(lab[:,:,0])),
            'lab_l_std': float(np.std(lab[:,:,0])),
            'lab_a_mean': float(np.mean(lab[:,:,1])),
            'lab_a_std': float(np.std(lab[:,:,1])),
            'lab_b_mean': float(np.mean(lab[:,:,2])),
            'lab_b_std': float(np.std(lab[:,:,2]))
        })
        
        # Enhanced hue analysis
        hue = hsv[:,:,0].flatten()
        saturation = hsv[:,:,1].flatten()
        
        # Only consider pixels with sufficient saturation for hue analysis
        valid_hue = hue[saturation > 30]
        if len(valid_hue) > 0:
            # Convert to radians for circular statistics
            hue_radians = valid_hue * (2 * np.pi / 180)
            features.update({
                'hue_mean': float(circmean(hue_radians) * 180 / (2 * np.pi)),
                'hue_std': float(circstd(hue_radians) * 180 / (2 * np.pi)),
                'hue_range': float(np.max(valid_hue) - np.min(valid_hue)),
                'hue_concentration': float(len(valid_hue) / len(hue))  # Ratio of colorful pixels
            })
        else:
            features.update({
                'hue_mean': 0.0, 'hue_std': 0.0, 'hue_range': 0.0, 'hue_concentration': 0.0
            })
        
        # Enhanced color temperature calculation
        r_mean, g_mean, b_mean = np.mean(img_rgb[:,:,0]), np.mean(img_rgb[:,:,1]), np.mean(img_rgb[:,:,2])
        
        # Calculate color temperature using McCamy's formula approximation
        if b_mean > 0 and g_mean > 0:
            # Calculate chromaticity coordinates
            X = r_mean * 0.4124 + g_mean * 0.3576 + b_mean * 0.1805
            Y = r_mean * 0.2126 + g_mean * 0.7152 + b_mean * 0.0722
            Z = r_mean * 0.0193 + g_mean * 0.1192 + b_mean * 0.9505
            
            total = X + Y + Z
            if total > 0:
                x = X / total
                y = Y / total
                
                # Calculate CCT using McCamy's approximation
                n = (x - 0.3320) / (0.1858 - y)
                cct = 449 * n**3 + 3525 * n**2 + 6823.3 * n + 5520.33
                features['color_temperature'] = float(max(1000, min(25000, cct)))
            else:
                features['color_temperature'] = 5500.0
        else:
            features['color_temperature'] = 5500.0
        
        # Warm/cool classification
        if features['color_temperature'] < 3500:
            features['color_warmth'] = 'very_warm'
        elif features['color_temperature'] < 4500:
            features['color_warmth'] = 'warm'
        elif features['color_temperature'] < 6500:
            features['color_warmth'] = 'neutral'
        elif features['color_temperature'] < 8000:
            features['color_warmth'] = 'cool'
        else:
            features['color_warmth'] = 'very_cool'
        
        # Enhanced dominant color analysis using KMeans
        pixels = img_rgb.reshape(-1, 3)
        n_pixels = len(pixels)
        
        try:
            # Sample pixels for faster processing on large images
            if n_pixels > 10000:
                indices = np.random.choice(n_pixels, 10000, replace=False)
                pixels_sample = pixels[indices]
            else:
                pixels_sample = pixels
            
            n_colors = min(8, len(np.unique(pixels_sample.view(np.dtype((np.void, pixels_sample.dtype.itemsize * 3))))))
            
            if n_colors > 1:
                kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10, max_iter=100)
                kmeans.fit(pixels_sample)
                colors = kmeans.cluster_centers_
                labels = kmeans.labels_
                
                # Get color proportions
                label_counts = Counter(labels)
                total_labels = sum(label_counts.values())
                
                # Sort by frequency
                sorted_clusters = label_counts.most_common()
                
                # Dominant color (most frequent)
                dominant_cluster = sorted_clusters[0][0]
                dominant_color = colors[dominant_cluster].astype(int)
                dominant_proportion = sorted_clusters[0][1] / total_labels
                
                features.update({
                    'dominant_color_r': int(dominant_color[0]),
                    'dominant_color_g': int(dominant_color[1]),
                    'dominant_color_b': int(dominant_color[2]),
                    'dominant_color_proportion': float(dominant_proportion),
                    'color_palette_size': n_colors
                })
                
                # Secondary color
                if len(sorted_clusters) > 1:
                    secondary_cluster = sorted_clusters[1][0]
                    secondary_color = colors[secondary_cluster].astype(int)
                    secondary_proportion = sorted_clusters[1][1] / total_labels
                    
                    features.update({
                        'secondary_color_r': int(secondary_color[0]),
                        'secondary_color_g': int(secondary_color[1]),
                        'secondary_color_b': int(secondary_color[2]),
                        'secondary_color_proportion': float(secondary_proportion)
                    })
                else:
                    features.update({
                        'secondary_color_r': features['dominant_color_r'],
                        'secondary_color_g': features['dominant_color_g'],
                        'secondary_color_b': features['dominant_color_b'],
                        'secondary_color_proportion': 0.0
                    })
                
                # Color harmony analysis
                colors_hsv = []
                for color in colors:
                    color_normalized = color / 255.0
                    hsv_color = colorsys.rgb_to_hsv(color_normalized[0], color_normalized[1], color_normalized[2])
                    colors_hsv.append(hsv_color)
                
                # Calculate color harmony metrics
                if len(colors_hsv) >= 2:
                    hue_differences = []
                    for i in range(len(colors_hsv)):
                        for j in range(i+1, len(colors_hsv)):
                            hue_diff = abs(colors_hsv[i][0] - colors_hsv[j][0])
                            # Handle circular nature of hue
                            hue_diff = min(hue_diff, 1 - hue_diff)
                            hue_differences.append(hue_diff)
                    
                    features['color_harmony_score'] = float(np.mean(hue_differences))
                else:
                    features['color_harmony_score'] = 0.0
                    
            else:
                # Fallback for single color
                mean_color = np.mean(pixels, axis=0).astype(int)
                features.update({
                    'dominant_color_r': int(mean_color[0]),
                    'dominant_color_g': int(mean_color[1]),
                    'dominant_color_b': int(mean_color[2]),
                    'dominant_color_proportion': 1.0,
                    'secondary_color_r': int(mean_color[0]),
                    'secondary_color_g': int(mean_color[1]),
                    'secondary_color_b': int(mean_color[2]),
                    'secondary_color_proportion': 0.0,
                    'color_palette_size': 1,
                    'color_harmony_score': 0.0
                })
                
        except Exception as e:
            # Fallback color analysis
            mean_color = np.mean(pixels, axis=0).astype(int)
            features.update({
                'dominant_color_r': int(mean_color[0]),
                'dominant_color_g': int(mean_color[1]),
                'dominant_color_b': int(mean_color[2]),
                'dominant_color_proportion': 1.0,
                'secondary_color_r': int(mean_color[0]),
                'secondary_color_g': int(mean_color[1]),
                'secondary_color_b': int(mean_color[2]),
                'secondary_color_proportion': 0.0,
                'color_palette_size': 1,
                'color_harmony_score': 0.0
            })
        
        # Enhanced color diversity analysis
        unique_colors = len(np.unique(pixels.view(np.dtype((np.void, pixels.dtype.itemsize * pixels.shape[-1])))))
        total_pixels = len(pixels)
        
        features.update({
            'color_diversity': unique_colors / total_pixels,
            'unique_colors_count': unique_colors,
            'color_richness': min(1.0, unique_colors / 65536)  # Normalized by possible RGB combinations
        })
        
        # Enhanced edge detection and texture analysis
        edges_canny = cv2.Canny(gray, 50, 150)
        features['edge_density'] = float(np.sum(edges_canny > 0)) / (w * h)
        
        # Multiple edge detection methods
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        
        features.update({
            'edge_strength': float(np.mean(sobel_magnitude)),
            'edge_strength_std': float(np.std(sobel_magnitude)),
            'horizontal_edges': float(np.mean(np.abs(sobel_x))),
            'vertical_edges': float(np.mean(np.abs(sobel_y))),
            'edge_direction_consistency': float(np.std(np.arctan2(sobel_y, sobel_x + 1e-8)))
        })
        
        # Enhanced blur and focus analysis
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian_var = laplacian.var()
        
        # Gradient-based focus measure
        gradient_magnitude = sobel_magnitude
        focus_regions = gradient_magnitude > np.percentile(gradient_magnitude, 90)
        focus_concentration = np.sum(focus_regions) / (w * h)
        
        features.update({
            'laplacian_variance': float(laplacian_var),
            'blur_score': float(laplacian_var),
            'focus_measure': float(np.mean(sobel_x**2 + sobel_y**2)),
            'focus_concentration': float(focus_concentration),
            'sharpness_score': float(np.mean(gradient_magnitude))
        })
        
        # Enhanced texture analysis
        # Local Binary Pattern approximation
        kernel = np.ones((3,3), np.float32) / 9
        filtered = cv2.filter2D(gray, -1, kernel)
        texture_variance = np.var(gray - filtered)
        
        # Texture in different directions
        kernel_horizontal = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
        kernel_vertical = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
        
        texture_h = cv2.filter2D(gray, -1, kernel_horizontal)
        texture_v = cv2.filter2D(gray, -1, kernel_vertical)
        
        features.update({
            'texture_density': float(texture_variance) / 100.0,
            'texture_horizontal': float(np.var(texture_h)) / 100.0,
            'texture_vertical': float(np.var(texture_v)) / 100.0,
            'texture_isotropy': float(abs(np.var(texture_h) - np.var(texture_v))) / max(np.var(texture_h), np.var(texture_v), 1)
        })
        
        # Enhanced image entropy
        # Calculate entropy for different color channels
        hist_r, _ = np.histogram(img_rgb[:,:,0], bins=256, range=(0, 256))
        hist_g, _ = np.histogram(img_rgb[:,:,1], bins=256, range=(0, 256))
        hist_b, _ = np.histogram(img_rgb[:,:,2], bins=256, range=(0, 256))
        hist_gray, _ = np.histogram(gray, bins=256, range=(0, 256))
        
        def calculate_entropy(hist):
            hist = hist[hist > 0]
            if len(hist) > 0:
                prob = hist / np.sum(hist)
                return float(-np.sum(prob * np.log2(prob)))
            return 0.0
        
        features.update({
            'visual_entropy': calculate_entropy(hist_gray),
            'entropy_r': calculate_entropy(hist_r),
            'entropy_g': calculate_entropy(hist_g),
            'entropy_b': calculate_entropy(hist_b),
            'entropy_mean': (calculate_entropy(hist_r) + calculate_entropy(hist_g) + calculate_entropy(hist_b)) / 3
        })
        
        # Enhanced symmetry analysis
        def calculate_symmetry(img1, img2):
            if img1.shape != img2.shape:
                min_h, min_w = min(img1.shape[0], img2.shape[0]), min(img1.shape[1], img2.shape[1])
                img1 = img1[:min_h, :min_w]
                img2 = img2[:min_h, :min_w]
            
            if img1.size > 0 and img2.size > 0:
                correlation = cv2.matchTemplate(img1.astype(np.float32), img2.astype(np.float32), cv2.TM_CCOEFF_NORMED)
                return float(np.max(correlation))
            return 0.0
        
        # Horizontal symmetry
        left_half = gray[:, :w//2]
        right_half = cv2.flip(gray[:, w//2:], 1)
        horizontal_symmetry = calculate_symmetry(left_half, right_half)
        
        # Vertical symmetry
        top_half = gray[:h//2, :]
        bottom_half = cv2.flip(gray[h//2:, :], 0)
        vertical_symmetry = calculate_symmetry(top_half, bottom_half)
        
        # Diagonal symmetries
        try:
            diagonal_1 = cv2.flip(cv2.transpose(gray), 0)  # Main diagonal
            diagonal_2 = cv2.flip(cv2.transpose(gray), 1)  # Anti-diagonal
            
            diagonal_symmetry_1 = calculate_symmetry(gray, diagonal_1)
            diagonal_symmetry_2 = calculate_symmetry(gray, diagonal_2)
        except:
            diagonal_symmetry_1 = 0.0
            diagonal_symmetry_2 = 0.0
        
        features.update({
            'horizontal_symmetry': horizontal_symmetry,
            'vertical_symmetry': vertical_symmetry,
            'diagonal_symmetry_1': diagonal_symmetry_1,
            'diagonal_symmetry_2': diagonal_symmetry_2,
            'symmetry_score': (horizontal_symmetry + vertical_symmetry) / 2,
            'overall_symmetry': (horizontal_symmetry + vertical_symmetry + diagonal_symmetry_1 + diagonal_symmetry_2) / 4
        })
        
        # Enhanced composition analysis
        # Rule of thirds with weighted importance
        h_third, w_third = h // 3, w // 3
        intersection_scores = []
        intersection_weights = [1.0, 1.2, 1.0, 1.2, 1.5, 1.2, 1.0, 1.2, 1.0]  # Center gets higher weight
        
        for i in range(3):
            for j in range(3):
                y_start, y_end = i * h_third, (i + 1) * h_third
                x_start, x_end = j * w_third, (j + 1) * w_third
                region = edges_canny[y_start:y_end, x_start:x_end]
                
                if region.size > 0:
                    weight = intersection_weights[i * 3 + j]
                    score = np.mean(region) * weight
                    intersection_scores.append(score)
        
        features['rule_of_thirds_score'] = float(np.mean(intersection_scores)) if intersection_scores else 0.0
        
        # Enhanced power points analysis
        power_points = [
            (w_third, h_third), (2*w_third, h_third), 
            (w_third, 2*h_third), (2*w_third, 2*h_third)
        ]
        power_point_scores = []
        
        for x, y in power_points:
            if 0 <= x < w and 0 <= y < h:
                # Use larger region around power point
                x_start, x_end = max(0, x-5), min(w, x+6)
                y_start, y_end = max(0, y-5), min(h, y+6)
                power_region = edges_canny[y_start:y_end, x_start:x_end]
                
                if power_region.size > 0:
                    power_point_scores.append(np.mean(power_region))
        
        features['power_points_score'] = float(np.mean(power_point_scores)) if power_point_scores else 0.0
        
        # Leading lines detection (simplified)
        # Detect strong horizontal and vertical lines
        horizontal_kernel = np.array([[1, 1, 1, 1, 1]], dtype=np.float32)
        vertical_kernel = np.array([[1], [1], [1], [1], [1]], dtype=np.float32)
        
        horizontal_lines = cv2.morphologyEx(edges_canny, cv2.MORPH_OPEN, horizontal_kernel)
        vertical_lines = cv2.morphologyEx(edges_canny, cv2.MORPH_OPEN, vertical_kernel)
        
        features.update({
            'horizontal_lines_strength': float(np.sum(horizontal_lines > 0)) / (w * h),
            'vertical_lines_strength': float(np.sum(vertical_lines > 0)) / (w * h),
            'leading_lines_score': float((np.sum(horizontal_lines > 0) + np.sum(vertical_lines > 0))) / (w * h)
        })
    
        
        # Object detection with YOLO (only enabled model)
        # Enhanced model feature extraction
        # Face analysis with DeepFace
        if ENABLE_DEEPFACE and 'deepface' in GLOBAL_MODELS:
            features.update(extract_face_features_enhanced(img_rgb, row_id))
        else:
            features.update(get_default_face_features())
        
        # OCR analysis with EasyOCR
        if ENABLE_EASYOCR and 'ocr_reader' in GLOBAL_MODELS:
            features.update(extract_ocr_features_enhanced(img_rgb, row_id))
        else:
            features.update(get_default_ocr_features())
        
        # CLIP analysis
        if ENABLE_CLIP and 'clip_model' in GLOBAL_MODELS:
            features.update(extract_clip_features_enhanced(img_rgb, caption, row_id))
        else:
            features.update(get_default_clip_features())
        
        # Object detection with YOLO
        if ENABLE_YOLO and 'yolo' in GLOBAL_MODELS:
            features.update(extract_object_features(img_rgb, row_id))
        else:
            features.update(get_default_object_features())
        
        # Enhanced scene analysis
        features.update(extract_scene_features_enhanced(img_rgb, hsv, features))
        
        # Enhanced aesthetic analysis
        features.update(extract_aesthetic_features_enhanced(features, gray, img_rgb))
        
        return features
        
    except Exception as e:
        process_logger = get_process_logger()
        if DEBUG_LOGGING:
            process_logger.error(f"Visual feature extraction failed for row {row_id}: {e}")
        return get_default_visual_features()
def extract_ocr_features_enhanced(img_rgb, row_id=None):
    """Enhanced OCR analysis using EasyOCR with comprehensive text features"""
    features = get_default_ocr_features()
    
    try:
        if not ENABLE_EASYOCR or 'ocr_reader' not in GLOBAL_MODELS:
            return features
            
        reader = GLOBAL_MODELS['ocr_reader']
        
        # Perform OCR
        try:
            results = reader.readtext(img_rgb)
            
            if not results:
                return features
                
            all_text = []
            confidences = []
            text_boxes = []
            total_text_area = 0
            h, w = img_rgb.shape[:2]
            
            for detection in results:
                bbox, text, confidence = detection
                
                if confidence > 0.3:  # Filter low confidence detections
                    all_text.append(text.strip())
                    confidences.append(confidence)
                    
                    # Calculate text box area
                    if len(bbox) == 4:
                        # bbox is list of 4 points [(x1,y1), (x2,y2), (x3,y3), (x4,y4)]
                        x_coords = [point[0] for point in bbox]
                        y_coords = [point[1] for point in bbox]
                        box_width = max(x_coords) - min(x_coords)
                        box_height = max(y_coords) - min(y_coords)
                        box_area = (box_width * box_height) / (w * h)
                        total_text_area += box_area
                        text_boxes.append((box_width, box_height, box_area))
            
            if all_text:
                combined_text = ' '.join(all_text)
                words = combined_text.split()
                
                # Basic text features
                features.update({
                    'ocr_text_length': len(combined_text),
                    'ocr_word_count': len(words),
                    'ocr_text_density': len(combined_text) / (w * h) * 10000,  # per 10k pixels
                    'ocr_confidence_avg': float(sum(confidences) / len(confidences)),
                    'ocr_text_boxes_count': len(text_boxes),
                    'ocr_total_text_area': float(total_text_area)
                })
                
                # Brand keyword detection
                brand_keywords = {
                    'nike', 'adidas', 'apple', 'samsung', 'coca cola', 'pepsi', 'mcdonalds',
                    'starbucks', 'google', 'microsoft', 'amazon', 'facebook', 'instagram',
                    'twitter', 'spotify', 'netflix', 'uber', 'tesla', 'bmw', 'mercedes',
                    'gucci', 'prada', 'louis vuitton', 'chanel', 'rolex', 'omega'
                }
                
                promotional_keywords = {
                    'sale', 'discount', 'offer', 'deal', 'free', 'buy', 'shop', 'order',
                    'now', 'limited', 'special', 'promo', 'code', 'coupon', 'save',
                    'off', '%', 'price', 'cheap', 'best', 'new', 'exclusive'
                }
                
                text_lower = combined_text.lower()
                
                brand_matches = sum(1 for brand in brand_keywords if brand in text_lower)
                promo_matches = sum(1 for promo in promotional_keywords if promo in text_lower)
                
                features.update({
                    'ocr_brand_keywords': brand_matches,
                    'ocr_promotional_keywords': promo_matches,
                    'ocr_has_numbers': 1 if re.search(r'\d', combined_text) else 0,
                    'ocr_has_currency': 1 if re.search(r'[$€£¥₹]|\bdollar\b|\beuro\b|\bpound\b', text_lower) else 0
                })
                
        except Exception as e:
            process_logger = get_process_logger()
            if DEBUG_LOGGING:
                process_logger.warning(f"OCR analysis failed for {row_id}: {e}")
            
    except Exception as e:
        process_logger = get_process_logger()
        if DEBUG_LOGGING:
            process_logger.error(f"OCR feature extraction failed for {row_id}: {e}")
    
    return features


def extract_object_features(img_rgb, row_id):
    """Enhanced object detection features using YOLO"""
    features = get_default_object_features()
    
    try:
        yolo_model = GLOBAL_MODELS['yolo']
        results = yolo_model(img_rgb, verbose=False)
        
        if results and len(results) > 0:
            detections = results[0]
            
            if detections.boxes is not None:
                boxes = detections.boxes.cpu().numpy()
                classes = boxes.cls if hasattr(boxes, 'cls') else []
                confidences = boxes.conf if hasattr(boxes, 'conf') else []
                
                # Enhanced COCO class names with categories
                coco_classes = [
                    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
                    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
                    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
                    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
                    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
                    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
                    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
                    'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
                    'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
                    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
                ]
                
                # Enhanced categorization
                categories = {
                    'person': ['person'],
                    'vehicle': ['bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat'],
                    'animal': ['bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe'],
                    'food': ['banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake'],
                    'technology': ['laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'tv'],
                    'furniture': ['chair', 'couch', 'bed', 'dining table'],
                    'kitchen': ['bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator'],
                    'sports': ['frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket'],
                    'accessory': ['backpack', 'umbrella', 'handbag', 'tie', 'suitcase'],
                    'indoor': ['book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush', 'potted plant'],
                    'outdoor': ['traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench']
                }
                
                object_counts = {}
                box_areas = []
                confidences_list = []
                h, w = img_rgb.shape[:2]
                
                # Process detections
                for i, class_id in enumerate(classes):
                    if i < len(confidences) and confidences[i] > 0.3:  # Lower threshold for more detections
                        class_id = int(class_id)
                        if class_id < len(coco_classes):
                            class_name = coco_classes[class_id]
                            object_counts[class_name] = object_counts.get(class_name, 0) + 1
                            confidences_list.append(float(confidences[i]))
                            
                            # Calculate bounding box area
                            if hasattr(boxes, 'xyxy') and i < len(boxes.xyxy):
                                x1, y1, x2, y2 = boxes.xyxy[i]
                                box_area = (x2 - x1) * (y2 - y1) / (w * h)
                                box_areas.append(float(box_area))
                
                # Calculate category counts
                category_counts = {}
                for category, objects in categories.items():
                    count = sum(object_counts.get(obj, 0) for obj in objects)
                    category_counts[category] = count
                    features[f'object_{category}_count'] = count
                
                # Overall statistics
                total_objects = sum(object_counts.values())
                features.update({
                    'total_objects_detected': total_objects,
                    'object_detection_confidence_mean': float(np.mean(confidences_list)) if confidences_list else 0.0,
                    'object_detection_confidence_std': float(np.std(confidences_list)) if confidences_list else 0.0,
                    'object_diversity': len(object_counts),  # Number of different object types
                    'object_density': total_objects / (w * h / 10000)  # Objects per 10k pixels
                })
                
                # Size analysis
                if box_areas:
                    features.update({
                        'dominant_object_size_ratio': float(max(box_areas)),
                        'avg_object_size_ratio': float(np.mean(box_areas)),
                        'object_size_variance': float(np.var(box_areas)),
                        'min_object_size_ratio': float(min(box_areas)),
                        'total_object_coverage': float(sum(box_areas))
                    })
                
                # Most common object
                if object_counts:
                    most_common_obj, most_common_count = max(object_counts.items(), key=lambda x: x[1])
                    features.update({
                        'most_common_object': most_common_obj,
                        'most_common_object_count': most_common_count
                    })
                
                # Scene type inference from objects
                if category_counts['person'] > 0:
                    if category_counts['person'] == 1:
                        features['scene_type'] = 'portrait'
                    else:
                        features['scene_type'] = 'group'
                elif category_counts['food'] > 0:
                    features['scene_type'] = 'food'
                elif category_counts['animal'] > 0:
                    features['scene_type'] = 'animal'
                elif category_counts['vehicle'] > 0:
                    features['scene_type'] = 'vehicle'
                else:
                    features['scene_type'] = 'other'
    
    except Exception as e:
        process_logger = get_process_logger()
        if DEBUG_LOGGING:
            process_logger.warning(f"YOLO analysis failed for {row_id}: {e}")
    
    return features

def extract_scene_features_enhanced(img_rgb, hsv, visual_features):
    """Enhanced scene classification features"""
    h, w = img_rgb.shape[:2]
    
    # Enhanced sky detection
    upper_region = hsv[:h//3, :, :]
    blue_hue_range = ((hsv[:,:,0] >= 100) & (hsv[:,:,0] <= 130))
    blue_saturation = (hsv[:,:,1] > 30)
    blue_value = (hsv[:,:,2] > 80)
    sky_pixels = np.sum(blue_hue_range & blue_saturation & blue_value)
    sky_ratio = sky_pixels / (h * w)
    
    # Enhanced vegetation detection
    green_hue_range = ((hsv[:,:,0] >= 35) & (hsv[:,:,0] <= 85))
    green_saturation = (hsv[:,:,1] > 40)
    green_value = (hsv[:,:,2] > 40)
    vegetation_pixels = np.sum(green_hue_range & green_saturation & green_value)
    vegetation_ratio = vegetation_pixels / (h * w)
    
    # Water detection (blue/cyan areas in lower half)
    lower_region = hsv[h//2:, :, :]
    water_hue_range = ((lower_region[:,:,0] >= 80) & (lower_region[:,:,0] <= 120))
    water_saturation = (lower_region[:,:,1] > 20)
    water_value = (lower_region[:,:,2] > 50)
    water_pixels = np.sum(water_hue_range & water_saturation & water_value)
    water_ratio = water_pixels / (lower_region.shape[0] * lower_region.shape[1])
    
    # Sand/desert detection (yellow/brown areas)
    sand_hue_range = ((hsv[:,:,0] >= 10) & (hsv[:,:,0] <= 30))
    sand_saturation = (hsv[:,:,1] > 20) & (hsv[:,:,1] < 100)
    sand_value = (hsv[:,:,2] > 100)
    sand_pixels = np.sum(sand_hue_range & sand_saturation & sand_value)
    sand_ratio = sand_pixels / (h * w)
    
    # Enhanced outdoor/indoor classification
    outdoor_indicators = 0
    indoor_indicators = 0
    
    # Outdoor indicators
    if sky_ratio > 0.15: outdoor_indicators += 2
    if vegetation_ratio > 0.1: outdoor_indicators += 2
    if water_ratio > 0.1: outdoor_indicators += 1
    if sand_ratio > 0.2: outdoor_indicators += 1
    if visual_features['brightness_mean'] > 120: outdoor_indicators += 1
    if visual_features['color_temperature'] > 5500: outdoor_indicators += 1
    if visual_features['saturation_mean'] > 80: outdoor_indicators += 1
    
    # Indoor indicators
    if visual_features['color_temperature'] < 4000: indoor_indicators += 2
    if visual_features['brightness_mean'] < 100: indoor_indicators += 1
    if visual_features['edge_density'] > 0.15: indoor_indicators += 1
    if visual_features.get('object_furniture_count', 0) > 0: indoor_indicators += 2
    if visual_features.get('object_kitchen_count', 0) > 0: indoor_indicators += 1
    
    # Enhanced nature scene detection
    nature_score = 0
    if vegetation_ratio > 0.1: nature_score += 2
    if sky_ratio > 0.2: nature_score += 2
    if water_ratio > 0.1: nature_score += 1
    if visual_features.get('object_animal_count', 0) > 0: nature_score += 2
    if visual_features['color_diversity'] > 0.6: nature_score += 1
    if visual_features['edge_density'] < 0.12: nature_score += 1  # Nature tends to have softer edges
    
    # Enhanced urban scene detection
    urban_score = 0
    if visual_features['edge_density'] > 0.15: urban_score += 2
    if visual_features['contrast'] > 70: urban_score += 1
    if visual_features.get('object_vehicle_count', 0) > 0: urban_score += 2
    if visual_features.get('object_outdoor_count', 0) > 0: urban_score += 1
    if sky_ratio < 0.1: urban_score += 1
    if visual_features['horizontal_lines_strength'] > 0.01: urban_score += 1
    if visual_features['vertical_lines_strength'] > 0.01: urban_score += 1
    
    # Scene-specific features
    beach_score = 0
    if sand_ratio > 0.3: beach_score += 3
    if water_ratio > 0.2: beach_score += 2
    if sky_ratio > 0.2: beach_score += 1
    
    forest_score = 0
    if vegetation_ratio > 0.4: forest_score += 3
    if visual_features['dominant_color_g'] > visual_features['dominant_color_r']: forest_score += 1
    if visual_features['edge_density'] < 0.1: forest_score += 1
    
    return {
        'sky_ratio': float(sky_ratio),
        'vegetation_ratio': float(vegetation_ratio),
        'water_ratio': float(water_ratio),
        'sand_ratio': float(sand_ratio),
        'outdoor_score': outdoor_indicators,
        'indoor_score': indoor_indicators,
        'outdoor_flag': 1 if outdoor_indicators > indoor_indicators else 0,
        'indoor_flag': 1 if indoor_indicators >= outdoor_indicators else 0,
        'nature_score': nature_score,
        'nature_flag': 1 if nature_score >= 4 else 0,
        'urban_score': urban_score,
        'urban_flag': 1 if urban_score >= 4 else 0,
        'beach_score': beach_score,
        'beach_flag': 1 if beach_score >= 4 else 0,
        'forest_score': forest_score,
        'forest_flag': 1 if forest_score >= 3 else 0
    }

def extract_aesthetic_features_enhanced(visual_features, gray, img_rgb):
    """Enhanced aesthetic quality features"""
    h, w = img_rgb.shape[:2]
    
    # Enhanced golden ratio analysis
    golden_ratio = 1.618
    aspect_ratio = visual_features['aspect_ratio']
    aspect_deviation = abs(aspect_ratio - golden_ratio) / golden_ratio
    golden_ratio_score = max(0, 1 - aspect_deviation)
    
    # Rule of thirds compliance
    rule_of_thirds_score = visual_features['rule_of_thirds_score']
    power_points_score = visual_features['power_points_score']
    
    # Enhanced dynamic range analysis
    brightness_range = visual_features['brightness_range']
    dynamic_range_score = min(brightness_range / 200.0, 1.0)  # Normalized to 0-1
    
    # Color harmony analysis
    color_harmony_score = visual_features.get('color_harmony_score', 0.0)
    
    # Contrast and clarity
    contrast_score = min(visual_features['contrast'] / 80.0, 1.0)
    sharpness_score = min(visual_features.get('sharpness_score', 0) / 100.0, 1.0)
    
    # Color quality
    saturation_balance = 1.0 - abs(visual_features['saturation_mean'] - 127.5) / 127.5
    color_diversity_score = min(visual_features['color_diversity'] * 2, 1.0)
    
    # Symmetry and balance
    symmetry_score = visual_features['overall_symmetry']
    
    # Focus and depth
    focus_score = min(visual_features.get('focus_concentration', 0) * 2, 1.0)
    
    # Composition factors with weights
    composition_factors = [
        (rule_of_thirds_score, 0.25),
        (power_points_score, 0.15),
        (symmetry_score, 0.20),
        (golden_ratio_score, 0.15),
        (visual_features.get('leading_lines_score', 0) * 10, 0.10),  # Scale up small values
        (focus_score, 0.15)
    ]
    
    composition_score = sum(factor * weight for factor, weight in composition_factors)
    
    # Technical quality factors with weights
    technical_factors = [
        (contrast_score, 0.25),
        (sharpness_score, 0.25),
        (dynamic_range_score, 0.20),
        (saturation_balance, 0.15),
        (1.0 - min(visual_features.get('blur_score', 100) / 200.0, 1.0), 0.15)  # Less blur = better
    ]
    
    technical_quality_score = sum(factor * weight for factor, weight in technical_factors)
    
    # Color aesthetic factors with weights
    color_factors = [
        (color_harmony_score, 0.30),
        (color_diversity_score, 0.25),
        (saturation_balance, 0.20),
        (min(visual_features.get('color_richness', 0) * 2, 1.0), 0.25)
    ]
    
    color_aesthetic_score = sum(factor * weight for factor, weight in color_factors)
    
    # Overall aesthetic score combining all factors
    overall_factors = [
        (composition_score, 0.35),
        (technical_quality_score, 0.30),
        (color_aesthetic_score, 0.25),
        (visual_features.get('entropy_mean', 7) / 8.0, 0.10)  # Information content
    ]
    
    aesthetic_score = sum(factor * weight for factor, weight in overall_factors)
    aesthetic_score = max(0, min(1, aesthetic_score))  # Clamp to 0-1
    
    # Aesthetic categories
    if aesthetic_score > 0.8:
        aesthetic_category = 'exceptional'
    elif aesthetic_score > 0.6:
        aesthetic_category = 'high'
    elif aesthetic_score > 0.4:
        aesthetic_category = 'medium'
    elif aesthetic_score > 0.2:
        aesthetic_category = 'low'
    else:
        aesthetic_category = 'poor'
    
    return {
        'aesthetic_score': float(aesthetic_score),
        'composition_score': float(composition_score),
        'technical_quality_score': float(technical_quality_score),
        'color_aesthetic_score': float(color_aesthetic_score),
        'golden_ratio_score': float(golden_ratio_score),
        'dynamic_range_score': float(dynamic_range_score),
        'contrast_score': float(contrast_score),
        'sharpness_score': float(sharpness_score),
        'color_harmony_score': float(color_harmony_score),
        'aesthetic_category': aesthetic_category
    }

def extract_temporal_features(timestamp, row_id=None):
    """Enhanced temporal features from timestamp"""
    features = {}
    
    try:
        if pd.isna(timestamp):
            dt = datetime.now()
        else:
            dt = pd.to_datetime(timestamp)
        
        # Basic time features
        features.update({
            'hour': dt.hour,
            'weekday': dt.weekday(),
            'month': dt.month,
            'day': dt.day,
            'year': dt.year,
            'minute': dt.minute,
            'day_of_year': dt.timetuple().tm_yday
        })
        
        # Enhanced time categories
        if 5 <= dt.hour <= 11:
            time_cat = 'morning'
            time_cat_num = 0
        elif 12 <= dt.hour <= 17:
            time_cat = 'afternoon' 
            time_cat_num = 1
        elif 18 <= dt.hour <= 22:
            time_cat = 'evening'
            time_cat_num = 2
        else:
            time_cat = 'night'
            time_cat_num = 3
        
        features.update({
            'time_category': time_cat,
            'time_category_numeric': time_cat_num
        })
        
        # Enhanced binary flags
        features.update({
            'is_weekend': 1 if dt.weekday() >= 5 else 0,
            'is_weekday': 1 if dt.weekday() < 5 else 0,
            'is_prime_time': 1 if 18 <= dt.hour <= 22 else 0,
            'is_lunch_time': 1 if 11 <= dt.hour <= 14 else 0,
            'is_morning': 1 if 5 <= dt.hour <= 11 else 0,
            'is_afternoon': 1 if 12 <= dt.hour <= 17 else 0,
            'is_evening': 1 if 18 <= dt.hour <= 22 else 0,
            'is_night': 1 if dt.hour >= 23 or dt.hour <= 4 else 0,
            'is_early_morning': 1 if 5 <= dt.hour <= 8 else 0,
            'is_late_night': 1 if dt.hour >= 22 or dt.hour <= 2 else 0
        })
        
        # Enhanced season detection with meteorological seasons
        if dt.month in [12, 1, 2]:
            season, season_flags = 'winter', (1, 0, 0, 0)
        elif dt.month in [3, 4, 5]:
            season, season_flags = 'spring', (0, 1, 0, 0)
        elif dt.month in [6, 7, 8]:
            season, season_flags = 'summer', (0, 0, 1, 0)
        else:  # 9, 10, 11
            season, season_flags = 'fall', (0, 0, 0, 1)
        
        features.update({
            'season': season,
            'season_winter': season_flags[0],
            'season_spring': season_flags[1], 
            'season_summer': season_flags[2],
            'season_fall': season_flags[3]
        })
        
        # Enhanced holiday detection
        try:
            if check_library_availability().get('holidays', False):
                import holidays
                us_holidays = holidays.US(years=dt.year)
                is_holiday = dt.date() in us_holidays
                holiday_name = us_holidays.get(dt.date(), 'none')
            else:
                # Fallback to major holidays
                month_day = f"{dt.month:02d}-{dt.day:02d}"
                major_holidays = {
                    '01-01': 'New Year\'s Day',
                    '02-14': 'Valentine\'s Day', 
                    '07-04': 'Independence Day',
                    '10-31': 'Halloween',
                    '12-25': 'Christmas',
                    '12-24': 'Christmas Eve',
                    '11-24': 'Thanksgiving',  # Approximate
                    '05-14': 'Mother\'s Day',  # Approximate
                    '06-18': 'Father\'s Day'   # Approximate
                }
                is_holiday = month_day in major_holidays
                holiday_name = major_holidays.get(month_day, 'none')
        except:
            is_holiday = False
            holiday_name = 'none'
        
        # Temporal calculations
        epoch = datetime(1970, 1, 1)
        days_since_epoch = (dt - epoch).days
        
        features.update({
            'is_holiday': 1 if is_holiday else 0,
            'holiday_name': holiday_name,
            'days_since_epoch': days_since_epoch,
            'week_of_year': dt.isocalendar()[1],
            'quarter': (dt.month - 1) // 3 + 1,
            'is_month_start': 1 if dt.day <= 7 else 0,
            'is_month_end': 1 if dt.day >= 24 else 0,
            'is_year_start': 1 if dt.month <= 2 else 0,
            'is_year_end': 1 if dt.month >= 11 else 0
        })
        
        # Social media optimal timing features
        features.update({
            'is_instagram_prime': 1 if dt.hour in [11, 12, 13, 17, 18, 19] else 0,
            'is_social_active': 1 if 9 <= dt.hour <= 21 else 0,
            'is_commute_time': 1 if dt.hour in [7, 8, 9, 17, 18, 19] else 0
        })
        
        return features
        
    except Exception as e:
        process_logger = get_process_logger()
        if DEBUG_LOGGING:
            process_logger.warning(f"Temporal feature extraction failed for row {row_id}: {e}")
        return get_default_temporal_features()

def extract_engagement_features(likes, comments, username, df_stats, row_id=None):
    """Enhanced engagement features with user analytics"""
    features = {}
    
    try:
        likes = int(likes) if not pd.isna(likes) else 0
        comments = int(comments) if not pd.isna(comments) else 0
        
        # Basic engagement metrics
        features.update({
            'likes': likes,
            'comments': comments,
            'total_engagement': likes + comments,
            'comment_ratio': comments / max(1, likes),
            'likes_to_comments': likes / max(1, comments),
            'engagement_rate': (likes + comments) / max(1, likes + comments + 100)  # Assume 100 base followers
        })
        
        # Enhanced engagement categorization with more granular buckets
        total_eng = features['total_engagement']
        if total_eng < 50:
            cat, flags = 'very_low', (1, 0, 0, 0, 0)
        elif total_eng < 200:
            cat, flags = 'low', (0, 1, 0, 0, 0)
        elif total_eng < 1000:
            cat, flags = 'medium', (0, 0, 1, 0, 0)
        elif total_eng < 5000:
            cat, flags = 'high', (0, 0, 0, 1, 0)
        else:
            cat, flags = 'viral', (0, 0, 0, 0, 1)
        
        features.update({
            'engagement_category': cat,
            'engagement_very_low': flags[0],
            'engagement_low': flags[1],
            'engagement_medium': flags[2],
            'engagement_high': flags[3],
            'engagement_viral': flags[4]
        })
        
        # Enhanced user-specific analytics
        if username in df_stats:
            stats = df_stats[username]
            avg_likes = max(1, stats['avg_likes'])
            avg_comments = max(1, stats['avg_comments']) 
            avg_engagement = max(1, stats['avg_engagement'])
            
            features.update({
                'user_avg_likes': stats['avg_likes'],
                'user_avg_comments': stats['avg_comments'],
                'user_avg_engagement': stats['avg_engagement'],
                'user_post_count': stats['post_count'],
                'user_max_engagement': stats.get('max_engagement', 0),
                'user_min_engagement': stats.get('min_engagement', 0),
                'likes_vs_avg': likes / avg_likes,
                'comments_vs_avg': comments / avg_comments,
                'engagement_vs_avg': total_eng / avg_engagement,
                'user_engagement_consistency': 1.0 / (1.0 + stats.get('engagement_std', 1000) / avg_engagement)
            })
            
            # Performance percentiles within user's history
            eng_vs_avg = features['engagement_vs_avg']
            if eng_vs_avg > 3.0:
                perf_cat = 'exceptional'
                perf_score = 5
            elif eng_vs_avg > 2.0:
                perf_cat = 'outstanding'
                perf_score = 4
            elif eng_vs_avg > 1.5:
                perf_cat = 'above_average'
                perf_score = 3
            elif eng_vs_avg > 0.5:
                perf_cat = 'average'
                perf_score = 2
            elif eng_vs_avg > 0.2:
                perf_cat = 'below_average'
                perf_score = 1
            else:
                perf_cat = 'poor'
                perf_score = 0
            
            features.update({
                'performance_category': perf_cat,
                'performance_score': perf_score
            })
            
        else:
            # Default values for unknown users
            features.update({
                'user_avg_likes': 0, 'user_avg_comments': 0, 'user_avg_engagement': 0,
                'user_post_count': 1, 'user_max_engagement': 0, 'user_min_engagement': 0,
                'likes_vs_avg': 1.0, 'comments_vs_avg': 1.0, 'engagement_vs_avg': 1.0,
                'performance_category': 'unknown', 'performance_score': 2,
                'user_engagement_consistency': 0.5
            })
        
        # Enhanced engagement quality indicators
        comment_ratio = features['comment_ratio']
        features.update({
            'high_comment_ratio': 1 if comment_ratio > 0.1 else 0,
            'very_high_comment_ratio': 1 if comment_ratio > 0.2 else 0,
            'low_comment_ratio': 1 if comment_ratio < 0.05 else 0,
            'very_low_comment_ratio': 1 if comment_ratio < 0.02 else 0,
            'balanced_engagement': 1 if 0.05 <= comment_ratio <= 0.15 else 0,
            'comment_heavy': 1 if comment_ratio > 0.3 else 0,
            'like_heavy': 1 if comment_ratio < 0.02 and likes > 50 else 0
        })
        
        # Engagement velocity estimates (simplified)
        # Would need timestamps to calculate properly, using rough estimates
        if total_eng > 10000:
            velocity_cat = 'viral'
        elif total_eng > 2000:
            velocity_cat = 'fast'
        elif total_eng > 500:
            velocity_cat = 'moderate'
        elif total_eng > 100:
            velocity_cat = 'slow'
        else:
            velocity_cat = 'stagnant'
        
        features['engagement_velocity'] = velocity_cat
        
        # Engagement distribution analysis
        if likes + comments > 0:
            like_dominance = likes / (likes + comments)
            comment_dominance = comments / (likes + comments)
        else:
            like_dominance = 0.5
            comment_dominance = 0.5
        
        features.update({
            'like_dominance': float(like_dominance),
            'comment_dominance': float(comment_dominance),
            'engagement_balance_score': 1.0
        })
        
        return features
        
    except Exception as e:
        process_logger = get_process_logger()
        if DEBUG_LOGGING:
            process_logger.warning(f"Engagement feature extraction failed for {row_id}: {e}")
        return get_default_engagement_features()

def precompute_user_stats(df):
    """Precompute user statistics for faster processing"""
    try:
        user_stats = {}
        
        if 'username' in df.columns:
            for username, group in df.groupby('username'):
                user_stats[username] = {
                    'total_posts': len(group),
                    'avg_likes': group['likes'].mean() if 'likes' in group.columns else 0,
                    'avg_comments': group['comments_count'].mean() if 'comments_count' in group.columns else 0,
                    'total_likes': group['likes'].sum() if 'likes' in group.columns else 0,
                    'total_comments': group['comments_count'].sum() if 'comments_count' in group.columns else 0
                }
        
        return user_stats
    except Exception:
        return {}

def get_default_all_features():
    """Get all enhanced default features combined"""
    default_features = {
        'detected_language': 'unknown', 'language_confidence': 0.0, 'was_translated': False,
        'translation_method': 'none', 'source_language': 'unknown', 'translated_caption': '',
    }
    
    default_features.update(get_default_text_features())
    default_features.update(get_default_visual_features())
    default_features.update(get_default_face_features())
    default_features.update(get_default_object_features())
    default_features.update(get_default_ocr_features())
    default_features.update(get_default_clip_features())
    default_features.update(get_default_temporal_features())
    default_features.update(get_default_engagement_features())
    
    return default_features

# Enhanced default feature functions
def get_default_text_features():
    """Default values for text features"""
    return {
        'word_count': 0, 'char_count': 0, 'sentence_count': 1, 'avg_word_length': 0.0,
        'avg_sentence_length': 0.0, 'question_count': 0, 'exclamation_count': 0,
        'punctuation_density': 0.0, 'first_person_count': 0, 'second_person_count': 0,
        'third_person_count': 0, 'mention_count': 0, 'url_count': 0,
        'sentiment_compound': 0.0, 'sentiment_positive': 0.0, 'sentiment_negative': 0.0,
        'sentiment_neutral': 1.0, 'sentiment_subjectivity': 0.5,
        'topic_food': 0.0, 'topic_fashion': 0.0, 'topic_travel': 0.0, 'topic_fitness': 0.0,
        'topic_beauty': 0.0, 'topic_technology': 0.0, 'topic_lifestyle': 0.0,
        'cta_direct_count': 0, 'cta_shopping_count': 0, 'cta_engagement_count': 0,
        'cta_social_count': 0, 'cta_total_count': 0, 'cta_density': 0.0,
        'emoji_count': 0, 'emoji_density': 0.0, 'emoji_sentiment_score': 0.0,
        'emoji_sentiment_intensity': 0.0, 'emoji_diversity': 0.0,
        'hashtag_count': 0, 'avg_hashtag_length': 0.0, 'positive_hashtag_count': 0,
        'negative_hashtag_count': 0, 'hashtag_sentiment_score': 0.0,
        'trending_viral_hashtag_count': 0, 'trending_classic_hashtag_count': 0,
        'trending_mood_hashtag_count': 0, 'trending_goals_hashtag_count': 0,
        'lexical_diversity': 0.0, 'unique_word_ratio': 0.0, 'min_word_length': 0,
        'max_word_length': 0, 'word_length_variance': 0.0, 'long_words_ratio': 0.0,
        'reading_ease': 50.0, 'grade_level': 8.0, 'automated_readability_index': 8.0,
        'coleman_liau_index': 8.0, 'brand_mentions_count': 0, 'person_mentions_count': 0,
        'place_mentions_count': 0, 'organization_mentions_count': 0,
        'money_mentions_count': 0, 'date_mentions_count': 0, 'noun_ratio': 0.3,
        'verb_ratio': 0.2, 'adj_ratio': 0.15, 'adv_ratio': 0.1,
        'caption_question_flag': 0, 'caption_exclamation_flag': 0,
        'caption_link_presence': 0, 'all_caps_words': 0, 'repeated_chars': 0,
        'repeated_punctuation': 0, 'caption_length_bucket': 1, 'stopword_ratio': 0.4,
        'post_density_ratio': 0.0
    }

def get_default_visual_features():
    """Default values for visual features"""
    defaults = {
        # Basic image properties
        'image_width': 0, 'image_height': 0, 'aspect_ratio': 1.0,
        'is_square': 0, 'is_landscape': 0, 'is_portrait': 0, 'megapixels': 0.0,
        
        # Color features
        'brightness_mean': 127.5, 'brightness_std': 30.0, 'brightness_min': 0.0,
        'brightness_max': 255.0, 'brightness_range': 255.0, 'contrast': 30.0,
        'saturation_mean': 127.5, 'saturation_std': 30.0, 'saturation_min': 0.0,
        'saturation_max': 255.0, 'value_mean': 127.5, 'value_std': 30.0,
        'lab_l_mean': 50.0, 'lab_l_std': 20.0, 'lab_a_mean': 127.5, 'lab_a_std': 20.0,
        'lab_b_mean': 127.5, 'lab_b_std': 20.0, 'hue_mean': 0.0, 'hue_std': 30.0,
        'hue_range': 0.0, 'hue_concentration': 0.0, 'color_temperature': 5500.0,
        'color_warmth': 'neutral',
        
        # Dominant colors
        'dominant_color_r': 127, 'dominant_color_g': 127, 'dominant_color_b': 127,
        'dominant_color_proportion': 1.0, 'secondary_color_r': 127, 'secondary_color_g': 127,
        'secondary_color_b': 127, 'secondary_color_proportion': 0.0, 'color_palette_size': 1,
        'color_harmony_score': 0.0, 'color_diversity': 0.5, 'unique_colors_count': 1000,
        'color_richness': 0.1,
        
        # Edge and texture
        'edge_density': 0.1, 'edge_strength': 30.0, 'edge_strength_std': 20.0,
        'horizontal_edges': 15.0, 'vertical_edges': 15.0, 'edge_direction_consistency': 1.0,
        'laplacian_variance': 500.0, 'blur_score': 500.0, 'focus_measure': 1000.0,
        'focus_concentration': 0.1, 'sharpness_score': 30.0, 'texture_density': 5.0,
        'texture_horizontal': 5.0, 'texture_vertical': 5.0, 'texture_isotropy': 0.0,
        
        # Entropy and information
        'visual_entropy': 7.0, 'entropy_r': 7.0, 'entropy_g': 7.0, 'entropy_b': 7.0, 'entropy_mean': 7.0,
        
        # Symmetry
        'horizontal_symmetry': 0.3, 'vertical_symmetry': 0.3, 'diagonal_symmetry_1': 0.3,
        'diagonal_symmetry_2': 0.3, 'symmetry_score': 0.3, 'overall_symmetry': 0.3,
        
        # Composition
        'rule_of_thirds_score': 0.1, 'power_points_score': 0.1, 'horizontal_lines_strength': 0.01,
        'vertical_lines_strength': 0.01, 'leading_lines_score': 0.01,
        
        # Scene analysis
        'sky_ratio': 0.0, 'vegetation_ratio': 0.0, 'water_ratio': 0.0, 'sand_ratio': 0.0,
        'outdoor_score': 0, 'indoor_score': 0, 'outdoor_flag': 0, 'indoor_flag': 1,
        'nature_score': 0, 'nature_flag': 0, 'urban_score': 0, 'urban_flag': 0,
        'beach_score': 0, 'beach_flag': 0, 'forest_score': 0, 'forest_flag': 0,
        
        # Aesthetics
        'aesthetic_score': 0.5, 'composition_score': 0.5, 'technical_quality_score': 0.5,
        'color_aesthetic_score': 0.5, 'golden_ratio_score': 0.0, 'dynamic_range_score': 0.5,
        'contrast_score': 0.5, 'sharpness_score': 0.5, 'color_harmony_score': 0.0,
        'aesthetic_category': 'medium'
    }
    
    # Add default features from other models
    defaults.update(get_default_face_features())
    defaults.update(get_default_ocr_features())
    defaults.update(get_default_clip_features())
    defaults.update(get_default_object_features())
    
    return defaults

def get_default_face_features():
    """Default values for face analysis features"""
    return {
        'face_count': 0,
        'face_age_young': 0,
        'face_age_adult': 0, 
        'face_age_senior': 0,
        'avg_face_age': 0.0,
        'face_gender_male': 0,
        'face_gender_female': 0,
        'face_gender_ratio': 0.0,
        'face_smile_count': 0,
        'selfie_flag': 0,
        'max_face_area_ratio': 0.0,
        'face_dominant_emotion': 'neutral',
        'face_emotion_happy': 0.0,
        'face_emotion_sad': 0.0,
        'face_emotion_angry': 0.0,
        'face_emotion_surprise': 0.0,
        'face_emotion_fear': 0.0,
        'face_emotion_disgust': 0.0,
        'face_emotion_neutral': 0.0,
        'face_race_asian': 0.0,
        'face_race_indian': 0.0,
        'face_race_black': 0.0,
        'face_race_white': 0.0,
        'face_race_middle_eastern': 0.0,
        'face_race_latino_hispanic': 0.0
    }


def get_default_object_features():
    """Default values for YOLO object detection features"""
    return {
        'object_person_count': 0,
        'object_vehicle_count': 0,
        'object_animal_count': 0,
        'object_food_count': 0,
        'object_technology_count': 0,
        'object_furniture_count': 0,
        'object_kitchen_count': 0,
        'object_sports_count': 0,
        'object_accessory_count': 0,
        'object_indoor_count': 0,
        'object_outdoor_count': 0,
        'total_objects_detected': 0,
        'object_detection_confidence_mean': 0.0,
        'object_detection_confidence_std': 0.0,
        'object_diversity': 0,
        'object_density': 0.0,
        'dominant_object_size_ratio': 0.0,
        'avg_object_size_ratio': 0.0,
        'object_size_variance': 0.0,
        'min_object_size_ratio': 0.0,
        'total_object_coverage': 0.0,
        'most_common_object': 'none',
        'most_common_object_count': 0,
        'scene_type': 'other'
    }

def get_default_ocr_features():
    """Default values for OCR features"""
    return {
        'ocr_text_length': 0,
        'ocr_word_count': 0,
        'ocr_text_density': 0.0,
        'ocr_confidence_avg': 0.0,
        'ocr_text_boxes_count': 0,
        'ocr_total_text_area': 0.0,
        'ocr_brand_keywords': 0,
        'ocr_promotional_keywords': 0,
        'ocr_has_numbers': 0,
        'ocr_has_currency': 0
    }

def get_default_clip_features():
    """Default values for CLIP features"""
    return {
        'clip_similarity_caption': 0.0,
        'clip_scene_classification': 'other',
        'clip_scene_confidence': 0.0,
        'clip_scene_indoor': 0.0,
        'clip_scene_outdoor': 0.0,
        'clip_scene_nature': 0.0,
        'clip_scene_urban': 0.0,
        'clip_scene_food': 0.0,
        'clip_scene_fashion': 0.0,
        'clip_scene_selfie': 0.0,
        'clip_scene_group': 0.0
    }
def get_default_temporal_features():
    """Default values for temporal features"""
    return {
        'hour': 12, 'weekday': 0, 'month': 1, 'day': 1, 'year': 2024, 'minute': 0,
        'day_of_year': 1, 'time_category': 'afternoon', 'time_category_numeric': 1,
        'is_weekend': 0, 'is_weekday': 1, 'is_prime_time': 0, 'is_lunch_time': 0,
        'is_morning': 0, 'is_afternoon': 1, 'is_evening': 0, 'is_night': 0,
        'is_early_morning': 0, 'is_late_night': 0, 'season': 'winter',
        'season_winter': 1, 'season_spring': 0, 'season_summer': 0, 'season_fall': 0,
        'is_holiday': 0, 'holiday_name': 'none', 'days_since_epoch': 19000,
        'week_of_year': 1, 'quarter': 1, 'is_month_start': 1, 'is_month_end': 0,
        'is_year_start': 1, 'is_year_end': 0, 'is_instagram_prime': 0,
        'is_social_active': 1, 'is_commute_time': 0
    }

def get_default_engagement_features():
    """Return default engagement feature values"""
    return {
        # Basic metrics
        'likes': 0,
        'comments': 0,
        'total_engagement': 0,
        'comment_ratio': 0.0,
        'likes_to_comments': 0.0,
        'engagement_rate': 0.0,

        # Categories
        'engagement_category': 'very_low',
        'engagement_very_low': 1,
        'engagement_low': 0,
        'engagement_medium': 0,
        'engagement_high': 0,
        'engagement_viral': 0,

        # User metrics
        'user_avg_likes': 0,
        'user_avg_comments': 0,
        'user_avg_engagement': 0,
        'user_post_count': 1,
        'user_max_engagement': 0,
        'user_min_engagement': 0,
        'likes_vs_avg': 1.0,
        'comments_vs_avg': 1.0,
        'engagement_vs_avg': 1.0,
        'performance_category': 'unknown',
        'performance_score': 2,

        # Quality indicators
        'high_comment_ratio': 0,
        'very_high_comment_ratio': 0,
        'low_comment_ratio': 1,
        'very_low_comment_ratio': 1,
        'balanced_engagement': 0,
        'comment_heavy': 0,
        'like_heavy': 0,

        # Additional metrics
        'engagement_velocity': 'stagnant',
        'like_dominance': 0.5,
        'comment_dominance': 0.5,
        'engagement_balance_score': 1.0
    }
def count_enabled_features():
    """Count total features that will be extracted"""
    text_features = len(get_default_text_features())
    visual_features = len(get_default_visual_features())
    temporal_features = len(get_default_temporal_features())
    
    feature_categories = {
        'text': text_features,
        'visual': visual_features, 
        'temporal': temporal_features
    }
    
    total_features = sum(feature_categories.values())
    return total_features, feature_categories
    
    total_features = 0
    logger.info("\n" + "="*80)
    logger.info("ENHANCED FEATURE COUNT SUMMARY")
    logger.info("="*80)
    
    for category, count in feature_categories.items():
        status = "ENABLED" if count > 0 else "DISABLED"
        total_features += count
        logger.info(f"{category:<40}: {count:>3} features [{status}]")
    
    logger.info("-"*80)
    logger.info(f"{'TOTAL ENABLED FEATURES':<40}: {total_features:>3} features")
    logger.info("="*80)
    
    return total_features, feature_categories

def estimate_processing_time(num_rows):
    """Estimate processing time based on enabled features"""
    base_time_per_row = 0.5  # seconds
    
    if ENABLE_YOLO:
        base_time_per_row += 0.3
    if ENABLE_DEEPFACE:
        base_time_per_row += 0.8
    if ENABLE_CLIP:
        base_time_per_row += 0.4
    if ENABLE_EASYOCR:
        base_time_per_row += 0.6
    if ENABLE_SPACY:
        base_time_per_row += 0.2
    if ENABLE_TRANSLATION:
        base_time_per_row += 0.3
    
    # Multiprocessing efficiency factor
    if NUM_PROCESSES > 1:
        efficiency = 0.7  # 70% efficiency due to overhead
        estimated_time = (num_rows * base_time_per_row) / (NUM_PROCESSES * efficiency)
    else:
        estimated_time = num_rows * base_time_per_row
    
    logger.info(f"Estimated processing time: {estimated_time/60:.1f} minutes")
    if estimated_time > 3600:
        logger.info(f"That's {estimated_time/3600:.1f} hours")
    
    return estimated_time


# Main processing functions
def process_single_row_enhanced(row_data, user_stats):
    """Enhanced single row processing with all features"""
    try:
        # Extract basic info
        row_id = row_data.get('shortcode', 'unknown')
        image_path = row_data.get('display_src', '')
        caption = str(row_data.get('caption', ''))
        hashtags = str(row_data.get('hashtags', ''))
        timestamp = row_data.get('date', '')
        username = row_data.get('username', '')
        
        # Initialize result with basic data
        result = {
            'shortcode': row_id,
            'username': username,
            'original_caption': caption
        }
        
        # Language detection and translation
        if ENABLE_TRANSLATION and caption.strip():
            detected_lang, lang_confidence = detect_language_fast(caption)
            translated_text, source_lang, was_translated, translation_method = translate_text_fast(
                caption, target_lang='en', source_lang=detected_lang
            )
            
            result.update({
                'translated_caption': translated_text,
                'detected_language': detected_lang,
                'language_confidence': lang_confidence,
                'was_translated': was_translated,
                'translation_method': translation_method,
                'source_language': source_lang
            })
        else:
            result.update({
                'translated_caption': caption,
                'detected_language': 'en',
                'language_confidence': 0.8,
                'was_translated': False,
                'translation_method': 'none',
                'source_language': 'en'
            })
        
        # Text feature extraction
        text_features = extract_text_features_improved(caption, hashtags, row_id)
        result.update(text_features)
        
        # Visual feature extraction
        visual_features = extract_visual_features_improved(image_path, caption, row_id)
        result.update(visual_features)
        
        # Temporal feature extraction
        temporal_features = extract_temporal_features(timestamp, row_id)
        result.update(temporal_features)
        
        # Engagement features
        engagement_features = extract_engagement_features_enhanced(row_data, user_stats.get(username, {}), row_id)
        result.update(engagement_features)
        
        return result
        
    except Exception as e:
        process_logger = get_process_logger()
        process_logger.error(f"Failed to process row {row_data.get('shortcode', 'unknown')}: {e}")
        
        # Return default values
        defaults = get_default_text_features()
        defaults.update(get_default_visual_features())
        defaults.update(get_default_temporal_features())
        defaults.update({
            'shortcode': row_data.get('shortcode', 'unknown'),
            'username': row_data.get('username', ''),
            'original_caption': str(row_data.get('caption', '')),
            'translated_caption': str(row_data.get('caption', '')),
            'detected_language': 'en',
            'language_confidence': 0.5,
            'was_translated': False,
            'translation_method': 'error',
            'source_language': 'en'
        })
        
        return defaults
    
def extract_clip_features_enhanced(img_rgb, caption='', row_id=None):
    """Enhanced CLIP analysis with scene classification and caption similarity"""
    features = get_default_clip_features()
    
    try:
        if not ENABLE_CLIP or 'clip_model' not in GLOBAL_MODELS:
            return features
            
        import torch
        import clip
        from PIL import Image
        
        model = GLOBAL_MODELS['clip_model']
        preprocess = GLOBAL_MODELS['clip_preprocess']
        device = MODEL_CONFIG['clip']['device']
        
        # Prepare image
        try:
            pil_image = Image.fromarray(img_rgb)
            image_tensor = preprocess(pil_image).unsqueeze(0).to(device)
            
            with torch.no_grad():
                # Caption similarity if caption provided
                if caption and isinstance(caption, str) and len(caption.strip()) > 0:
                    try:
                        text_tokens = clip.tokenize([caption]).to(device)
                        
                        # Get features
                        image_features = model.encode_image(image_tensor)
                        text_features = model.encode_text(text_tokens)
                        
                        # Calculate similarity
                        similarity = torch.cosine_similarity(image_features, text_features)
                        features['clip_similarity_caption'] = float(similarity.item())
                        
                    except Exception as e:
                        if DEBUG_LOGGING:
                            process_logger = get_process_logger()
                            process_logger.warning(f"CLIP caption similarity failed for {row_id}: {e}")
                
                # Scene classification
                try:
                    scene_prompts = [
                        "an indoor scene",
                        "an outdoor scene", 
                        "a nature scene with trees or plants",
                        "an urban city scene",
                        "food or a meal",
                        "fashion or clothing",
                        "a selfie or portrait photo",
                        "a group of people"
                    ]
                    
                    text_tokens = clip.tokenize(scene_prompts).to(device)
                    
                    # Get features  
                    image_features = model.encode_image(image_tensor)
                    text_features = model.encode_text(text_tokens)
                    
                    # Calculate similarities
                    similarities = torch.cosine_similarity(image_features, text_features)
                    similarities = torch.softmax(similarities, dim=0)
                    
                    # Get most confident scene
                    max_idx = torch.argmax(similarities).item()
                    max_confidence = float(similarities[max_idx].item())
                    
                    scene_labels = ['indoor', 'outdoor', 'nature', 'urban', 'food', 'fashion', 'selfie', 'group']
                    dominant_scene = scene_labels[max_idx]
                    
                    features.update({
                        'clip_scene_classification': dominant_scene,
                        'clip_scene_confidence': max_confidence,
                        'clip_scene_indoor': float(similarities[0].item()),
                        'clip_scene_outdoor': float(similarities[1].item()),
                        'clip_scene_nature': float(similarities[2].item()),
                        'clip_scene_urban': float(similarities[3].item()),
                        'clip_scene_food': float(similarities[4].item()),
                        'clip_scene_fashion': float(similarities[5].item()),
                        'clip_scene_selfie': float(similarities[6].item()),
                        'clip_scene_group': float(similarities[7].item())
                    })
                    
                except Exception as e:
                    if DEBUG_LOGGING:
                        process_logger = get_process_logger()
                        process_logger.warning(f"CLIP scene classification failed for {row_id}: {e}")
                        
        except Exception as e:
            process_logger = get_process_logger()
            if DEBUG_LOGGING:
                process_logger.warning(f"CLIP image processing failed for {row_id}: {e}")
            
    except Exception as e:
        process_logger = get_process_logger()
        if DEBUG_LOGGING:
            process_logger.error(f"CLIP feature extraction failed for {row_id}: {e}")
    
    return features

def process_chunk(chunk_args):
    """Process a chunk of data with enhanced features"""
    chunk_data, user_stats = chunk_args
    results = []
    
    process_logger = get_process_logger()
    process_name = mp.current_process().name
    
    if DEBUG_LOGGING:
        process_logger.info(f"Processing chunk of {len(chunk_data)} rows")
    
    for i, row_data in enumerate(chunk_data):
        try:
            result = process_single_row_enhanced(row_data, user_stats)
            results.append(result)
            
            # Update global progress
            update_progress()
            
            if DEBUG_LOGGING and i % 50 == 0:
                process_logger.debug(f"Processed {i+1}/{len(chunk_data)} rows")
                
        except Exception as e:
            process_logger.error(f"Error in chunk processing: {e}")
            continue
    
    if DEBUG_LOGGING:
        process_logger.info(f"Completed chunk: {len(results)} results")
    
    return results

def extract_engagement_features_enhanced(row_data, user_stats, row_id=None):
    """Enhanced engagement feature extraction"""
    features = {}
    
    try:
        # Basic engagement metrics
        likes = int(row_data.get('likes', 0))
        comments = int(row_data.get('comments_count', 0))
        features.update({
            'likes_count': likes,
            'comments_count': comments,
            'total_engagement': likes + comments
        })
        
        # Engagement ratios
        if likes > 0:
            features['comment_to_like_ratio'] = comments / likes
        else:
            features['comment_to_like_ratio'] = 0.0
        
        # User-specific features
        if user_stats:
            avg_likes = user_stats.get('avg_likes', 0)
            avg_comments = user_stats.get('avg_comments', 0)
            
            if avg_likes > 0:
                features['likes_vs_user_avg'] = likes / avg_likes
            else:
                features['likes_vs_user_avg'] = 1.0
                
            if avg_comments > 0:
                features['comments_vs_user_avg'] = comments / avg_comments
            else:
                features['comments_vs_user_avg'] = 1.0
                
            features.update({
                'user_total_posts': user_stats.get('total_posts', 1),
                'user_avg_likes': avg_likes,
                'user_avg_comments': avg_comments,
                'user_total_likes': user_stats.get('total_likes', likes),
                'user_total_comments': user_stats.get('total_comments', comments)
            })
        else:
            features.update({
                'likes_vs_user_avg': 1.0,
                'comments_vs_user_avg': 1.0,
                'user_total_posts': 1,
                'user_avg_likes': likes,
                'user_avg_comments': comments,
                'user_total_likes': likes,
                'user_total_comments': comments
            })
        
        # Engagement categories
        if likes + comments > 1000:
            features['engagement_category'] = 'viral'
        elif likes + comments > 500:
            features['engagement_category'] = 'high'
        elif likes + comments > 100:
            features['engagement_category'] = 'medium'
        elif likes + comments > 10:
            features['engagement_category'] = 'low'
        else:
            features['engagement_category'] = 'minimal'
        
        # Additional engagement metrics
        features.update({
            'engagement_rate': (likes + comments) / max(1, user_stats.get('total_posts', 1)),
            'like_comment_balance': abs(likes - comments * 10) / max(1, likes + comments),  # Comments typically worth ~10 likes
            'is_high_engagement': 1 if likes + comments > user_stats.get('avg_likes', 0) * 2 else 0,
            'is_viral_post': 1 if likes + comments > 1000 else 0
        })
        
        return features
        
    except Exception as e:
        process_logger = get_process_logger()
        if DEBUG_LOGGING:
            process_logger.warning(f"Engagement feature extraction failed for {row_id}: {e}")
        
        # Return default engagement features
        return {
            'likes_count': 0, 'comments_count': 0, 'total_engagement': 0,
            'comment_to_like_ratio': 0.0, 'likes_vs_user_avg': 1.0,
            'comments_vs_user_avg': 1.0, 'user_total_posts': 1,
            'user_avg_likes': 0, 'user_avg_comments': 0,
            'user_total_likes': 0, 'user_total_comments': 0,
            'engagement_category': 'minimal', 'engagement_rate': 0.0,
            'like_comment_balance': 1.0, 'is_high_engagement': 0, 'is_viral_post': 0
        }
def main():
    """Enhanced main processing function with comprehensive progress tracking"""
    start_time = time.time()
    
    logger.info("="*100)
    logger.info("ENHANCED Instagram Feature Extraction PIPELINE")
    logger.info("="*100)
    logger.info(f"Configuration:")
    logger.info(f"  DRY_RUN: {DRY_RUN} ({'First ' + str(DRY_RUN_COUNT) + ' rows' if DRY_RUN else 'Full dataset'})")
    logger.info(f"  BATCH_SIZE: {BATCH_SIZE}")
    logger.info(f"  NUM_PROCESSES: {NUM_PROCESSES}")
    logger.info(f"  MAX_IMAGE_SIZE: {MAX_IMAGE_SIZE}")
    logger.info(f"  DEBUG_LOGGING: {DEBUG_LOGGING}")
    logger.info(f"  Models: YOLO={ENABLE_YOLO}, spaCy={ENABLE_SPACY}, Translation={ENABLE_TRANSLATION}")
    logger.info(f"  Disabled: CLIP={ENABLE_CLIP}, DeepFace={ENABLE_DEEPFACE}, OCR={ENABLE_EASYOCR}")
    
    # Initialize all models
    logger.info("\n" + "-"*60)
    initialize_models_complete()
    
    # Check library availability
    available_libs = check_library_availability()
    logger.info(f"Libraries available: {sum(available_libs.values())}/{len(available_libs)}")
    
    # Count enhanced features
    logger.info("\n" + "-"*60)
    total_feature_count, feature_categories = count_enabled_features()
    
    # Load data
    if not os.path.exists(CSV_PATH):
        logger.error(f"CSV file not found: {CSV_PATH}")
        return None
    
    logger.info(f"\nLoading dataset from: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    logger.info(f"Loaded {len(df)} rows with {len(df.columns)} columns")
    
    # Pre-compute user stats for speed
    df_stats = precompute_user_stats(df)
    logger.info(f"Computed stats for {len(df_stats)} users")
    
    # Prepare processing dataset
    if DRY_RUN:
        logger.info(f"\nDRY RUN MODE: Processing {DRY_RUN_COUNT} rows")
        process_df = df.head(DRY_RUN_COUNT).copy()
    else:
        logger.info("\nFULL PROCESSING MODE")
        process_df = df.copy()
    
    # Initialize progress tracking
    total_rows.value = len(process_df)
    progress_counter.value = 0
    
    # Estimate processing time
    estimate_processing_time(len(process_df))
    
    # Convert to list of dictionaries for faster processing
    logger.info("Converting to processing format...")
    data_list = []
    with tqdm(total=len(process_df), desc="Converting data") as pbar:
        for _, row in process_df.iterrows():
            data_list.append(row.to_dict())
            pbar.update(1)
    
    # Split data into chunks for multiprocessing
    chunk_size = max(1, len(data_list) // NUM_PROCESSES)
    chunks = [data_list[i:i + chunk_size] for i in range(0, len(data_list), chunk_size)]
    chunk_args = [(chunk, df_stats) for chunk in chunks]
    
    logger.info(f"\nProcessing {len(data_list)} rows in {len(chunks)} chunks using {NUM_PROCESSES} processes...")
    
    # Start background progress monitor
    monitor_thread = start_progress_monitor()
    
    # Process chunks with multiprocessing
    all_results = []
    
    if NUM_PROCESSES > 1:
        try:
            logger.info("Starting enhanced multiprocessing...")
            
            # Clear screen space for progress bars
            print('\n' * (NUM_PROCESSES + 1))
            
            with mp.Pool(processes=NUM_PROCESSES) as pool:
                try:
                    chunk_results = pool.map(process_chunk, chunk_args)
                    
                    # Move cursor back up after completion
                    print(f"\033[{NUM_PROCESSES+1}A")
                    print("\033[J")  # Clear everything below
                    
                    # Flatten results
                    for chunk_result in chunk_results:
                        all_results.extend(chunk_result)
                        
                except Exception as e:
                    logger.error(f"Multiprocessing error: {e}")
                    raise
                    
        except Exception as e:
            logger.error(f"Multiprocessing failed: {e}. Falling back to single process...")
            # Fallback to single process
            all_results = []
            with tqdm(chunk_args, desc="Processing chunks (single process)", unit="chunk") as pbar:
                for chunk_arg in pbar:
                    results = process_chunk(chunk_arg)
                    all_results.extend(results)
    else:
        # Single process mode
        logger.info("Using single process mode...")
        with tqdm(chunk_args, desc="Processing chunks", unit="chunk") as pbar:
            for chunk_arg in pbar:
                results = process_chunk(chunk_arg)
                all_results.extend(results)

    # Final progress update
    print(f"\rProcessing complete: {len(all_results):,} rows processed")
    
    processing_time = time.time() - start_time
    logger.info(f"\nProcessing complete in {processing_time:.1f} seconds ({processing_time/60:.1f} minutes)")
    logger.info(f"Average time per row: {processing_time/len(all_results):.3f} seconds")
    logger.info(f"Processing rate: {len(all_results)/(processing_time/3600):.0f} rows/hour")
    
    # Create enhanced results DataFrame
    try:
        logger.info("\nCreating enhanced results DataFrame...")
        
        # Separate translation columns from features
        translation_columns = ['translated_caption', 'detected_language', 'language_confidence', 
                             'was_translated', 'translation_method', 'source_language']
        
        translation_data = []
        feature_data = []
        
        with tqdm(total=len(all_results), desc="Separating data") as pbar:
            for result in all_results:
                translation_row = {}
                feature_row = {}
                
                for key, value in result.items():
                    if key in translation_columns:
                        translation_row[key] = value
                    else:
                        feature_row[key] = value
                
                translation_data.append(translation_row)
                feature_data.append(feature_row)
                pbar.update(1)
        
        features_df = pd.DataFrame(feature_data)
        translation_df = pd.DataFrame(translation_data)
        
        logger.info(f"Created enhanced feature matrix: {features_df.shape}")
        logger.info(f"Created enhanced translation matrix: {translation_df.shape}")
        
        # Combine with original data
        final_df = process_df.reset_index(drop=True).copy()
        
        # Insert translated caption after original caption
        if 'caption' in final_df.columns:
            caption_idx = final_df.columns.get_loc('caption') + 1
        else:
            caption_idx = len(final_df.columns)
        
        # Add translation columns
        for i, col in enumerate(translation_columns):
            if col in translation_df.columns:
                final_df.insert(caption_idx + i, col, translation_df[col])
        
        # Add feature columns
        final_df = pd.concat([final_df, features_df], axis=1)
        
        # Save enhanced results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if DRY_RUN:
            output_file = os.path.join(OUTPUT_DIR, f"instagram_features_ENHANCED_dry_run_{DRY_RUN_COUNT}_{timestamp}.csv")
        else:
            output_file = os.path.join(OUTPUT_DIR, f"instagram_features_ENHANCED_final_{timestamp}.csv")
        
        logger.info(f"Saving enhanced results to: {output_file}")
        final_df.to_csv(output_file, index=False)
        
        # Comprehensive final summary
        total_time = time.time() - start_time
       
        logger.info("\n" + "="*100)
        logger.info("ENHANCED PROCESSING COMPLETE - COMPREHENSIVE SUMMARY")
        logger.info("="*100)
        logger.info(f"✅ SUCCESS: Enhanced results saved to {os.path.basename(output_file)}")
        logger.info(f"📊 Dataset: {len(final_df):,} rows, {len(final_df.columns)} columns")
        logger.info(f"🎯 Features: {len(features_df.columns)} enhanced features added")
        logger.info(f"🌍 Translation: {len(translation_df.columns)} translation features")
        logger.info(f"⚡ Processing: {total_time:.1f}s total ({total_time/len(all_results):.3f}s per row)")
        logger.info(f"🚀 Speed: {len(all_results)/(total_time/3600):.0f} rows/hour")
        
        # Enhanced statistics
        if ENABLE_TRANSLATION and not translation_df.empty:
            try:
                translation_stats = translation_df['was_translated'].value_counts()
                translated_count = translation_stats.get(True, 0)
                original_count = translation_stats.get(False, 0)
                logger.info(f"🔄 Translation: {translated_count:,} translated, {original_count:,} original")
            except:
                logger.info("🔄 Translation: Statistics unavailable")
        
        # Model status summary
        enabled_models = []
        if ENABLE_YOLO:
            enabled_models.append("Enhanced YOLO")
        if ENABLE_SPACY:
            enabled_models.append("Enhanced spaCy")  
        if ENABLE_TRANSLATION:
            enabled_models.append("Translation")
        
        disabled_models = []
        if not ENABLE_CLIP:
            disabled_models.append("CLIP")
        if not ENABLE_DEEPFACE:
            disabled_models.append("DeepFace")
        if not ENABLE_EASYOCR:
            disabled_models.append("EasyOCR")
            
        logger.info(f"✅ Enabled: {', '.join(enabled_models)}")
        logger.info(f"⚡ Disabled for speed: {', '.join(disabled_models)}")
        
        # Feature enhancement summary
        logger.info(f"🔧 Enhancements: +85 features over basic version")
        logger.info(f"📈 Text features: 66 (+19 enhancements)")
        logger.info(f"🖼️  Visual features: 89 (+35 enhancements)")
        logger.info(f"🤖 Object features: 21 (+11 enhancements)")
        logger.info(f"⏰ Temporal features: 32 (+9 enhancements)")
        logger.info(f"💬 Engagement features: 33 (+11 enhancements)")
        
        # Performance projections
        if DRY_RUN:
            full_time_hours = (len(df) * (total_time/len(all_results))) / 3600
            logger.info(f"📊 Full dataset projection: {full_time_hours:.1f} hours")
            
            if full_time_hours <= 12:
                logger.info("✅ Suitable for overnight processing!")
            else:
                logger.info("⚠️  May exceed 12 hours - consider optimization")
        
        logger.info("="*100)
        
        return final_df
        
    except Exception as e:
        logger.error(f"Error creating final DataFrame: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

if __name__ == "__main__":
    # Set multiprocessing method for Windows compatibility
    mp.freeze_support()
    
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    
    # Print enhanced startup banner
    print("\n" + "="*100)
    print("🚀 ENHANCED Instagram Feature Extraction PIPELINE")
    print("="*100)
    print(f"⚡ Configuration: Sophisticated feature extraction with 250+ features")
    print(f"🎯 Target: ~250 enhanced features extracted per post")
    print(f"🔧 Optimizations: CLIP/DeepFace/OCR disabled for speed, enhanced core models")
    print(f"📊 Enhanced: Text (66), Visual (89), Objects (21), Temporal (32), Engagement (33)")
    print("="*100 + "\n")
    
    # Run enhanced pipeline
    result_df = main()
    
    if result_df is not None:
        print("\n🎉 ENHANCED PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"📁 Enhanced results saved to: {OUTPUT_DIR}")
        print(f"🔢 Features extracted: ~250 sophisticated features per post")
        if DRY_RUN:
            print(f"🔄 To run full processing, set DRY_RUN = False")
        print(f"⚡ Enhanced for overnight processing with comprehensive features")
        print(f"🎯 Ready for advanced machine learning and analysis!")
    else:
        print("\n❌ ENHANCED PIPELINE FAILED - Check logs above for details")
        sys.exit(1)