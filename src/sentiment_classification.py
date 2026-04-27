import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional
from transformers import BertTokenizer
from .bert_model import MultiAspectSentimentModel


class SentimentClassifier:
    def __init__(self, config: Dict, pooling_strategy: str = 'mean'):
        self.config = config
        self.pooling_strategy = pooling_strategy
        self.model_name = config['model']['name']
        self.num_labels = config['model']['num_labels']
        
        self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
        self.model = MultiAspectSentimentModel(config, pooling_strategy)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        self.sentiment_labels = {0: '负面', 1: '中性', 2: '正面'}
        self.sentiment_ids = {'负面': 0, '中性': 1, '正面': 2}
    
    def predict_single(self, text: str, aspect: Optional[str] = None) -> Tuple[int, str]:
        self.model.eval()
        
        if aspect:
            input_text = f"[CLS] {text} [SEP] {aspect} [SEP]"
        else:
            input_text = text
        
        encoding = self.tokenizer(
            input_text,
            max_length=self.config['data']['max_length'],
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        token_type_ids = encoding['token_type_ids'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask, token_type_ids=token_type_ids)
            logits = outputs['logits']
            predictions = torch.argmax(logits, dim=-1)
        
        pred_id = predictions.item()
        pred_label = self.sentiment_labels[pred_id]
        
        return pred_id, pred_label
    
    def predict_batch(self, texts: List[str], aspects: Optional[List[str]] = None) -> List[Tuple[int, str]]:
        self.model.eval()
        
        if aspects is None:
            aspects = [None] * len(texts)
        
        input_texts = []
        for text, aspect in zip(texts, aspects):
            if aspect:
                input_texts.append(f"<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]> {text} [SEP] {aspect} [SEP]")
            else:
                input_texts.append(text)
        
        encodings = self.tokenizer(
            input_texts,
            max_length=self.config['data']['max_length'],
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encodings['input_ids'].to(self.device)
        attention_mask = encodings['attention_mask'].to(self.device)
        token_type_ids = encodings['token_type_ids'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask, token_type_ids=token_type_ids)
            logits = outputs['logits']
            predictions = torch.argmax(logits, dim=-1)
        
        results = []
        for pred_id in predictions.cpu().numpy():
            pred_label = self.sentiment_labels[pred_id]
            results.append((pred_id, pred_label))
        
        return results
    
    def predict_aspect_sentiments(self, text: str, aspects: List[str]) -> Dict[str, Tuple[int, str]]:
        results = {}
        
        for aspect in aspects:
            pred_id, pred_label = self.predict_single(text, aspect)
            results[aspect] = (pred_id, pred_label)
        
        return results
    
    def predict_with_probabilities(self, text: str, aspect: Optional[str] = None) -> Tuple[int, str, List[float]]:
        self.model.eval()
        
        if aspect:
            input_text = f"<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]> {text} [SEP] {aspect} [SEP]"
        else:
            input_text = text
        
        encoding = self.tokenizer(
            input_text,
            max_length=self.config['data']['max_length'],
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        token_type_ids = encoding['token_type_ids'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask, token_type_ids=token_type_ids)
            logits = outputs['logits']
            probabilities = F.softmax(logits, dim=-1)
            predictions = torch.argmax(logits, dim=-1)
        
        pred_id = predictions.item()
        pred_label = self.sentiment_labels[pred_id]
        prob_list = probabilities.cpu().numpy()[0].tolist()
        
        return pred_id, pred_label, prob_list
    
    def get_sentiment_distribution(self, text: str, aspect: Optional[str] = None) -> Dict[str, float]:
        _, _, probabilities = self.predict_with_probabilities(text, aspect)
        
        distribution = {
            '负面': probabilities[0],
            '中性': probabilities[1],
            '正面': probabilities[2]
        }
        
        return distribution
    
    def load_model(self, model_path: str):
        self.model = MultiAspectSentimentModel.load_model(
            model_path, 
            self.config, 
            self.pooling_strategy
        )
        self.model.to(self.device)
    
    def save_model(self, save_path: str):
        self.model.save_model(save_path)


class AspectSentimentPipeline:
    def __init__(self, config: Dict, pooling_strategy: str = 'mean'):
        from .aspect_extraction import AspectExtractor
        
        self.config = config
        self.pooling_strategy = pooling_strategy
        
        self.aspect_extractor = AspectExtractor(config)
        self.sentiment_classifier = SentimentClassifier(config, pooling_strategy)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def analyze(self, text: str, extract_method: str = 'rule') -> Dict:
        aspects = self.aspect_extractor.extract_aspects(text, method=extract_method)
        
        if not aspects:
            pred_id, pred_label = self.sentiment_classifier.predict_single(text)
            return {
                'text': text,
                'aspects': [],
                'overall_sentiment': {
                    'id': pred_id,
                    'label': pred_label
                },
                'aspect_sentiments': {}
            }
        
        aspect_sentiments = self.sentiment_classifier.predict_aspect_sentiments(text, aspects)
        
        sentiment_ids = [sent[0] for sent in aspect_sentiments.values()]
        if sentiment_ids:
            avg_sentiment = sum(sentiment_ids) / len(sentiment_ids)
            if avg_sentiment >= 1.5:
                overall_id = 2
                overall_label = '正面'
            elif avg_sentiment <= 0.5:
                overall_id = 0
                overall_label = '负面'
            else:
                overall_id = 1
                overall_label = '中性'
        else:
            pred_id, pred_label = self.sentiment_classifier.predict_single(text)
            overall_id = pred_id
            overall_label = pred_label
        
        aspect_results = {}
        for aspect, (sent_id, sent_label) in aspect_sentiments.items():
            aspect_results[aspect] = {
                'id': sent_id,
                'label': sent_label
            }
        
        return {
            'text': text,
            'aspects': aspects,
            'overall_sentiment': {
                'id': overall_id,
                'label': overall_label
            },
            'aspect_sentiments': aspect_results
        }
    
    def analyze_batch(self, texts: List[str], extract_method: str = 'rule') -> List[Dict]:
        return [self.analyze(text, extract_method) for text in texts]
    
    def load_models(self, aspect_model_path: Optional[str] = None, 
                    sentiment_model_path: Optional[str] = None):
        if sentiment_model_path:
            self.sentiment_classifier.load_model(sentiment_model_path)
        
        if aspect_model_path and hasattr(self.aspect_extractor, 'bert_extractor'):
            checkpoint = torch.load(aspect_model_path, map_location=self.device)
            self.aspect_extractor.bert_extractor.load_state_dict(checkpoint)
