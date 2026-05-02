import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any
from transformers import (
    T5ForConditionalGeneration, 
    T5Tokenizer, 
    T5Config,
    get_linear_schedule_with_warmup
)
from torch.utils.data import DataLoader, Dataset
import re
import time
import random
import math
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .knowledge_graph import KnowledgeGraph


class SynonymAugmenter:
    DEFAULT_SYNONYMS = {
        '屏幕': ['显示屏', '屏幕显示', '显示效果', '画面'],
        '拍照': ['相机', '摄像头', '摄影', '拍摄', '相片'],
        '电池': ['续航', '电量', '充电', '待机', '耗电'],
        '性能': ['处理器', '运行速度', '流畅度', '性能表现'],
        '价格': ['价钱', '价位', '售价', '性价比'],
        '外观': ['颜值', '设计', '样子', '外形'],
        '手感': ['握持', '重量', '触感', '握感'],
        '服务': ['服务态度', '客服', '服务质量'],
        '环境': ['氛围', '装修', '卫生', '店内环境'],
        '菜品': ['味道', '口味', '菜', '食物'],
        '房间': ['客房', '住宿', '卫生情况'],
        '清晰': ['清楚', '细腻', '高清', '明亮'],
        '模糊': ['不清楚', '浑浊', '昏暗'],
        '流畅': ['顺畅', '快速', '不卡'],
        '卡顿': ['慢', '停滞', '不顺畅'],
        '好': ['不错', '优秀', '棒', '完美'],
        '差': ['糟糕', '不好', '劣质'],
        '舒服': ['舒适', '安逸'],
        '干净': ['整洁', '清洁'],
        '安静': ['宁静', '寂静'],
        '热情': ['周到', '友好'],
        '便宜': ['实惠', '划算'],
        '贵': ['昂贵', '不便宜'],
        '好吃': ['美味', '可口'],
        '难吃': ['不好吃', '难以下咽'],
    }
    
    def __init__(self, knowledge_graph: Optional[KnowledgeGraph] = None):
        self.knowledge_graph = knowledge_graph
        self.synonyms = self.DEFAULT_SYNONYMS.copy()
        
        if self.knowledge_graph:
            for aspect, relations in self.knowledge_graph.aspect_affect_relations.items():
                synonyms = []
                if 'related_aspects' in relations:
                    synonyms.extend(relations['related_aspects'])
                if 'positive_affect' in relations:
                    synonyms.extend(relations['positive_affect'])
                if 'negative_affect' in relations:
                    synonyms.extend(relations['negative_affect'])
                if synonyms:
                    if aspect not in self.synonyms:
                        self.synonyms[aspect] = []
                    for syn in synonyms:
                        if syn not in self.synonyms[aspect] and syn != aspect:
                            self.synonyms[aspect].append(syn)
    
    def get_synonyms(self, word: str) -> List[str]:
        synonyms = self.synonyms.get(word, [])
        if not synonyms and self.knowledge_graph:
            synonyms = self.knowledge_graph.get_aspect_synonyms(word)
        return [s for s in synonyms if s != word]
    
    def replace_synonyms(self, text: str, replace_prob: float = 0.2) -> str:
        if replace_prob <= 0:
            return text
        
        words = list(self.synonyms.keys())
        words.sort(key=len, reverse=True)
        
        for word in words:
            if random.random() < replace_prob:
                synonyms = self.get_synonyms(word)
                if synonyms:
                    replacement = random.choice(synonyms)
                    pattern = r'(?<![\u4e00-\u9fff])(?:' + re.escape(word) + r')(?![\u4e00-\u9fff])'
                    text = re.sub(pattern, replacement, text)
        
        return text
    
    def augment_text(self, text: str, replace_prob: float = 0.2, 
                     augment_times: int = 1) -> List[str]:
        augmented_texts = [text]
        
        for _ in range(augment_times):
            augmented = self.replace_synonyms(text, replace_prob)
            if augmented != text and augmented not in augmented_texts:
                augmented_texts.append(augmented)
        
        return augmented_texts


class AspectSentimentDataset(Dataset):
    def __init__(self, texts: List[str], aspect_sentiments: List[Dict], 
                 tokenizer: T5Tokenizer, max_length: int = 128,
                 max_target_length: int = 64,
                 knowledge_graph: Optional[KnowledgeGraph] = None,
                 enable_augmentation: bool = False,
                 synonym_replace_prob: float = 0.2,
                 augment_times: int = 2):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_target_length = max_target_length
        self.enable_augmentation = enable_augmentation
        self.synonym_replace_prob = synonym_replace_prob
        
        self.augmenter = SynonymAugmenter(knowledge_graph)
        
        self.original_texts = texts
        self.original_aspect_sentiments = aspect_sentiments
        
        if enable_augmentation:
            self.texts, self.aspect_sentiments = self._augment_dataset(
                texts, aspect_sentiments, augment_times
            )
        else:
            self.texts = texts
            self.aspect_sentiments = aspect_sentiments
    
    def _augment_dataset(self, texts: List[str], aspect_sentiments: List[Dict],
                         augment_times: int) -> Tuple[List[str], List[Dict]]:
        augmented_texts = []
        augmented_aspect_sentiments = []
        
        for text, aspect_sentiment in zip(texts, aspect_sentiments):
            augmented_texts.append(text)
            augmented_aspect_sentiments.append(aspect_sentiment)
            
            if random.random() < 0.5:
                augmented_variations = self.augmenter.augment_text(
                    text, self.synonym_replace_prob, augment_times
                )
                
                for aug_text in augmented_variations[1:]:
                    if aug_text != text:
                        augmented_texts.append(aug_text)
                        augmented_aspect_sentiments.append(aspect_sentiment)
        
        combined = list(zip(augmented_texts, augmented_aspect_sentiments))
        random.shuffle(combined)
        augmented_texts, augmented_aspect_sentiments = zip(*combined)
        
        return list(augmented_texts), list(augmented_aspect_sentiments)
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        aspect_sentiment = self.aspect_sentiments[idx]
        
        input_text = self._format_input(text)
        target_text = self._format_target(aspect_sentiment)
        
        encoding = self.tokenizer(
            input_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        target_encoding = self.tokenizer(
            target_text,
            max_length=self.max_target_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        labels = target_encoding['input_ids'].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': labels,
            'text': text,
            'aspect_sentiment': aspect_sentiment
        }
    
    def _format_input(self, text: str) -> str:
        return f"分析情感: {text}"
    
    def _format_target(self, aspect_sentiment: Dict) -> str:
        aspects = aspect_sentiment.get('aspects', [])
        sentiments = aspect_sentiment.get('sentiments', [])
        
        sentiment_labels = {0: '负面', 1: '中性', 2: '正面'}
        
        parts = []
        for aspect, sentiment in zip(aspects, sentiments):
            sentiment_str = sentiment_labels.get(sentiment, '中性')
            parts.append(f"{aspect}:{sentiment_str}")
        
        return " | ".join(parts)


class ZeroShotAspectSentimentDataset(Dataset):
    def __init__(self, texts: List[str], tokenizer: T5Tokenizer,
                 candidate_aspects: List[str] = None,
                 max_length: int = 128):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        if candidate_aspects is None:
            self.candidate_aspects = [
                '屏幕', '拍照', '电池', '性能', '价格', '外观', '手感',
                '服务', '环境', '菜品', '房间', '面料', '款式',
                '显示', '相机', '续航', '处理器', '质量', '味道'
            ]
        else:
            self.candidate_aspects = candidate_aspects
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        all_encodings = []
        for aspect in self.candidate_aspects:
            input_text = f"判断: {text} 关于{aspect}的情感是:"
            
            encoding = self.tokenizer(
                input_text,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            all_encodings.append({
                'input_ids': encoding['input_ids'].squeeze(0),
                'attention_mask': encoding['attention_mask'].squeeze(0),
                'aspect': aspect
            })
        
        return {
            'text': text,
            'candidate_encodings': all_encodings,
            'candidate_aspects': self.candidate_aspects
        }


class T5GenerativeModel(nn.Module):
    SENTIMENT_MAP = {'负面': 0, '中性': 1, '正面': 2}
    SENTIMENT_LABELS = {0: '负面', 1: '中性', 2: '正面'}
    
    def __init__(self, model_name_or_path: str = 't5-small', 
                 model_config: Optional[Dict] = None,
                 knowledge_graph: Optional[KnowledgeGraph] = None,
                 device: Optional[str] = None):
        super().__init__()
        
        self.model_name_or_path = model_name_or_path
        self.model_config = model_config if model_config else {}
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        
        self._load_model_and_tokenizer()
        
        self.knowledge_graph = knowledge_graph if knowledge_graph else KnowledgeGraph()
        
        self.to(self.device)
        
        self._initialize_knowledge_encoder()
    
    def _load_model_and_tokenizer(self):
        model_path = self.model_config.get('model_path')
        model_name = self.model_config.get('model_name', 't5-small')
        
        if model_path and model_path != 'null':
            actual_path = model_path
        else:
            actual_path = self.model_name_or_path if self.model_name_or_path else model_name
        
        print(f"加载T5模型: {actual_path}")
        
        self.config = T5Config.from_pretrained(actual_path)
        self.tokenizer = T5Tokenizer.from_pretrained(actual_path)
        self.model = T5ForConditionalGeneration.from_pretrained(actual_path)
        
        self.model_path_used = actual_path
    
    def _initialize_knowledge_encoder(self):
        hidden_size = self.config.d_model
        
        self.knowledge_encoder = nn.Sequential(
            nn.Linear(hidden_size + 1, hidden_size),
            nn.Tanh(),
            nn.Dropout(0.1)
        )
        
        self.knowledge_gate = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Sigmoid()
        )
        
        self.to(self.device)
    
    def forward(self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                labels: Optional[torch.Tensor] = None,
                knowledge_weights: Optional[torch.Tensor] = None,
                decoder_input_ids: Optional[torch.Tensor] = None,
                decoder_attention_mask: Optional[torch.Tensor] = None,
                texts: Optional[List[str]] = None) -> Dict[str, Any]:
        
        if knowledge_weights is None and texts is not None:
            knowledge_weights = self._build_knowledge_weights_from_texts(
                texts, input_ids.size(1)
            ).to(self.device)
        
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            output_hidden_states=True,
            output_attentions=True
        )
        
        if knowledge_weights is not None and hasattr(self, 'knowledge_encoder'):
            encoder_outputs = outputs.encoder_last_hidden_state
            
            knowledge_weights_expanded = knowledge_weights.unsqueeze(-1)
            knowledge_weights_expanded = knowledge_weights_expanded.expand(
                -1, -1, self.config.d_model
            )
            
            concat_emb = torch.cat([encoder_outputs, knowledge_weights_expanded], dim=-1)
            knowledge_encoded = self.knowledge_encoder(concat_emb)
            
            gate_input = torch.cat([encoder_outputs, knowledge_encoded], dim=-1)
            gate = self.knowledge_gate(gate_input)
            
            enhanced_encoder_outputs = gate * knowledge_encoded + (1 - gate) * encoder_outputs
            
            return {
                'loss': outputs.loss,
                'logits': outputs.logits,
                'encoder_last_hidden_state': enhanced_encoder_outputs,
                'knowledge_weights': knowledge_weights,
                'encoder_hidden_states': outputs.encoder_hidden_states,
                'attentions': outputs.attentions
            }
        
        return {
            'loss': outputs.loss,
            'logits': outputs.logits,
            'encoder_last_hidden_state': outputs.encoder_last_hidden_state,
            'knowledge_weights': knowledge_weights,
            'encoder_hidden_states': outputs.encoder_hidden_states,
            'attentions': outputs.attentions
        }
    
    def _build_knowledge_weights_from_texts(self, texts: List[str], 
                                               max_length: int) -> torch.Tensor:
        batch_size = len(texts)
        knowledge_weights = torch.zeros(batch_size, max_length)
        
        for i, text in enumerate(texts):
            weights = self._compute_knowledge_weights_for_text(text, max_length)
            knowledge_weights[i] = weights
        
        return knowledge_weights
    
    def _compute_knowledge_weights_for_text(self, text: str, max_length: int) -> torch.Tensor:
        weights = torch.zeros(max_length)
        
        affect_words = self.knowledge_graph.wordnet_affect.find_affect_words_in_text(text)
        sentic_concepts = self.knowledge_graph.sentic_net.find_concepts_in_text(text)
        
        for word, emotion, category, start, end in affect_words:
            pos = min(start, max_length - 1)
            if category == 'positive':
                weights[pos:min(end, max_length)] = 0.8
            elif category == 'negative':
                weights[pos:min(end, max_length)] = -0.8
            else:
                weights[pos:min(end, max_length)] = 0.3
        
        for concept, polarity, start, end in sentic_concepts:
            pos = min(start, max_length - 1)
            current_weight = weights[pos].item()
            if abs(polarity) > abs(current_weight):
                weights[pos:min(end, max_length)] = polarity
        
        return weights
    
    def generate(self,
                 input_ids: torch.Tensor,
                 attention_mask: torch.Tensor,
                 max_length: int = 64,
                 num_beams: int = 4,
                 texts: Optional[List[str]] = None,
                 **kwargs) -> torch.Tensor:
        self.eval()
        
        with torch.no_grad():
            if texts is not None:
                knowledge_weights = self._build_knowledge_weights_from_texts(
                    texts, input_ids.size(1)
                ).to(self.device)
                
                outputs = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=max_length,
                    num_beams=num_beams,
                    **kwargs
                )
            else:
                outputs = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=max_length,
                    num_beams=num_beams,
                    **kwargs
                )
        
        return outputs
    
    def parse_generated_text(self, generated_text: str) -> Dict[str, Any]:
        result = {
            'aspects': [],
            'sentiments': [],
            'sentiment_labels': []
        }
        
        if not generated_text or '|' not in generated_text and ':' not in generated_text:
            return result
        
        parts = [p.strip() for p in generated_text.split('|')]
        
        for part in parts:
            if ':' in part:
                aspect_part, sentiment_part = part.split(':', 1)
                aspect = aspect_part.strip()
                sentiment = sentiment_part.strip()
                
                sentiment_id = self.SENTIMENT_MAP.get(sentiment, 1)
                
                result['aspects'].append(aspect)
                result['sentiments'].append(sentiment_id)
                result['sentiment_labels'].append(sentiment)
        
        return result
    
    def analyze_text(self, text: str, max_length: int = 128) -> Dict[str, Any]:
        self.eval()
        
        input_text = f"分析情感: {text}"
        
        encoding = self.tokenizer(
            input_text,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        with torch.no_grad():
            generated_ids = self.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=64,
                num_beams=4,
                texts=[text]
            )
        
        generated_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        
        parsed = self.parse_generated_text(generated_text)
        
        return {
            'text': text,
            'generated_text': generated_text,
            'aspects': parsed['aspects'],
            'sentiments': parsed['sentiments'],
            'sentiment_labels': parsed['sentiment_labels']
        }
    
    def zero_shot_analyze(self, text: str, 
                           candidate_aspects: List[str] = None,
                           max_length: int = 128,
                           max_candidates: int = 10,
                           use_pseudo_log_likelihood: bool = True,
                           score_threshold: float = 0.3) -> Dict[str, Any]:
        self.eval()
        
        if candidate_aspects is None:
            candidate_aspects = [
                '屏幕', '拍照', '电池', '性能', '价格', '外观', '手感',
                '服务', '环境', '菜品', '房间', '面料', '款式',
                '显示', '相机', '续航', '处理器', '质量', '味道'
            ]
        
        relevant_candidates = self._filter_relevant_candidates(text, candidate_aspects, max_candidates)
        
        results = {
            'text': text,
            'aspects': [],
            'sentiments': [],
            'sentiment_labels': [],
            'candidate_scores': {},
            'all_candidates_scores': {}
        }
        
        sentiment_candidates = ['正面', '中性', '负面']
        
        for aspect in relevant_candidates:
            if use_pseudo_log_likelihood:
                scores = self._compute_pseudo_log_likelihood(
                    text, aspect, sentiment_candidates, max_length
                )
            else:
                scores = self._compute_simple_scores(
                    text, aspect, sentiment_candidates, max_length
                )
            
            total_score = sum(scores.values())
            normalized_scores = {s: sc / (total_score + 1e-10) for s, sc in scores.items()}
            
            best_sentiment = max(normalized_scores.keys(), key=lambda s: normalized_scores[s])
            best_score = normalized_scores[best_sentiment]
            best_sentiment_id = self.SENTIMENT_MAP[best_sentiment]
            
            results['all_candidates_scores'][aspect] = {
                'raw_scores': scores,
                'normalized_scores': normalized_scores,
                'best_sentiment': best_sentiment,
                'best_score': best_score
            }
            
            if best_score > score_threshold:
                results['candidate_scores'][aspect] = {
                    'score': best_score,
                    'sentiment': best_sentiment,
                    'sentiment_id': best_sentiment_id
                }
                results['aspects'].append(aspect)
                results['sentiments'].append(best_sentiment_id)
                results['sentiment_labels'].append(best_sentiment)
        
        return results
    
    def _filter_relevant_candidates(self, text: str, candidates: List[str], 
                                      max_candidates: int) -> List[str]:
        if len(candidates) <= max_candidates:
            return candidates
        
        scores = []
        for candidate in candidates:
            if candidate in text:
                scores.append((candidate, 1.0))
            else:
                score = self._compute_semantic_overlap(text, candidate)
                scores.append((candidate, score))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        
        return [c for c, s in scores[:max_candidates] if s > 0.0]
    
    def _compute_semantic_overlap(self, text: str, candidate: str) -> float:
        text_chars = set(text)
        candidate_chars = set(candidate)
        
        if not candidate_chars:
            return 0.0
        
        intersection = len(text_chars & candidate_chars)
        union = len(text_chars | candidate_chars)
        
        return intersection / union if union > 0 else 0.0
    
    def _compute_pseudo_log_likelihood(self, text: str, aspect: str, 
                                         sentiment_candidates: List[str],
                                         max_length: int) -> Dict[str, float]:
        scores = {}
        
        for sentiment in sentiment_candidates:
            input_text = f"判断: {text} 关于{aspect}的情感是{sentiment}"
            
            encoding = self.tokenizer(
                input_text,
                max_length=max_length,
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=input_ids
                )
                
                logits = outputs.logits
                labels_shifted = input_ids[:, 1:].contiguous()
                logits_shifted = logits[:, :-1, :].contiguous()
                
                log_probs = torch.log_softmax(logits_shifted, dim=-1)
                
                gathered_log_probs = log_probs.gather(
                    2, labels_shifted.unsqueeze(-1)
                ).squeeze(-1)
                
                mask = (labels_shifted != self.tokenizer.pad_token_id)
                masked_log_probs = gathered_log_probs * mask
                
                sum_log_probs = masked_log_probs.sum(dim=1)
                num_tokens = mask.sum(dim=1)
                
                avg_log_prob = sum_log_probs / (num_tokens + 1e-10)
                
                perplexity = torch.exp(-avg_log_prob)
                
                score = 1.0 / (perplexity.item() + 1e-10)
            
            scores[sentiment] = score
        
        return scores
    
    def _compute_simple_scores(self, text: str, aspect: str,
                                 sentiment_candidates: List[str],
                                 max_length: int) -> Dict[str, float]:
        scores = {}
        
        for sentiment in sentiment_candidates:
            input_text = f"判断: {text} 关于{aspect}的情感是{sentiment}"
            
            encoding = self.tokenizer(
                input_text,
                max_length=max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=input_ids
                )
                score = -outputs.loss.item() if outputs.loss is not None else 0
            
            scores[sentiment] = score
        
        return scores


class T5Trainer:
    def __init__(self, model: T5GenerativeModel, config: Dict):
        self.model = model
        self.config = config
        self.device = model.device
        self.training_history = []
    
    def train(self,
              train_loader: DataLoader,
              val_loader: DataLoader,
              epochs: int = 3,
              learning_rate: float = 3e-5,
              warmup_ratio: float = 0.1,
              max_grad_norm: float = 1.0,
              save_dir: Optional[str] = None) -> Dict[str, Any]:
        
        from transformers import AdamW
        
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        
        num_training_steps = len(train_loader) * epochs
        num_warmup_steps = int(num_training_steps * warmup_ratio)
        
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )
        
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            self.model.train()
            total_train_loss = 0
            num_train_batches = 0
            
            progress_bar = tqdm(train_loader, desc=f"T5训练 Epoch {epoch+1}/{epochs}")
            
            for batch in progress_bar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                texts = batch.get('text', [])
                
                self.model.zero_grad()
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    texts=texts
                )
                
                loss = outputs['loss']
                total_train_loss += loss.item()
                num_train_batches += 1
                
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                progress_bar.set_postfix({'loss': loss.item()})
            
            avg_train_loss = total_train_loss / num_train_batches
            
            val_loss, val_metrics = self.evaluate(val_loader)
            
            epoch_history = {
                'epoch': epoch + 1,
                'train_loss': avg_train_loss,
                'val_loss': val_loss,
                'val_accuracy': val_metrics.get('accuracy', 0),
                'val_f1': val_metrics.get('f1', 0)
            }
            self.training_history.append(epoch_history)
            
            print(f"\nEpoch {epoch+1}/{epochs}")
            print(f"训练损失: {avg_train_loss:.4f}")
            print(f"验证损失: {val_loss:.4f}")
            print(f"验证指标: {val_metrics}")
            
            if val_loss < best_val_loss and save_dir is not None:
                best_val_loss = val_loss
                self.save_model(save_dir)
                print(f"模型已保存到: {save_dir}")
        
        return {
            'training_history': self.training_history,
            'best_val_loss': best_val_loss
        }
    
    def evaluate(self, data_loader: DataLoader) -> Tuple[float, Dict[str, float]]:
        self.model.eval()
        
        total_loss = 0
        num_batches = 0
        
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                aspect_sentiment = batch.get('aspect_sentiment', {})
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs['loss']
                if loss is not None:
                    total_loss += loss.item()
                    num_batches += 1
                
                generated_ids = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=64,
                    num_beams=4
                )
                
                for i, gen_id in enumerate(generated_ids):
                    gen_text = self.model.tokenizer.decode(gen_id, skip_special_tokens=True)
                    parsed = self.model.parse_generated_text(gen_text)
                    
                    gt_aspects = aspect_sentiment[i].get('aspects', []) if i < len(aspect_sentiment) else []
                    gt_sentiments = aspect_sentiment[i].get('sentiments', []) if i < len(aspect_sentiment) else []
                    
                    for gt_aspect, gt_sentiment in zip(gt_aspects, gt_sentiments):
                        if gt_aspect in parsed['aspects']:
                            idx = parsed['aspects'].index(gt_aspect)
                            pred_sentiment = parsed['sentiments'][idx]
                        else:
                            pred_sentiment = 1
                        
                        all_labels.append(gt_sentiment)
                        all_predictions.append(pred_sentiment)
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        
        metrics = {}
        if all_labels:
            metrics['accuracy'] = accuracy_score(all_labels, all_predictions)
            metrics['precision'] = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
            metrics['recall'] = recall_score(all_labels, all_predictions, average='weighted', zero_division=0)
            metrics['f1'] = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
        
        return avg_loss, metrics
    
    def save_model(self, save_dir: str):
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        self.model.model.save_pretrained(save_dir)
        self.model.tokenizer.save_pretrained(save_dir)
        
        import json
        history_path = os.path.join(save_dir, 'training_history.json')
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(self.training_history, f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load_model(cls, model_path: str, config: Dict) -> 'T5Trainer':
        model = T5GenerativeModel(model_name=model_path)
        return cls(model, config)


class ModelComparison:
    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.results = {}
        self.inference_times = {}
    
    def compare_models(self,
                  bert_model: nn.Module,
                  t5_model: T5GenerativeModel,
                  test_texts: List[str],
                  test_aspects: List[List[str]],
                  test_sentiments: List[List[int]],
                  tokenizer,
                  batch_size: int = 8) -> Dict[str, Any]:
        
        print("\n" + "="*60)
        print("开始模型对比实验")
        print("="*60)
        
        print("\n1. 评估BERT模型...")
        bert_results, bert_inference_time = self._evaluate_bert_model(
            bert_model, test_texts, test_aspects, test_sentiments,
            tokenizer, batch_size
        )
        
        print("\n2. 评估T5生成式模型...")
        t5_results, t5_inference_time = self._evaluate_t5_model(
            t5_model, test_texts, test_aspects, test_sentiments,
            batch_size
        )
        
        self.results = {
            'bert': bert_results,
            't5': t5_results
        }
        
        self.inference_times = {
            'bert': bert_inference_time,
            't5': t5_inference_time
        }
        
        print("\n" + "="*60)
        print("对比实验结果汇总")
        print("="*60)
        
        print(f"\n{'指标':<15}{'BERT模型':<15}{'T5生成模型':<15}")
        print("-"*50)
        
        for metric in ['accuracy', 'precision', 'recall', 'f1']:
            bert_val = bert_results.get(metric, 0)
            t5_val = t5_results.get(metric, 0)
            print(f"{metric:<15}{bert_val:.4f}{'':<10}{t5_val:.4f}")
        
        print("\n推理速度对比:")
        print(f"  BERT模型: {bert_inference_time:.4f} 秒/样本")
        print(f"  T5生成模型: {t5_inference_time:.4f} 秒/样本")
        
        bert_f1 = bert_results.get('f1', 0)
        t5_f1 = t5_results.get('f1', 0)
        
        if t5_f1 > bert_f1:
            print(f"\n结论: T5生成式模型在F1分数上表现更好 (+{(t5_f1 - bert_f1):.4f})")
        else:
            print(f"\n结论: BERT模型在F1分数上表现更好 (+{(bert_f1 - t5_f1):.4f})")
        
        return {
            'metrics': self.results,
            'inference_times': self.inference_times,
            'report': self._generate_comparison_report()
        }
    
    def _evaluate_bert_model(self,
                               model: nn.Module,
                               test_texts: List[str],
                               test_aspects: List[List[str]],
                               test_sentiments: List[List[int]],
                               tokenizer,
                               batch_size: int) -> Tuple[Dict[str, float], float]:
        model.eval()
        model.to(self.device)
        
        all_predictions = []
        all_labels = []
        
        start_time = time.time()
        
        with torch.no_grad():
            for i in range(0, len(test_texts), batch_size):
                batch_texts = test_texts[i:i+batch_size]
                batch_aspects = test_aspects[i:i+batch_size]
                batch_sentiments = test_sentiments[i:i+batch_size]
                
                for text, aspects, sents in zip(batch_texts, batch_aspects, batch_sentiments):
                    for aspect_idx, (aspect, sentiment) in enumerate(zip(aspects, sents)):
                        input_text = f"<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]> {text} [SEP] {aspect} [SEP]"
                        
                        encoding = tokenizer(
                            input_text,
                            max_length=self.config['data']['max_length'],
                            padding='max_length',
                            truncation=True,
                            return_tensors='pt'
                        )
                        
                        input_ids = encoding['input_ids'].to(self.device)
                        attention_mask = encoding['attention_mask'].to(self.device)
                        token_type_ids = encoding['token_type_ids'].to(self.device)
                        
                        outputs = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            token_type_ids=token_type_ids
                        )
                        
                        if 'sentiment_logits' in outputs:
                            logits = outputs['sentiment_logits']
                        else:
                            logits = outputs['logits']
                        
                        prediction = torch.argmax(logits, dim=-1).cpu().numpy()[0]
                        
                        all_labels.append(sentiment)
                        all_predictions.append(prediction)
        
        inference_time = (time.time() - start_time) / len(test_texts)
        
        metrics = {}
        if all_labels:
            metrics['accuracy'] = accuracy_score(all_labels, all_predictions)
            metrics['precision'] = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
            metrics['recall'] = recall_score(all_labels, all_predictions, average='weighted', zero_division=0)
            metrics['f1'] = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
        
        return metrics, inference_time
    
    def _evaluate_t5_model(self,
                             model: T5GenerativeModel,
                             test_texts: List[str],
                             test_aspects: List[List[str]],
                             test_sentiments: List[List[int]],
                             batch_size: int) -> Tuple[Dict[str, float], float]:
        model.eval()
        model.to(self.device)
        
        all_predictions = []
        all_labels = []
        
        start_time = time.time()
        
        with torch.no_grad():
            for text, aspects, sents in zip(test_texts, test_aspects, test_sentiments):
                result = model.analyze_text(text)
                
                pred_aspects = result['aspects']
                pred_sentiments = result['sentiments']
                
                for gt_aspect, gt_sentiment in zip(aspects, sents):
                    if gt_aspect in pred_aspects:
                        idx = pred_aspects.index(gt_aspect)
                        pred_sentiment = pred_sentiments[idx]
                    else:
                        pred_sentiment = 1
                    
                    all_labels.append(gt_sentiment)
                    all_predictions.append(pred_sentiment)
        
        inference_time = (time.time() - start_time) / len(test_texts)
        
        metrics = {}
        if all_labels:
            metrics['accuracy'] = accuracy_score(all_labels, all_predictions)
            metrics['precision'] = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
            metrics['recall'] = recall_score(all_labels, all_predictions, average='weighted', zero_division=0)
            metrics['f1'] = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
        
        return metrics, inference_time
    
    def _generate_comparison_report(self) -> str:
        lines = []
        lines.append("="*60)
        lines.append("模型对比实验详细报告")
        lines.append("="*60)
        lines.append("")
        
        lines.append("一、性能指标对比")
        lines.append("-"*50)
        lines.append(f"{'指标':<15}{'BERT模型':<15}{'T5生成模型':<15}{'差异':<10}")
        lines.append("-"*55)
        
        for metric in ['accuracy', 'precision', 'recall', 'f1']:
            bert_val = self.results['bert'].get(metric, 0)
            t5_val = self.results['t5'].get(metric, 0)
            diff = t5_val - bert_val
            diff_str = f"+{diff:.4f}" if diff >= 0 else f"{diff:.4f}"
            lines.append(f"{metric:<15}{bert_val:.4f}{'':<10}{t5_val:.4f}{'':<10}{diff_str}")
        
        lines.append("")
        lines.append("二、推理速度对比")
        lines.append("-"*50)
        bert_time = self.inference_times.get('bert', 0)
        t5_time = self.inference_times.get('t5', 0)
        lines.append(f"BERT模型: {bert_time:.4f} 秒/样本")
        lines.append(f"T5生成模型: {t5_time:.4f} 秒/样本")
        
        speedup = bert_time / t5_time if t5_time > 0 else 0
        lines.append(f"速度比 (T5/BERT): {speedup:.2f}x")
        
        lines.append("")
        lines.append("三、结论")
        lines.append("-"*50)
        
        bert_f1 = self.results['bert'].get('f1', 0)
        t5_f1 = self.results['t5'].get('f1', 0)
        
        if t5_f1 > bert_f1:
            lines.append(f"T5生成式模型在F1分数上表现更优 (+{(t5_f1 - bert_f1):.4f})")
            lines.append("生成式框架更适合统一的属性抽取和情感分类任务")
        elif bert_f1 > t5_f1:
            lines.append(f"BERT模型在F1分数上表现更优 (+{(bert_f1 - t5_f1):.4f})")
            lines.append("传统微调方法在特定任务上仍有优势")
        else:
            lines.append("两种模型在F1分数上表现相当")
        
        if bert_time < t5_time:
            lines.append(f"BERT模型推理速度更快 ({(t5_time/bert_time):.2f}x)")
        else:
            lines.append(f"T5模型推理速度更快 ({(bert_time/t5_time):.2f}x)")
        
        lines.append("")
        lines.append("="*60)
        
        return "\n".join(lines)
