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
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .knowledge_graph import KnowledgeGraph


class AspectSentimentDataset(Dataset):
    def __init__(self, texts: List[str], aspect_sentiments: List[Dict], 
                 tokenizer: T5Tokenizer, max_length: int = 128,
                 max_target_length: int = 64):
        self.texts = texts
        self.aspect_sentiments = aspect_sentiments
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_target_length = max_target_length
    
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
    
    def __init__(self, model_name: str = 't5-small', 
                 knowledge_graph: Optional[KnowledgeGraph] = None,
                 device: Optional[str] = None):
        super().__init__()
        
        self.model_name = model_name
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        
        self.config = T5Config.from_pretrained(model_name)
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        
        self.knowledge_graph = knowledge_graph if knowledge_graph else KnowledgeGraph()
        
        self.to(self.device)
        
        self._initialize_knowledge_encoder()
    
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
                           max_length: int = 128) -> Dict[str, Any]:
        self.eval()
        
        if candidate_aspects is None:
            candidate_aspects = [
                '屏幕', '拍照', '电池', '性能', '价格', '外观', '手感',
                '服务', '环境', '菜品', '房间', '面料', '款式', ''
            ]
        
        results = {
            'text': text,
            'aspects': [],
            'sentiments': [],
            'sentiment_labels': [],
            'candidate_scores': {}
        }
        
        sentiment_candidates = ['正面', '中性', '负面']
        
        for aspect in candidate_aspects:
            if not aspect:
                continue
            
            max_score = -float('inf')
            best_sentiment = '中性'
            best_sentiment_id = 1
            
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
                
                if score > max_score:
                    max_score = score
                    best_sentiment = sentiment
                    best_sentiment_id = self.SENTIMENT_MAP[sentiment]
            
            results['candidate_scores'][aspect] = {
                'score': max_score,
                'sentiment': best_sentiment,
                'sentiment_id': best_sentiment_id
            }
            
            if max_score > -0.5:
                results['aspects'].append(aspect)
                results['sentiments'].append(best_sentiment_id)
                results['sentiment_labels'].append(best_sentiment)
        
        return results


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
