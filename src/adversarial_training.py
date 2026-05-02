import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from .sentiment_knowledge_base import SentimentKnowledgeBase, AdversarialSampleGenerator, DataAugmentor


class FGM:
    def __init__(self, model: nn.Module, epsilon: float = 1.0):
        self.model = model
        self.epsilon = epsilon
        self.backup = {}
    
    def attack(self, emb_name: str = 'word_embeddings'):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and not torch.isnan(norm):
                    r_at = self.epsilon * param.grad / norm
                    param.data.add_(r_at)
    
    def restore(self, emb_name: str = 'word_embeddings'):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


class PGD:
    def __init__(self, model: nn.Module, epsilon: float = 1.0, alpha: float = 0.3, 
                 steps: int = 3):
        self.model = model
        self.epsilon = epsilon
        self.alpha = alpha
        self.steps = steps
        self.emb_backup = {}
        self.grad_backup = {}
    
    def attack(self, emb_name: str = 'word_embeddings', is_first_attack: bool = False):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                if is_first_attack:
                    self.emb_backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and not torch.isnan(norm):
                    r_at = self.alpha * param.grad / norm
                    param.data.add_(r_at)
                    param.data = self._project(name, param.data, self.epsilon)
    
    def _project(self, param_name: str, param_data: torch.Tensor, 
                  epsilon: float) -> torch.Tensor:
        r = param_data - self.emb_backup[param_name]
        if torch.norm(r) > epsilon:
            r = epsilon * r / torch.norm(r)
        return self.emb_backup[param_name] + r
    
    def backup_grad(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.grad_backup[name] = param.grad.clone()
    
    def restore_grad(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.grad = self.grad_backup[name]
    
    def restore(self, emb_name: str = 'word_embeddings'):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                assert name in self.emb_backup
                param.data = self.emb_backup[name]
        self.emb_backup = {}


class AdversarialTrainer:
    def __init__(self, model: nn.Module, config: Dict, 
                 knowledge_base: Optional[SentimentKnowledgeBase] = None):
        self.model = model
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        if knowledge_base is None:
            self.kb = SentimentKnowledgeBase()
        else:
            self.kb = knowledge_base
        
        self.adversarial_generator = AdversarialSampleGenerator(self.kb)
        self.data_augmentor = DataAugmentor(self.kb)
        
        self.training_history = {
            'clean_loss': [],
            'adversarial_loss': [],
            'clean_accuracy': [],
            'adversarial_accuracy': []
        }
    
    def train_with_fgm(self, train_loader: DataLoader, val_loader: DataLoader,
                        epochs: int = 3, epsilon: float = 1.0) -> Dict:
        from transformers import AdamW, get_linear_schedule_with_warmup
        
        optimizer = AdamW(self.model.parameters(), 
                          lr=self.config['training']['learning_rate'])
        
        num_training_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(num_training_steps * 0.1),
            num_training_steps=num_training_steps
        )
        
        fgm = FGM(self.model, epsilon=epsilon)
        
        best_val_accuracy = 0.0
        
        for epoch in range(epochs):
            self.model.train()
            total_clean_loss = 0
            total_adv_loss = 0
            num_batches = len(train_loader)
            
            progress_bar = tqdm(train_loader, desc=f"FGM训练 Epoch {epoch+1}/{epochs}")
            
            for batch in progress_bar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                token_type_ids = batch['token_type_ids'].to(self.device)
                labels = batch['sentiments'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    labels=labels
                )
                
                loss = outputs['loss']
                total_clean_loss += loss.item()
                
                loss.backward()
                
                fgm.attack()
                
                outputs_adv = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    labels=labels
                )
                
                loss_adv = outputs_adv['loss']
                total_adv_loss += loss_adv.item()
                
                loss_adv.backward()
                
                fgm.restore()
                
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 
                                               self.config['training']['max_grad_norm'])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                progress_bar.set_postfix({
                    'clean_loss': loss.item(),
                    'adv_loss': loss_adv.item()
                })
            
            avg_clean_loss = total_clean_loss / num_batches
            avg_adv_loss = total_adv_loss / num_batches
            
            clean_metrics, adv_metrics = self._evaluate_robustness(val_loader)
            
            self.training_history['clean_loss'].append(avg_clean_loss)
            self.training_history['adversarial_loss'].append(avg_adv_loss)
            self.training_history['clean_accuracy'].append(clean_metrics['accuracy'])
            self.training_history['adversarial_accuracy'].append(adv_metrics['accuracy'])
            
            print(f"\nEpoch {epoch+1}/{epochs}")
            print(f"清洁样本 - 损失: {avg_clean_loss:.4f}, 准确率: {clean_metrics['accuracy']:.4f}")
            print(f"对抗样本 - 损失: {avg_adv_loss:.4f}, 准确率: {adv_metrics['accuracy']:.4f}")
            
            if clean_metrics['accuracy'] > best_val_accuracy:
                best_val_accuracy = clean_metrics['accuracy']
        
        return {
            'training_history': self.training_history,
            'best_val_accuracy': best_val_accuracy
        }
    
    def train_with_pgd(self, train_loader: DataLoader, val_loader: DataLoader,
                        epochs: int = 3, epsilon: float = 1.0, 
                        alpha: float = 0.3, steps: int = 3) -> Dict:
        from transformers import AdamW, get_linear_schedule_with_warmup
        
        optimizer = AdamW(self.model.parameters(), 
                          lr=self.config['training']['learning_rate'])
        
        num_training_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(num_training_steps * 0.1),
            num_training_steps=num_training_steps
        )
        
        pgd = PGD(self.model, epsilon=epsilon, alpha=alpha, steps=steps)
        
        best_val_accuracy = 0.0
        K = steps
        
        for epoch in range(epochs):
            self.model.train()
            total_clean_loss = 0
            total_adv_loss = 0
            num_batches = len(train_loader)
            
            progress_bar = tqdm(train_loader, desc=f"PGD训练 Epoch {epoch+1}/{epochs}")
            
            for batch in progress_bar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                token_type_ids = batch['token_type_ids'].to(self.device)
                labels = batch['sentiments'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    labels=labels
                )
                
                loss = outputs['loss']
                total_clean_loss += loss.item()
                
                loss.backward()
                pgd.backup_grad()
                
                for t in range(K):
                    pgd.attack(is_first_attack=(t == 0))
                    
                    if t != K - 1:
                        self.model.zero_grad()
                    else:
                        pgd.restore_grad()
                    
                    outputs_adv = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        token_type_ids=token_type_ids,
                        labels=labels
                    )
                    
                    loss_adv = outputs_adv['loss']
                    loss_adv.backward()
                
                total_adv_loss += loss_adv.item()
                
                pgd.restore()
                
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 
                                               self.config['training']['max_grad_norm'])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                progress_bar.set_postfix({
                    'clean_loss': loss.item(),
                    'adv_loss': loss_adv.item()
                })
            
            avg_clean_loss = total_clean_loss / num_batches
            avg_adv_loss = total_adv_loss / num_batches
            
            clean_metrics, adv_metrics = self._evaluate_robustness(val_loader)
            
            self.training_history['clean_loss'].append(avg_clean_loss)
            self.training_history['adversarial_loss'].append(avg_adv_loss)
            self.training_history['clean_accuracy'].append(clean_metrics['accuracy'])
            self.training_history['adversarial_accuracy'].append(adv_metrics['accuracy'])
            
            print(f"\nEpoch {epoch+1}/{epochs}")
            print(f"清洁样本 - 损失: {avg_clean_loss:.4f}, 准确率: {clean_metrics['accuracy']:.4f}")
            print(f"对抗样本 - 损失: {avg_adv_loss:.4f}, 准确率: {adv_metrics['accuracy']:.4f}")
            
            if clean_metrics['accuracy'] > best_val_accuracy:
                best_val_accuracy = clean_metrics['accuracy']
        
        return {
            'training_history': self.training_history,
            'best_val_accuracy': best_val_accuracy
        }
    
    def _evaluate_robustness(self, data_loader: DataLoader) -> Tuple[Dict, Dict]:
        self.model.eval()
        
        clean_preds = []
        clean_labels = []
        adv_preds = []
        adv_labels = []
        
        fgm = FGM(self.model, epsilon=1.0)
        
        for batch in data_loader:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            token_type_ids = batch['token_type_ids'].to(self.device)
            labels = batch['sentiments'].to(self.device)
            
            self.model.train()
            self.model.zero_grad()
            
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels
            )
            
            loss = outputs['loss']
            if loss is not None:
                loss.backward()
            
            fgm.attack()
            
            self.model.eval()
            
            with torch.no_grad():
                outputs_clean = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids
                )
                
                if 'sentiment_logits' in outputs_clean:
                    logits_clean = outputs_clean['sentiment_logits']
                else:
                    logits_clean = outputs_clean['logits']
                
                predictions_clean = torch.argmax(logits_clean, dim=-1)
                
                outputs_adv = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids
                )
                
                if 'sentiment_logits' in outputs_adv:
                    logits_adv = outputs_adv['sentiment_logits']
                else:
                    logits_adv = outputs_adv['logits']
                
                predictions_adv = torch.argmax(logits_adv, dim=-1)
                
                batch_size = labels.size(0)
                for i in range(batch_size):
                    sample_labels = labels[i]
                    valid_mask = sample_labels != -100
                    valid_sample_labels = sample_labels[valid_mask]
                    
                    if len(valid_sample_labels) > 0:
                        sample_pred_clean = predictions_clean[i]
                        sample_pred_adv = predictions_adv[i]
                        
                        for label in valid_sample_labels:
                            clean_labels.append(label.item())
                            clean_preds.append(sample_pred_clean.item())
                            adv_labels.append(label.item())
                            adv_preds.append(sample_pred_adv.item())
            
            fgm.restore()
        
        def calculate_metrics(labels_list, preds_list):
            if not labels_list:
                return {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
            
            return {
                'accuracy': accuracy_score(labels_list, preds_list),
                'precision': precision_score(labels_list, preds_list, average='weighted', zero_division=0),
                'recall': recall_score(labels_list, preds_list, average='weighted', zero_division=0),
                'f1': f1_score(labels_list, preds_list, average='weighted', zero_division=0)
            }
        
        clean_metrics = calculate_metrics(clean_labels, clean_preds)
        adv_metrics = calculate_metrics(adv_labels, adv_preds)
        
        return clean_metrics, adv_metrics


class MaskingStrategyComparator:
    MASK_STRATEGIES = ['aspect_only', 'sentiment_only', 'both', 'random', 'none']
    
    def __init__(self, model: nn.Module, config: Dict, tokenizer,
                 knowledge_base: Optional[SentimentKnowledgeBase] = None):
        self.model = model
        self.config = config
        self.tokenizer = tokenizer
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        if knowledge_base is None:
            self.kb = SentimentKnowledgeBase()
        else:
            self.kb = knowledge_base
        
        self.adversarial_generator = AdversarialSampleGenerator(self.kb)
        self.results = {}
    
    def evaluate_with_masking(self, texts: List[str], aspects_list: List[List[str]],
                               sentiments_list: List[List[int]]) -> Dict:
        print("\n开始不同掩码策略的对比实验...")
        
        for strategy in self.MASK_STRATEGIES:
            print(f"\n评估掩码策略: {strategy}")
            
            all_predictions = []
            all_labels = []
            total_samples = 0
            
            for i, text in enumerate(texts):
                aspects = aspects_list[i]
                sentiments = sentiments_list[i]
                
                if not aspects:
                    continue
                
                if strategy == 'none':
                    processed_text = text
                else:
                    processed_text, info = self.adversarial_generator.mask_text(text, strategy)
                
                for aspect_idx, (aspect, sentiment) in enumerate(zip(aspects, sentiments)):
                    input_text = f"<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]> {processed_text} [SEP] {aspect} [SEP]"
                    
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
                    
                    self.model.eval()
                    with torch.no_grad():
                        outputs = self.model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            token_type_ids=token_type_ids
                        )
                        
                        if 'sentiment_logits' in outputs:
                            logits = outputs['sentiment_logits']
                        else:
                            logits = outputs['logits']
                        
                        prediction = torch.argmax(logits, dim=-1).cpu().numpy()[0]
                    
                    all_predictions.append(prediction)
                    all_labels.append(sentiment)
                    total_samples += 1
            
            if all_labels:
                accuracy = accuracy_score(all_labels, all_predictions)
                precision = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
                recall = recall_score(all_labels, all_predictions, average='weighted', zero_division=0)
                f1 = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
            else:
                accuracy = 0.0
                precision = 0.0
                recall = 0.0
                f1 = 0.0
            
            self.results[strategy] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'num_samples': total_samples,
                'predictions': all_predictions,
                'labels': all_labels
            }
            
            print(f"准确率: {accuracy:.4f}, 精确率: {precision:.4f}, 召回率: {recall:.4f}, F1: {f1:.4f}, 样本数: {total_samples}")
        
        return self.results
    
    def evaluate_robustness(self, texts: List[str], aspects_list: List[List[str]],
                             sentiments_list: List[List[int]],
                             num_perturbations: int = 3) -> Dict:
        print("\n开始鲁棒性评估...")
        
        robustness_results = {
            'original': {},
            'flipped': {},
            'counterfactual': {},
            'masked': {}
        }
        
        original_results = self._evaluate_single_set(texts, aspects_list, sentiments_list)
        robustness_results['original'] = original_results
        
        flipped_texts = []
        flipped_aspects = []
        flipped_sentiments = []
        
        for i, text in enumerate(texts):
            flipped_text, info = self.adversarial_generator.flip_sentiment(text)
            if info['flipped']:
                flipped_texts.append(flipped_text)
                flipped_aspects.append(aspects_list[i])
                new_sentiments = [2 - s if s in [0, 2] else s for s in sentiments_list[i]]
                flipped_sentiments.append(new_sentiments)
        
        if flipped_texts:
            flipped_results = self._evaluate_single_set(flipped_texts, flipped_aspects, flipped_sentiments)
            robustness_results['flipped'] = flipped_results
        
        counterfactual_texts = []
        counterfactual_aspects = []
        counterfactual_sentiments = []
        
        for i, text in enumerate(texts):
            if aspects_list[i]:
                target_aspect = aspects_list[i][0]
                original_sent = sentiments_list[i][0]
                target_sent = 2 - original_sent if original_sent in [0, 2] else original_sent
                
                cf_text, info = self.adversarial_generator.generate_counterfactual(
                    text, target_aspect, target_sent
                )
                
                if info['generated']:
                    counterfactual_texts.append(cf_text)
                    counterfactual_aspects.append(aspects_list[i])
                    new_sents = sentiments_list[i].copy()
                    new_sents[0] = target_sent
                    counterfactual_sentiments.append(new_sents)
        
        if counterfactual_texts:
            cf_results = self._evaluate_single_set(counterfactual_texts, counterfactual_aspects, counterfactual_sentiments)
            robustness_results['counterfactual'] = cf_results
        
        masked_texts = []
        masked_aspects = []
        masked_sentiments = []
        
        for i, text in enumerate(texts):
            masked_text, info = self.adversarial_generator.mask_text(text, 'both')
            if info['masked']:
                masked_texts.append(masked_text)
                masked_aspects.append(aspects_list[i])
                masked_sentiments.append(sentiments_list[i])
        
        if masked_texts:
            masked_results = self._evaluate_single_set(masked_texts, masked_aspects, masked_sentiments)
            robustness_results['masked'] = masked_results
        
        robustness_results['summary'] = {
            'original_accuracy': original_results.get('accuracy', 0),
            'flipped_accuracy': robustness_results['flipped'].get('accuracy', 0),
            'counterfactual_accuracy': robustness_results['counterfactual'].get('accuracy', 0),
            'masked_accuracy': robustness_results['masked'].get('accuracy', 0),
            'robustness_score': self._calculate_robustness_score(
                original_results.get('accuracy', 0),
                robustness_results['flipped'].get('accuracy', 0),
                robustness_results['counterfactual'].get('accuracy', 0),
                robustness_results['masked'].get('accuracy', 0)
            )
        }
        
        return robustness_results
    
    def _evaluate_single_set(self, texts: List[str], aspects_list: List[List[str]],
                              sentiments_list: List[List[int]]) -> Dict:
        if not texts:
            return {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'num_samples': 0}
        
        self.model.eval()
        all_predictions = []
        all_labels = []
        total_samples = 0
        
        for i, (text, aspects, sentiments) in enumerate(zip(texts, aspects_list, sentiments_list)):
            if not aspects:
                continue
            
            for aspect, sentiment in zip(aspects, sentiments):
                input_text = f"<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]> {text} [SEP] {aspect} [SEP]"
                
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
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        token_type_ids=token_type_ids
                    )
                    
                    if 'sentiment_logits' in outputs:
                        logits = outputs['sentiment_logits']
                    else:
                        logits = outputs['logits']
                    
                    prediction = torch.argmax(logits, dim=-1).cpu().numpy()[0]
                
                all_predictions.append(prediction)
                all_labels.append(sentiment)
                total_samples += 1
        
        if all_labels:
            accuracy = accuracy_score(all_labels, all_predictions)
            precision = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
            recall = recall_score(all_labels, all_predictions, average='weighted', zero_division=0)
            f1 = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
        else:
            accuracy = 0.0
            precision = 0.0
            recall = 0.0
            f1 = 0.0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'num_samples': total_samples,
            'predictions': all_predictions,
            'labels': all_labels
        }
    
    def _calculate_robustness_score(self, original_acc: float, flipped_acc: float,
                                     cf_acc: float, masked_acc: float) -> float:
        if original_acc == 0:
            return 0.0
        
        robustness_score = (
            0.3 * (flipped_acc / max(original_acc, 1e-6)) +
            0.4 * (cf_acc / max(original_acc, 1e-6)) +
            0.3 * (masked_acc / max(original_acc, 1e-6))
        )
        
        return min(robustness_score, 1.0)
    
    def get_comparison_report(self) -> str:
        report = ["="*60, "掩码策略对比实验报告", "="*60, ""]
        
        report.append("不同掩码策略的F1值对比:")
        report.append("-"*60)
        header = f"{'策略':<15}{'准确率':<12}{'F1分数':<12}{'样本数':<10}"
        report.append(header)
        report.append("-"*60)
        
        for strategy, result in self.results.items():
            row = (f"{strategy:<15}"
                  f"{result.get('accuracy', 0):.4f}      "
                  f"{result.get('f1', 0):.4f}      "
                  f"{result.get('num_samples', 0)}")
            report.append(row)
        
        if self.results:
            best_strategy = max(self.results.items(), key=lambda x: x[1].get('f1', 0))
            report.append(f"\n最佳策略 (按F1分数): {best_strategy[0]}")
            report.append(f"F1分数: {best_strategy[1].get('f1', 0):.4f}")
        
        report.append("\n" + "="*60)
        
        return "\n".join(report)
