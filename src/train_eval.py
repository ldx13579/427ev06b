import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import get_linear_schedule_with_warmup

from .bert_model import MultiAspectSentimentModel
from .data_processing import DataProcessor


class Trainer:
    def __init__(self, config: Dict, pooling_strategy: str = 'mean'):
        self.config = config
        self.pooling_strategy = pooling_strategy
        
        self.model_name = config['model']['name']
        self.num_labels = config['model']['num_labels']
        self.hidden_size = config['model']['hidden_size']
        
        self.epochs = config['training']['epochs']
        self.learning_rate = config['training']['learning_rate']
        self.warmup_ratio = config['training']['warmup_ratio']
        self.weight_decay = config['training']['weight_decay']
        self.max_grad_norm = config['training']['max_grad_norm']
        self.seed = config['training']['seed']
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = MultiAspectSentimentModel(config, pooling_strategy)
        self.model.to(self.device)
        
        self.optimizer = None
        self.scheduler = None
        
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        
        self._set_seed()
    
    def _set_seed(self):
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
    
    def _get_optimizer_and_scheduler(self, num_training_steps: int):
        no_decay = ['bias', 'LayerNorm.weight']
        optimizer_grouped_parameters = [
            {
                'params': [p for n, p in self.model.named_parameters() if not any(nd in n for nd in no_decay)],
                'weight_decay': self.weight_decay
            },
            {
                'params': [p for n, p in self.model.named_parameters() if any(nd in n for nd in no_decay)],
                'weight_decay': 0.0
            }
        ]
        
        self.optimizer = optim.AdamW(optimizer_grouped_parameters, lr=self.learning_rate)
        
        num_warmup_steps = int(num_training_steps * self.warmup_ratio)
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )
    
    def train_epoch(self, train_loader: DataLoader, epoch: int) -> float:
        self.model.train()
        total_loss = 0
        num_batches = len(train_loader)
        
        progress_bar = tqdm(train_loader, desc=f"训练 Epoch {epoch+1}/{self.epochs}")
        
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            token_type_ids = batch['token_type_ids'].to(self.device)
            labels = batch['sentiments'].to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels
            )
            
            loss = outputs['loss']
            
            if loss is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self.scheduler.step()
                
                total_loss += loss.item()
                progress_bar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate(self, val_loader: DataLoader) -> Tuple[float, float, Dict]:
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []
        
        progress_bar = tqdm(val_loader, desc="验证")
        
        with torch.no_grad():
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
                logits = outputs['logits']
                
                if loss is not None:
                    total_loss += loss.item()
                
                predictions = torch.argmax(logits, dim=-1)
                
                batch_size = labels.size(0)
                for i in range(batch_size):
                    sample_labels = labels[i]
                    valid_mask = sample_labels != -100
                    valid_sample_labels = sample_labels[valid_mask]
                    
                    if len(valid_sample_labels) > 0:
                        sample_prediction = predictions[i]
                        for label in valid_sample_labels:
                            all_labels.append(label.item())
                            all_predictions.append(sample_prediction.item())
        
        avg_loss = total_loss / len(val_loader)
        
        if all_labels and all_predictions:
            accuracy = accuracy_score(all_labels, all_predictions)
            precision = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
            recall = recall_score(all_labels, all_predictions, average='weighted', zero_division=0)
            f1 = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
            
            metrics = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1
            }
        else:
            accuracy = 0.0
            metrics = {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
        
        return avg_loss, accuracy, metrics
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              save_dir: Optional[str] = None) -> Dict:
        num_training_steps = len(train_loader) * self.epochs
        self._get_optimizer_and_scheduler(num_training_steps)
        
        best_val_accuracy = 0.0
        best_model_state = None
        
        for epoch in range(self.epochs):
            train_loss = self.train_epoch(train_loader, epoch)
            val_loss, val_accuracy, metrics = self.validate(val_loader)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_accuracy)
            
            print(f"\nEpoch {epoch+1}/{self.epochs}")
            print(f"训练损失: {train_loss:.4f}")
            print(f"验证损失: {val_loss:.4f}")
            print(f"验证准确率: {val_accuracy:.4f}")
            print(f"验证指标: {metrics}")
            
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                best_model_state = self.model.state_dict().copy()
                
                if save_dir:
                    self.save_model(os.path.join(save_dir, 'best_model'))
        
        if best_model_state:
            self.model.load_state_dict(best_model_state)
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'best_val_accuracy': best_val_accuracy
        }
    
    def test(self, test_loader: DataLoader) -> Tuple[float, Dict, str]:
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []
        
        progress_bar = tqdm(test_loader, desc="测试")
        
        with torch.no_grad():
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
                logits = outputs['logits']
                
                if loss is not None:
                    total_loss += loss.item()
                
                predictions = torch.argmax(logits, dim=-1)
                
                batch_size = labels.size(0)
                for i in range(batch_size):
                    sample_labels = labels[i]
                    valid_mask = sample_labels != -100
                    valid_sample_labels = sample_labels[valid_mask]
                    
                    if len(valid_sample_labels) > 0:
                        sample_prediction = predictions[i]
                        for label in valid_sample_labels:
                            all_labels.append(label.item())
                            all_predictions.append(sample_prediction.item())
        
        avg_loss = total_loss / len(test_loader)
        
        if all_labels and all_predictions:
            accuracy = accuracy_score(all_labels, all_predictions)
            precision = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
            recall = recall_score(all_labels, all_predictions, average='weighted', zero_division=0)
            f1 = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
            
            target_names = ['负面', '中性', '正面']
            report = classification_report(all_labels, all_predictions, 
                                          target_names=target_names, zero_division=0)
            
            metrics = {
                'loss': avg_loss,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1
            }
        else:
            metrics = {'loss': avg_loss, 'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
            report = "无有效标签数据"
        
        return avg_loss, metrics, report
    
    def save_model(self, save_path: str):
        os.makedirs(save_path, exist_ok=True)
        self.model.save_model(save_path)
    
    def load_model(self, load_path: str):
        self.model = MultiAspectSentimentModel.load_model(
            load_path, 
            self.config, 
            self.pooling_strategy
        )
        self.model.to(self.device)
    
    def plot_training_history(self, save_path: Optional[str] = None):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        axes[0].plot(epochs, self.train_losses, 'b-o', label='训练损失')
        axes[0].plot(epochs, self.val_losses, 'r-o', label='验证损失')
        axes[0].set_title('训练和验证损失')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('损失')
        axes[0].legend()
        axes[0].grid(True)
        
        axes[1].plot(epochs, self.val_accuracies, 'g-o', label='验证准确率')
        axes[1].set_title('验证准确率')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('准确率')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"训练历史图已保存到: {save_path}")
        
        plt.close()


class PoolingComparison:
    def __init__(self, config: Dict):
        self.config = config
        self.strategies = config['pooling']['strategies']
        self.results = {}
        
    def run_comparison(self, train_loader: DataLoader, val_loader: DataLoader, 
                        test_loader: DataLoader, save_dir: str) -> Dict:
        from datetime import datetime
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_dir = os.path.join(save_dir, f"comparison_{timestamp}")
        os.makedirs(experiment_dir, exist_ok=True)
        
        for strategy in self.strategies:
            print(f"\n{'='*50}")
            print(f"开始训练 {strategy} 池化策略模型")
            print(f"{'='*50}")
            
            strategy_dir = os.path.join(experiment_dir, strategy)
            os.makedirs(strategy_dir, exist_ok=True)
            
            trainer = Trainer(self.config, pooling_strategy=strategy)
            
            training_history = trainer.train(
                train_loader=train_loader,
                val_loader=val_loader,
                save_dir=strategy_dir
            )
            
            test_loss, test_metrics, test_report = trainer.test(test_loader)
            
            print(f"\n{strategy} 池化策略测试结果:")
            print(test_report)
            
            plot_path = os.path.join(strategy_dir, 'training_history.png')
            trainer.plot_training_history(save_path=plot_path)
            
            self.results[strategy] = {
                'training_history': training_history,
                'test_metrics': test_metrics,
                'test_report': test_report
            }
            
            report_path = os.path.join(strategy_dir, 'test_report.txt')
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(f"池化策略: {strategy}\n")
                f.write("="*50 + "\n\n")
                f.write("训练历史:\n")
                for key, value in training_history.items():
                    f.write(f"{key}: {value}\n")
                f.write("\n" + "="*50 + "\n")
                f.write("测试指标:\n")
                for key, value in test_metrics.items():
                    f.write(f"{key}: {value:.4f}\n")
                f.write("\n" + "="*50 + "\n")
                f.write("分类报告:\n")
                f.write(test_report)
        
        self._save_comparison_report(experiment_dir)
        
        return self.results
    
    def _save_comparison_report(self, experiment_dir: str):
        report_path = os.path.join(experiment_dir, 'comparison_report.txt')
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("池化策略对比实验报告\n")
            f.write("="*60 + "\n\n")
            
            f.write("各策略测试指标对比:\n")
            f.write("-"*60 + "\n")
            
            metrics_list = ['accuracy', 'precision', 'recall', 'f1']
            header = f"{'策略':<15}"
            for metric in metrics_list:
                header += f"{metric:<12}"
            f.write(header + "\n")
            f.write("-"*60 + "\n")
            
            for strategy, result in self.results.items():
                metrics = result['test_metrics']
                row = f"{strategy:<15}"
                for metric in metrics_list:
                    row += f"{metrics.get(metric, 0):.4f}      "
                f.write(row + "\n")
            
            f.write("\n" + "="*60 + "\n")
            f.write("最佳策略排名 (按准确率):\n")
            f.write("-"*60 + "\n")
            
            sorted_strategies = sorted(
                self.results.items(),
                key=lambda x: x[1]['test_metrics'].get('accuracy', 0),
                reverse=True
            )
            
            for i, (strategy, result) in enumerate(sorted_strategies, 1):
                accuracy = result['test_metrics'].get('accuracy', 0)
                f.write(f"{i}. {strategy}: 准确率 = {accuracy:.4f}\n")
            
            f.write("\n" + "="*60 + "\n")
            for strategy, result in self.results.items():
                f.write(f"\n\n{strategy} 详细报告:\n")
                f.write("-"*60 + "\n")
                f.write(result['test_report'])
        
        print(f"\n对比报告已保存到: {report_path}")
    
    def plot_comparison(self, experiment_dir: str):
        if not self.results:
            print("没有可绘制的结果数据")
            return
        
        metrics = ['accuracy', 'precision', 'recall', 'f1']
        strategies = list(self.results.keys())
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        
        for idx, metric in enumerate(metrics):
            values = [self.results[s]['test_metrics'].get(metric, 0) for s in strategies]
            
            bars = axes[idx].bar(strategies, values, color=colors[:len(strategies)])
            axes[idx].set_title(f'{metric} 对比', fontsize=14)
            axes[idx].set_ylabel(metric, fontsize=12)
            axes[idx].set_xlabel('池化策略', fontsize=12)
            axes[idx].set_ylim(0, max(values) * 1.2 if max(values) > 0 else 1)
            
            for bar in bars:
                height = bar.get_height()
                axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                              f'{height:.4f}',
                              ha='center', va='bottom')
        
        plt.tight_layout()
        
        plot_path = os.path.join(experiment_dir, 'pooling_comparison.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"对比图已保存到: {plot_path}")
        
        plt.close()
