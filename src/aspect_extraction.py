import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional
from transformers import BertModel, BertTokenizer, BertForTokenClassification
import re


class AspectExtractor:
    def __init__(self, config: Dict):
        self.config = config
        self.model_name = config['model']['name']
        self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
        
        self.aspect_keywords = self._build_aspect_keywords()
        
        self.use_bert_extractor = False
        try:
            self.bert_extractor = BertAspectExtractor(config)
            self.use_bert_extractor = True
        except:
            pass
    
    def _build_aspect_keywords(self) -> Dict[str, List[str]]:
        aspect_keywords = {
            '屏幕': ['屏幕', '显示屏', '屏幕显示', '屏幕素质', '分辨率'],
            '拍照': ['拍照', '相机', '摄像头', '拍照效果', '摄影', '拍照功能'],
            '电池': ['电池', '续航', '电量', '充电', '电池续航'],
            '性能': ['性能', '处理器', 'CPU', '运行速度', '流畅度', '卡顿'],
            '价格': ['价格', '价钱', '性价比', '便宜', '贵', '价位'],
            '外观': ['外观', '颜值', '设计', '好看', '漂亮', '外观设计'],
            '手感': ['手感', '握持', '重量', '轻薄', '厚重'],
            '散热': ['散热', '发热', '温度', '发烫'],
            '系统': ['系统', 'UI', '操作系统', '系统流畅'],
            '音质': ['音质', '声音', '扬声器', '音效'],
            '环境': ['环境', '氛围', '装修', '环境干净', '卫生'],
            '服务': ['服务', '服务态度', '服务员', '服务质量'],
            '菜品': ['菜品', '味道', '口味', '菜', '食物', '味道好'],
            '房间': ['房间', '客房', '住宿', '房间干净', '房间大小'],
            '床': ['床', '床铺', '床垫', '床舒服'],
            '隔音': ['隔音', '噪音', '安静', '隔音效果'],
            '面料': ['面料', '材质', '布料', '面料柔软'],
            '款式': ['款式', '样式', '设计', '款式好看'],
            '穿着': ['穿着', '上身', '穿着效果', '穿着舒服'],
        }
        
        return aspect_keywords
    
    def extract_aspects_rule_based(self, text: str) -> List[str]:
        extracted_aspects = set()
        
        for aspect, keywords in self.aspect_keywords.items():
            for keyword in keywords:
                if keyword in text:
                    extracted_aspects.add(aspect)
                    break
        
        return list(extracted_aspects)
    
    def extract_aspects_bert(self, text: str) -> List[str]:
        if not self.use_bert_extractor:
            return self.extract_aspects_rule_based(text)
        
        return self.bert_extractor.extract_aspects(text)
    
    def extract_aspects(self, text: str, method: str = 'rule') -> List[str]:
        if method == 'bert' and self.use_bert_extractor:
            return self.extract_aspects_bert(text)
        else:
            return self.extract_aspects_rule_based(text)
    
    def extract_aspects_from_batch(self, texts: List[str], method: str = 'rule') -> List[List[str]]:
        return [self.extract_aspects(text, method) for text in texts]
    
    def get_aspect_sentiment_mapping(self, text: str, aspects: List[str]) -> Dict[str, int]:
        sentiment_words = {
            'positive': ['好', '棒', '不错', '优秀', '出色', '完美', '满意', '喜欢',
                        '清晰', '流畅', '强劲', '舒服', '干净', '安静', '柔软', '实惠'],
            'negative': ['差', '不好', '糟糕', '失望', '差', '劣质', '不满意', '讨厌',
                        '模糊', '卡顿', '慢', '不舒服', '脏', '吵', '硬', '贵'],
            'neutral': ['一般', '普通', '还行', '可以', '中等', '一般般']
        }
        
        aspect_sentiment = {}
        
        for aspect in aspects:
            aspect_pos = text.find(aspect)
            if aspect_pos == -1:
                aspect_sentiment[aspect] = 1
                continue
            
            window_size = 20
            start = max(0, aspect_pos - window_size)
            end = min(len(text), aspect_pos + len(aspect) + window_size)
            context = text[start:end]
            
            sentiment_score = 0
            for word in sentiment_words['positive']:
                if word in context:
                    sentiment_score += 1
            for word in sentiment_words['negative']:
                if word in context:
                    sentiment_score -= 1
            
            if sentiment_score > 0:
                aspect_sentiment[aspect] = 2
            elif sentiment_score < 0:
                aspect_sentiment[aspect] = 0
            else:
                aspect_sentiment[aspect] = 1
        
        return aspect_sentiment


class BertAspectExtractor(nn.Module):
    def __init__(self, config: Dict):
        super(BertAspectExtractor, self).__init__()
        
        self.config = config
        self.model_name = config['model']['name']
        self.tokenizer = BertTokenizer.from_pretrained(self.model_name)
        
        from transformers import AutoConfig
        bert_config = AutoConfig.from_pretrained(self.model_name)
        bert_config.num_labels = 3
        
        self.bert = BertForTokenClassification.from_pretrained(
            self.model_name,
            config=bert_config
        )
        
        self.label_map = {'O': 0, 'B-ASPECT': 1, 'I-ASPECT': 2}
        self.id2label = {v: k for k, v in self.label_map.items()}
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                labels: Optional[torch.Tensor] = None) -> Dict:
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        return outputs
    
    def predict_tags(self, text: str) -> List[Tuple[str, str]]:
        encoding = self.tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            max_length=128
        )
        
        with torch.no_grad():
            outputs = self.bert(
                input_ids=encoding['input_ids'],
                attention_mask=encoding['attention_mask']
            )
        
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)[0].tolist()
        
        tokens = self.tokenizer.convert_ids_to_tokens(encoding['input_ids'][0])
        
        token_tags = []
        for token, pred_id in zip(tokens, predictions):
            if token in ['<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>', '[SEP]', '[PAD]']:
                continue
            tag = self.id2label.get(pred_id, 'O')
            token_tags.append((token, tag))
        
        return token_tags
    
    def extract_aspects(self, text: str) -> List[str]:
        token_tags = self.predict_tags(text)
        
        aspects = []
        current_aspect = []
        
        for token, tag in token_tags:
            if tag == 'B-ASPECT':
                if current_aspect:
                    aspects.append(''.join(current_aspect))
                    current_aspect = []
                current_aspect.append(token)
            elif tag == 'I-ASPECT':
                current_aspect.append(token)
            else:
                if current_aspect:
                    aspects.append(''.join(current_aspect))
                    current_aspect = []
        
        if current_aspect:
            aspects.append(''.join(current_aspect))
        
        return aspects
    
    def train_model(self, train_data: List[Tuple[str, List[str]]], epochs: int = 3):
        from torch.optim import AdamW
        from tqdm import tqdm
        
        optimizer = AdamW(self.parameters(), lr=2e-5)
        
        for epoch in range(epochs):
            self.train()
            total_loss = 0
            
            for text, aspect_terms in tqdm(train_data, desc=f"Epoch {epoch+1}"):
                tokens = self.tokenizer.tokenize(text)
                labels = self._align_labels(tokens, aspect_terms)
                
                encoding = self.tokenizer(
                    text,
                    return_tensors='pt',
                    truncation=True,
                    max_length=128
                )
                
                label_tensor = torch.tensor([labels], dtype=torch.long)
                
                outputs = self.forward(
                    input_ids=encoding['input_ids'],
                    attention_mask=encoding['attention_mask'],
                    labels=label_tensor
                )
                
                loss = outputs.loss
                total_loss += loss.item()
                
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
            
            print(f"Epoch {epoch+1}, Average Loss: {total_loss/len(train_data):.4f}")
    
    def _align_labels(self, tokens: List[str], aspect_terms: List[str]) -> List[int]:
        labels = [self.label_map['O']] * len(tokens)
        
        for aspect in aspect_terms:
            aspect_tokens = self.tokenizer.tokenize(aspect)
            aspect_len = len(aspect_tokens)
            
            for i in range(len(tokens) - aspect_len + 1):
                if tokens[i:i+aspect_len] == aspect_tokens:
                    labels[i] = self.label_map['B-ASPECT']
                    for j in range(1, aspect_len):
                        labels[i+j] = self.label_map['I-ASPECT']
                    break
        
        return labels
