import os
import re
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer


class ReviewDataset(Dataset):
    def __init__(self, texts: List[str], aspects: List[List[str]], 
                 sentiments: List[List[int]], tokenizer: BertTokenizer, 
                 max_length: int = 128):
        self.texts = texts
        self.aspects = aspects
        self.sentiments = sentiments
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        aspects = self.aspects[idx]
        sentiments = self.sentiments[idx]
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)
        token_type_ids = encoding['token_type_ids'].squeeze(0)
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'token_type_ids': token_type_ids,
            'text': text,
            'aspects': aspects,
            'sentiments': torch.tensor(sentiments, dtype=torch.long)
        }


class DataProcessor:
    def __init__(self, config: Dict):
        self.config = config
        self.tokenizer = BertTokenizer.from_pretrained(config['model']['name'])
        self.max_length = config['data']['max_length']
        self.batch_size = config['data']['batch_size']
        
    def load_data(self, file_path: str) -> pd.DataFrame:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"数据文件不存在: {file_path}")
        
        ext = os.path.splitext(file_path)[1].lower()
        if ext == '.csv':
            df = pd.read_csv(file_path)
        elif ext in ['.xlsx', '.xls']:
            df = pd.read_excel(file_path)
        elif ext == '.json':
            df = pd.read_json(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")
        
        return df
    
    def preprocess_text(self, text: str) -> str:
        text = str(text).lower()
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s\u4e00-\u9fff]', '', text)
        return text.strip()
    
    def process_dataframe(self, df: pd.DataFrame) -> Tuple[List[str], List[List[str]], List[List[int]]]:
        texts = []
        aspects_list = []
        sentiments_list = []
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc="处理数据"):
            text = self.preprocess_text(row.get('text', row.get('review', '')))
            texts.append(text)
            
            if 'aspects' in row:
                aspects = row['aspects']
                if isinstance(aspects, str):
                    aspects = eval(aspects)
                aspects_list.append(aspects)
            else:
                aspects_list.append([])
            
            if 'sentiments' in row:
                sentiments = row['sentiments']
                if isinstance(sentiments, str):
                    sentiments = eval(sentiments)
                sentiments_list.append(sentiments)
            elif 'sentiment' in row:
                sentiment = row['sentiment']
                if isinstance(sentiment, str):
                    sentiment = int(sentiment)
                sentiments_list.append([sentiment])
            else:
                sentiments_list.append([])
        
        return texts, aspects_list, sentiments_list
    
    def create_dataset(self, texts: List[str], aspects: List[List[str]], 
                        sentiments: List[List[int]]) -> ReviewDataset:
        return ReviewDataset(
            texts=texts,
            aspects=aspects,
            sentiments=sentiments,
            tokenizer=self.tokenizer,
            max_length=self.max_length
        )
    
    def create_dataloader(self, dataset: ReviewDataset, shuffle: bool = True) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            collate_fn=self.collate_fn
        )
    
    def collate_fn(self, batch):
        input_ids = torch.stack([item['input_ids'] for item in batch])
        attention_mask = torch.stack([item['attention_mask'] for item in batch])
        token_type_ids = torch.stack([item['token_type_ids'] for item in batch])
        
        texts = [item['text'] for item in batch]
        aspects = [item['aspects'] for item in batch]
        
        max_sentiment_len = max(len(item['sentiments']) for item in batch)
        padded_sentiments = []
        for item in batch:
            sentiments = item['sentiments'].tolist()
            while len(sentiments) < max_sentiment_len:
                sentiments.append(-100)
            padded_sentiments.append(torch.tensor(sentiments, dtype=torch.long))
        
        sentiments = torch.stack(padded_sentiments)
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'token_type_ids': token_type_ids,
            'texts': texts,
            'aspects': aspects,
            'sentiments': sentiments
        }
    
    def split_data(self, df: pd.DataFrame, test_size: float = 0.2, 
                   val_size: float = 0.1, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train_val, test = train_test_split(df, test_size=test_size, random_state=random_state)
        train, val = train_test_split(train_val, test_size=val_size/(1-test_size), 
                                        random_state=random_state)
        return train, val, test
    
    def prepare_data(self, train_path: Optional[str] = None, 
                     val_path: Optional[str] = None, 
                     test_path: Optional[str] = None) -> Tuple[DataLoader, DataLoader, DataLoader]:
        if train_path and os.path.exists(train_path):
            train_df = self.load_data(train_path)
        else:
            raise FileNotFoundError(f"训练数据文件不存在: {train_path}")
        
        if val_path and os.path.exists(val_path):
            val_df = self.load_data(val_path)
        else:
            train_df, val_df, _ = self.split_data(train_df, test_size=0.1, val_size=0.1)
        
        if test_path and os.path.exists(test_path):
            test_df = self.load_data(test_path)
        else:
            _, _, test_df = self.split_data(train_df, test_size=0.2, val_size=0.1)
        
        train_texts, train_aspects, train_sentiments = self.process_dataframe(train_df)
        val_texts, val_aspects, val_sentiments = self.process_dataframe(val_df)
        test_texts, test_aspects, test_sentiments = self.process_dataframe(test_df)
        
        train_dataset = self.create_dataset(train_texts, train_aspects, train_sentiments)
        val_dataset = self.create_dataset(val_texts, val_aspects, val_sentiments)
        test_dataset = self.create_dataset(test_texts, test_aspects, test_sentiments)
        
        train_loader = self.create_dataloader(train_dataset, shuffle=True)
        val_loader = self.create_dataloader(val_dataset, shuffle=False)
        test_loader = self.create_dataloader(test_dataset, shuffle=False)
        
        return train_loader, val_loader, test_loader
    
    def prepare_sample_data(self, num_samples: int = 100) -> Tuple[DataLoader, DataLoader, DataLoader]:
        sample_texts = [
            "这款手机的屏幕很清晰，拍照效果也不错，就是电池续航有点差。",
            "餐厅的环境很好，服务态度也很棒，不过菜品味道一般。",
            "这个笔记本电脑的性能很强劲，散热也不错，价格有点贵。",
            "酒店的房间很干净，床也很舒服，就是隔音效果不太好。",
            "这款衣服的面料很柔软，穿着也很舒适，就是款式有点旧。",
        ]
        
        sample_aspects = [
            ["屏幕", "拍照效果", "电池续航"],
            ["环境", "服务态度", "菜品味道"],
            ["性能", "散热", "价格"],
            ["房间", "床", "隔音效果"],
            ["面料", "穿着", "款式"],
        ]
        
        sample_sentiments = [
            [2, 2, 0],
            [2, 2, 1],
            [2, 2, 0],
            [2, 2, 0],
            [2, 2, 0],
        ]
        
        texts = []
        aspects = []
        sentiments = []
        
        for i in range(num_samples):
            idx = i % len(sample_texts)
            texts.append(sample_texts[idx])
            aspects.append(sample_aspects[idx])
            sentiments.append(sample_sentiments[idx])
        
        train_texts, test_texts, train_aspects, test_aspects, train_sentiments, test_sentiments = \
            train_test_split(texts, aspects, sentiments, test_size=0.2, random_state=42)
        
        train_texts, val_texts, train_aspects, val_aspects, train_sentiments, val_sentiments = \
            train_test_split(train_texts, train_aspects, train_sentiments, test_size=0.1, random_state=42)
        
        train_dataset = self.create_dataset(train_texts, train_aspects, train_sentiments)
        val_dataset = self.create_dataset(val_texts, val_aspects, val_sentiments)
        test_dataset = self.create_dataset(test_texts, test_aspects, test_sentiments)
        
        train_loader = self.create_dataloader(train_dataset, shuffle=True)
        val_loader = self.create_dataloader(val_dataset, shuffle=False)
        test_loader = self.create_dataloader(test_dataset, shuffle=False)
        
        return train_loader, val_loader, test_loader
