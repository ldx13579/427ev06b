import re
import json
from typing import Dict, List, Tuple, Optional, Set, Any
from collections import defaultdict
import numpy as np
import torch


class WordNetAffect:
    EMOTION_CATEGORIES = {
        'positive': ['joy', 'love', 'hope', 'satisfaction', 'gratitude', 'pride', 'amusement',
                     'affection', 'enthusiasm', 'excitement', 'happiness', 'pleasure',
                     'admiration', 'desire', 'optimism', 'relief', 'surprise_positive'],
        'negative': ['anger', 'disgust', 'fear', 'sadness', 'shame', 'guilt', 'regret',
                     'disappointment', 'frustration', 'anxiety', 'boredom', 'confusion',
                     'contempt', 'embarrassment', 'envy', 'hatred', 'horror', 'loneliness',
                     'panic', 'resentment', 'surprise_negative'],
        'neutral': ['calm', 'detached', 'indifferent', 'neutral', 'apathetic']
    }
    
    AFFECT_WORDS = {
        'joy': ['快乐', '高兴', '喜悦', '开心', '愉快', '欢乐', '欣喜', '欢欣', '愉悦'],
        'love': ['爱', '喜欢', '热爱', '喜爱', '钟爱', '爱恋', '爱慕'],
        'satisfaction': ['满意', '满足', '知足', '满意的', '心满意足'],
        'gratitude': ['感激', '感谢', '感恩', '谢意'],
        'anger': ['愤怒', '生气', '气愤', '恼火', '恼怒', '愤慨'],
        'disgust': ['厌恶', '讨厌', '恶心', '反感', '憎恶'],
        'fear': ['害怕', '恐惧', '担心', '担忧', '畏惧'],
        'sadness': ['悲伤', '难过', '伤心', '忧伤', '悲痛', '凄凉'],
        'shame': ['羞耻', '羞愧', '惭愧', '耻辱'],
        'disappointment': ['失望', '沮丧', '失落', '遗憾'],
        'frustration': ['挫败', '受挫', '挫折', '懊恼'],
        'anxiety': ['焦虑', '不安', '紧张', '忧虑'],
        'confusion': ['困惑', '疑惑', '迷茫', '不知所措'],
        'surprise_positive': ['惊喜', '意外之喜', '惊喜万分'],
        'surprise_negative': ['惊吓', '震惊', '惊愕', '骇然'],
        'calm': ['平静', '冷静', '镇定', '平和'],
        'neutral': ['一般', '普通', '中立', '无所谓']
    }
    
    WORD_TO_EMOTION = None
    
    def __init__(self):
        self._build_word_to_emotion()
    
    def _build_word_to_emotion(self):
        self.WORD_TO_EMOTION = {}
        for emotion, words in self.AFFECT_WORDS.items():
            for word in words:
                if word not in self.WORD_TO_EMOTION:
                    self.WORD_TO_EMOTION[word] = []
                self.WORD_TO_EMOTION[word].append(emotion)
    
    def get_emotion_category(self, word: str) -> Optional[str]:
        emotions = self.WORD_TO_EMOTION.get(word, [])
        for emotion in emotions:
            for category, emotion_list in self.EMOTION_CATEGORIES.items():
                if emotion in emotion_list:
                    return category
        return None
    
    def get_emotions(self, word: str) -> List[str]:
        return self.WORD_TO_EMOTION.get(word, [])
    
    def get_affect_words(self, emotion: str) -> List[str]:
        return self.AFFECT_WORDS.get(emotion, [])
    
    def find_affect_words_in_text(self, text: str) -> List[Tuple[str, str, str, int, int]]:
        found_words = []
        
        for word, emotions in self.WORD_TO_EMOTION.items():
            pattern = r'(?<![\u4e00-\u9fff])(?:' + re.escape(word) + r')(?![\u4e00-\u9fff])'
            for match in re.finditer(pattern, text):
                start = match.start()
                end = match.start() + len(word)
                
                if start > 0:
                    char_before = text[start - 1]
                    if re.match(r'[\u4e00-\u9fff]', char_before):
                        continue
                
                if end < len(text):
                    char_after = text[end]
                    if re.match(r'[\u4e00-\u9fff]', char_after):
                        continue
                
                category = self.get_emotion_category(word)
                found_words.append((word, emotions[0] if emotions else 'unknown', 
                                    category if category else 'unknown', start, end))
        
        found_words.sort(key=lambda x: x[3])
        return found_words
    
    def compute_semantic_relation(self, word1: str, word2: str) -> float:
        emotions1 = set(self.WORD_TO_EMOTION.get(word1, []))
        emotions2 = set(self.WORD_TO_EMOTION.get(word2, []))
        
        if not emotions1 or not emotions2:
            return 0.0
        
        intersection = emotions1.intersection(emotions2)
        union = emotions1.union(emotions2)
        
        return len(intersection) / len(union)
    
    def get_sentiment_polarity(self, emotion: str) -> int:
        for category, emotions in self.EMOTION_CATEGORIES.items():
            if emotion in emotions:
                if category == 'positive':
                    return 2
                elif category == 'negative':
                    return 0
                else:
                    return 1
        return 1


class SenticNet:
    CONCEPT_POLARITY = {
        '清晰': {'polarity': 0.85, 'intensity': 0.7, 'attention': 0.9, 'pleasantness': 0.8, 
                  'sensitivity': 0.6, 'aptitude': 0.7},
        '模糊': {'polarity': -0.75, 'intensity': 0.6, 'attention': 0.8, 'pleasantness': -0.7, 
                  'sensitivity': 0.5, 'aptitude': 0.5},
        '流畅': {'polarity': 0.8, 'intensity': 0.7, 'attention': 0.7, 'pleasantness': 0.7, 
                  'sensitivity': 0.6, 'aptitude': 0.8},
        '卡顿': {'polarity': -0.8, 'intensity': 0.7, 'attention': 0.8, 'pleasantness': -0.7, 
                  'sensitivity': 0.5, 'aptitude': 0.4},
        '好': {'polarity': 0.9, 'intensity': 0.8, 'attention': 0.9, 'pleasantness': 0.9, 
                  'sensitivity': 0.7, 'aptitude': 0.8},
        '差': {'polarity': -0.9, 'intensity': 0.8, 'attention': 0.9, 'pleasantness': -0.9, 
                  'sensitivity': 0.7, 'aptitude': 0.3},
        '不错': {'polarity': 0.75, 'intensity': 0.6, 'attention': 0.7, 'pleasantness': 0.7, 
                  'sensitivity': 0.6, 'aptitude': 0.7},
        '糟糕': {'polarity': -0.85, 'intensity': 0.7, 'attention': 0.8, 'pleasantness': -0.8, 
                  'sensitivity': 0.6, 'aptitude': 0.3},
        '优秀': {'polarity': 0.95, 'intensity': 0.8, 'attention': 0.9, 'pleasantness': 0.9, 
                  'sensitivity': 0.7, 'aptitude': 0.9},
        '劣质': {'polarity': -0.9, 'intensity': 0.7, 'attention': 0.8, 'pleasantness': -0.8, 
                  'sensitivity': 0.6, 'aptitude': 0.3},
        '舒服': {'polarity': 0.8, 'intensity': 0.7, 'attention': 0.7, 'pleasantness': 0.8, 
                  'sensitivity': 0.8, 'aptitude': 0.6},
        '不舒服': {'polarity': -0.8, 'intensity': 0.7, 'attention': 0.8, 'pleasantness': -0.7, 
                  'sensitivity': 0.7, 'aptitude': 0.5},
        '干净': {'polarity': 0.85, 'intensity': 0.7, 'attention': 0.8, 'pleasantness': 0.8, 
                  'sensitivity': 0.6, 'aptitude': 0.7},
        '脏': {'polarity': -0.85, 'intensity': 0.7, 'attention': 0.8, 'pleasantness': -0.8, 
                  'sensitivity': 0.6, 'aptitude': 0.4},
        '安静': {'polarity': 0.7, 'intensity': 0.6, 'attention': 0.6, 'pleasantness': 0.7, 
                  'sensitivity': 0.6, 'aptitude': 0.6},
        '吵': {'polarity': -0.75, 'intensity': 0.6, 'attention': 0.8, 'pleasantness': -0.7, 
                  'sensitivity': 0.6, 'aptitude': 0.5},
        '热情': {'polarity': 0.85, 'intensity': 0.8, 'attention': 0.9, 'pleasantness': 0.8, 
                  'sensitivity': 0.8, 'aptitude': 0.8},
        '冷淡': {'polarity': -0.7, 'intensity': 0.6, 'attention': 0.7, 'pleasantness': -0.6, 
                  'sensitivity': 0.5, 'aptitude': 0.6},
        '便宜': {'polarity': 0.7, 'intensity': 0.6, 'attention': 0.7, 'pleasantness': 0.7, 
                  'sensitivity': 0.5, 'aptitude': 0.7},
        '贵': {'polarity': -0.7, 'intensity': 0.6, 'attention': 0.8, 'pleasantness': -0.6, 
                  'sensitivity': 0.5, 'aptitude': 0.6},
        '好吃': {'polarity': 0.85, 'intensity': 0.7, 'attention': 0.8, 'pleasantness': 0.8, 
                  'sensitivity': 0.8, 'aptitude': 0.7},
        '难吃': {'polarity': -0.85, 'intensity': 0.7, 'attention': 0.8, 'pleasantness': -0.8, 
                  'sensitivity': 0.7, 'aptitude': 0.5},
        '一般': {'polarity': 0.0, 'intensity': 0.4, 'attention': 0.5, 'pleasantness': 0.0, 
                  'sensitivity': 0.5, 'aptitude': 0.6},
        '普通': {'polarity': 0.0, 'intensity': 0.4, 'attention': 0.5, 'pleasantness': 0.0, 
                  'sensitivity': 0.5, 'aptitude': 0.6},
    }
    
    CONCEPT_RELATIONS = {
        '清晰': {'related': ['清楚', '明确', '细腻'], 'opposite': ['模糊', '浑浊']},
        '模糊': {'related': ['不清楚', '浑浊'], 'opposite': ['清晰', '清楚']},
        '流畅': {'related': ['顺畅', '顺利', '快速'], 'opposite': ['卡顿', '缓慢', '停滞']},
        '卡顿': {'related': ['缓慢', '停滞', '不顺畅'], 'opposite': ['流畅', '顺畅', '快速']},
        '好': {'related': ['优秀', '出色', '完美'], 'opposite': ['差', '糟糕', '劣质']},
        '差': {'related': ['糟糕', '劣质', '不好'], 'opposite': ['好', '优秀', '出色']},
        '舒服': {'related': ['舒适', '安逸', '享受'], 'opposite': ['不舒服', '难受', '痛苦']},
        '干净': {'related': ['整洁', '清洁', '卫生'], 'opposite': ['脏', '脏乱', '不干净']},
        '安静': {'related': ['宁静', '寂静', '静谧'], 'opposite': ['吵', '喧闹', '嘈杂']},
    }
    
    SEMANTIC_PRIMES = {
        'pleasantness': {'positive': ['快乐', '喜欢', '满意', '好'],
                         'negative': ['痛苦', '讨厌', '失望', '差'],
                         'neutral': ['一般', '普通', '中立']},
        'attention': {'high': ['关注', '重视', '注意'],
                      'low': ['忽略', '忽视', '不在意']},
        'sensitivity': {'high': ['敏感', '细腻', '敏锐'],
                        'low': ['迟钝', '麻木', '不敏感']},
        'aptitude': {'high': ['优秀', '出色', '卓越'],
                     'low': ['差劲', '平庸', '拙劣']},
    }
    
    def __init__(self):
        pass
    
    def get_concept_data(self, concept: str) -> Optional[Dict[str, Any]]:
        return self.CONCEPT_POLARITY.get(concept)
    
    def get_polarity(self, concept: str) -> float:
        data = self.get_concept_data(concept)
        return data.get('polarity', 0.0) if data else 0.0
    
    def get_intensity(self, concept: str) -> float:
        data = self.get_concept_data(concept)
        return data.get('intensity', 0.5) if data else 0.5
    
    def get_sentiment_label(self, concept: str) -> int:
        polarity = self.get_polarity(concept)
        if polarity > 0.2:
            return 2
        elif polarity < -0.2:
            return 0
        else:
            return 1
    
    def get_related_concepts(self, concept: str) -> List[str]:
        rel = self.CONCEPT_RELATIONS.get(concept, {})
        return rel.get('related', [])
    
    def get_opposite_concepts(self, concept: str) -> List[str]:
        rel = self.CONCEPT_RELATIONS.get(concept, {})
        return rel.get('opposite', [])
    
    def find_concepts_in_text(self, text: str) -> List[Tuple[str, float, int, int]]:
        found_concepts = []
        
        for concept in self.CONCEPT_POLARITY.keys():
            pattern = r'(?<![\u4e00-\u9fff])(?:' + re.escape(concept) + r')(?![\u4e00-\u9fff])'
            for match in re.finditer(pattern, text):
                start = match.start()
                end = match.start() + len(concept)
                
                if start > 0:
                    char_before = text[start - 1]
                    if re.match(r'[\u4e00-\u9fff]', char_before):
                        continue
                
                if end < len(text):
                    char_after = text[end]
                    if re.match(r'[\u4e00-\u9fff]', char_after):
                        continue
                
                polarity = self.get_polarity(concept)
                found_concepts.append((concept, polarity, start, end))
        
        found_concepts.sort(key=lambda x: x[2])
        return found_concepts
    
    def compute_concept_relation(self, concept1: str, concept2: str) -> float:
        if concept1 == concept2:
            return 1.0
        
        relations1 = self.CONCEPT_RELATIONS.get(concept1, {})
        relations2 = self.CONCEPT_RELATIONS.get(concept2, {})
        
        if concept2 in relations1.get('related', []) or concept1 in relations2.get('related', []):
            return 0.8
        
        if concept2 in relations1.get('opposite', []) or concept1 in relations2.get('opposite', []):
            return -0.8
        
        data1 = self.get_concept_data(concept1)
        data2 = self.get_concept_data(concept2)
        
        if data1 and data2:
            polarity1 = data1.get('polarity', 0.0)
            polarity2 = data2.get('polarity', 0.0)
            
            similarity = 1.0 - abs(polarity1 - polarity2) / 2.0
            return similarity
        
        return 0.0


class KnowledgeGraph:
    def __init__(self):
        self.wordnet_affect = WordNetAffect()
        self.sentic_net = SenticNet()
        
        self.aspect_affect_relations = self._build_aspect_affect_relations()
        self.concept_graph = self._build_concept_graph()
        
    def _build_aspect_affect_relations(self) -> Dict[str, Dict[str, List[str]]]:
        return {
            '屏幕': {
                'positive_affect': ['清晰', '细腻', '高清', '明亮', '鲜艳'],
                'negative_affect': ['模糊', '暗淡', '刺眼', '闪烁', '残影'],
                'related_aspects': ['显示', '画质', '分辨率', '亮度']
            },
            '拍照': {
                'positive_affect': ['清晰', '细腻', '鲜艳', '自然', '专业'],
                'negative_affect': ['模糊', '暗淡', '偏色', '噪点', '虚焦'],
                'related_aspects': ['相机', '摄像头', '摄影', '相片']
            },
            '电池': {
                'positive_affect': ['持久', '耐用', '快速充电', '省电'],
                'negative_affect': ['耗电', '不耐用', '充电慢', '发热'],
                'related_aspects': ['续航', '充电', '电量', '待机']
            },
            '性能': {
                'positive_affect': ['流畅', '快速', '强劲', '稳定', '高效'],
                'negative_affect': ['卡顿', '缓慢', '发热', '崩溃', '死机'],
                'related_aspects': ['处理器', '运行速度', '流畅度', '响应']
            },
            '价格': {
                'positive_affect': ['便宜', '实惠', '划算', '性价比高'],
                'negative_affect': ['贵', '昂贵', '不值', '性价比低'],
                'related_aspects': ['价钱', '价位', '售价', '性价比']
            },
            '外观': {
                'positive_affect': ['好看', '漂亮', '时尚', '精致', '美观'],
                'negative_affect': ['难看', '丑', '笨重', '粗糙'],
                'related_aspects': ['颜值', '设计', '样子', '外形']
            },
            '手感': {
                'positive_affect': ['舒服', '舒适', '轻便', '顺滑'],
                'negative_affect': ['不舒服', '重', '硌手', '粗糙'],
                'related_aspects': ['握持', '重量', '触感', '握感']
            },
            '服务': {
                'positive_affect': ['热情', '周到', '耐心', '专业', '快速'],
                'negative_affect': ['冷淡', '不耐烦', '粗鲁', '不专业', '慢'],
                'related_aspects': ['服务态度', '客服', '售后服务']
            },
            '菜品': {
                'positive_affect': ['好吃', '美味', '新鲜', '地道', '入味'],
                'negative_affect': ['难吃', '不新鲜', '油腻', '淡', '咸'],
                'related_aspects': ['味道', '口味', '菜', '食物']
            },
            '房间': {
                'positive_affect': ['干净', '整洁', '宽敞', '明亮', '舒适'],
                'negative_affect': ['脏', '小', '暗', '旧', '潮湿'],
                'related_aspects': ['客房', '住宿', '卫生']
            }
        }
    
    def _build_concept_graph(self) -> Dict[str, Dict[str, Any]]:
        graph = {}
        
        for concept, data in self.sentic_net.CONCEPT_POLARITY.items():
            graph[concept] = {
                'type': 'sentiment_concept',
                'polarity': data.get('polarity', 0.0),
                'intensity': data.get('intensity', 0.5),
                'pleasantness': data.get('pleasantness', 0.0),
                'attention': data.get('attention', 0.5),
                'sensitivity': data.get('sensitivity', 0.5),
                'aptitude': data.get('aptitude', 0.5),
                'relations': [],
                'opposites': []
            }
        
        for concept, relations in self.sentic_net.CONCEPT_RELATIONS.items():
            if concept in graph:
                graph[concept]['relations'] = relations.get('related', [])
                graph[concept]['opposites'] = relations.get('opposite', [])
        
        for aspect, data in self.aspect_affect_relations.items():
            if aspect not in graph:
                graph[aspect] = {
                    'type': 'aspect',
                    'positive_affect': data.get('positive_affect', []),
                    'negative_affect': data.get('negative_affect', []),
                    'related_aspects': data.get('related_aspects', [])
                }
        
        return graph
    
    def get_aspect_affect_relations(self, aspect: str) -> Optional[Dict[str, List[str]]]:
        return self.aspect_affect_relations.get(aspect)
    
    def find_related_aspects(self, aspect: str) -> List[str]:
        relations = self.get_aspect_affect_relations(aspect)
        return relations.get('related_aspects', []) if relations else []
    
    def get_aspect_sentiment_words(self, aspect: str, sentiment: str) -> List[str]:
        relations = self.get_aspect_affect_relations(aspect)
        if not relations:
            return []
        
        if sentiment in ['positive', 2]:
            return relations.get('positive_affect', [])
        elif sentiment in ['negative', 0]:
            return relations.get('negative_affect', [])
        return []
    
    def compute_aspect_affect_similarity(self, aspect: str, affect_word: str) -> float:
        relations = self.get_aspect_affect_relations(aspect)
        if not relations:
            return 0.5
        
        positive_affect = relations.get('positive_affect', [])
        negative_affect = relations.get('negative_affect', [])
        
        if affect_word in positive_affect:
            return 0.9
        elif affect_word in negative_affect:
            return -0.9
        
        affect_emotions = self.wordnet_affect.get_emotions(affect_word)
        for emotion in affect_emotions:
            category = self.wordnet_affect.get_emotion_category(emotion)
            if category == 'positive':
                return 0.6
            elif category == 'negative':
                return -0.6
        
        return 0.0
    
    def retrieve_knowledge_for_text(self, text: str, aspects: List[str] = None) -> Dict[str, Any]:
        knowledge = {
            'affect_words': [],
            'sentic_concepts': [],
            'aspect_relations': {},
            'knowledge_attention_mask': None
        }
        
        affect_words = self.wordnet_affect.find_affect_words_in_text(text)
        knowledge['affect_words'] = affect_words
        
        sentic_concepts = self.sentic_net.find_concepts_in_text(text)
        knowledge['sentic_concepts'] = sentic_concepts
        
        if aspects:
            for aspect in aspects:
                relations = self.get_aspect_affect_relations(aspect)
                if relations:
                    knowledge['aspect_relations'][aspect] = relations
        
        return knowledge
    
    def build_knowledge_attention_mask(self, text: str, tokenizer, 
                                        max_length: int = 128) -> Dict[str, Any]:
        encoding = tokenizer(
            text,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        tokens = tokenizer.convert_ids_to_tokens(encoding['input_ids'][0])
        
        knowledge_mask = torch.zeros(max_length, max_length)
        knowledge_weights = torch.zeros(max_length)
        
        affect_words = self.wordnet_affect.find_affect_words_in_text(text)
        sentic_concepts = self.sentic_net.find_concepts_in_text(text)
        
        char_to_token = self._map_chars_to_tokens(text, tokens, tokenizer)
        
        for word, emotion, category, start, end in affect_words:
            token_indices = []
            for char_pos in range(start, end):
                if char_pos in char_to_token:
                    token_idx = char_to_token[char_pos]
                    if token_idx not in token_indices and token_idx < max_length:
                        token_indices.append(token_idx)
            
            for idx in token_indices:
                if category == 'positive':
                    knowledge_weights[idx] = 0.8
                elif category == 'negative':
                    knowledge_weights[idx] = -0.8
                else:
                    knowledge_weights[idx] = 0.3
        
        for concept, polarity, start, end in sentic_concepts:
            token_indices = []
            for char_pos in range(start, end):
                if char_pos in char_to_token:
                    token_idx = char_to_token[char_pos]
                    if token_idx not in token_indices and token_idx < max_length:
                        token_indices.append(token_idx)
            
            for idx in token_indices:
                current_weight = knowledge_weights[idx].item()
                if abs(polarity) > abs(current_weight):
                    knowledge_weights[idx] = polarity
        
        for i in range(max_length):
            for j in range(max_length):
                weight_i = knowledge_weights[i].item()
                weight_j = knowledge_weights[j].item()
                
                if abs(weight_i) > 0 and abs(weight_j) > 0:
                    if (weight_i > 0 and weight_j > 0) or (weight_i < 0 and weight_j < 0):
                        knowledge_mask[i, j] = max(abs(weight_i), abs(weight_j))
                    else:
                        knowledge_mask[i, j] = -0.5
                elif abs(weight_i) > 0:
                    knowledge_mask[i, j] = abs(weight_i) * 0.3
                elif abs(weight_j) > 0:
                    knowledge_mask[i, j] = abs(weight_j) * 0.3
                else:
                    knowledge_mask[i, j] = 0.1
        
        return {
            'knowledge_mask': knowledge_mask,
            'knowledge_weights': knowledge_weights,
            'tokens': tokens
        }
    
    def _map_chars_to_tokens(self, text: str, tokens: List[str], tokenizer) -> Dict[int, int]:
        char_to_token = {}
        current_token = 0
        current_char = 0
        
        for i, token in enumerate(tokens):
            if token in ['<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>', '[SEP]', '[PAD]']:
                continue
            
            clean_token = token.replace('##', '')
            token_len = len(clean_token)
            
            for j in range(token_len):
                if current_char + j < len(text):
                    char_to_token[current_char + j] = i
            
            current_char += token_len
        
        return char_to_token
