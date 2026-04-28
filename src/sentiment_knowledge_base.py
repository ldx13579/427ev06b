import re
import random
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict


class SentimentKnowledgeBase:
    def __init__(self):
        self.aspect_synonyms = self._build_aspect_synonyms()
        self.sentiment_words = self._build_sentiment_words()
        self.sentiment_antonyms = self._build_sentiment_antonyms()
        self.aspect_category = self._build_aspect_category()
        
    def _build_aspect_synonyms(self) -> Dict[str, List[str]]:
        return {
            '屏幕': ['显示屏', '屏幕显示', '屏幕素质', '分辨率', '显示效果', '画质'],
            '拍照': ['相机', '摄像头', '拍照效果', '摄影', '拍照功能', '拍摄', '相片', '照片'],
            '电池': ['续航', '电量', '充电', '电池续航', '待机', '耗电'],
            '性能': ['处理器', 'CPU', '运行速度', '流畅度', '卡顿', '性能表现', '运行'],
            '价格': ['价钱', '性价比', '便宜', '贵', '价位', '价格方面', '售价'],
            '外观': ['颜值', '设计', '好看', '漂亮', '外观设计', '样子', '外形'],
            '手感': ['握持', '重量', '轻薄', '厚重', '触感', '握感'],
            '散热': ['发热', '温度', '发烫', '散热效果', '热量'],
            '系统': ['UI', '操作系统', '系统流畅', '界面', '系统体验'],
            '音质': ['声音', '扬声器', '音效', '音质表现', '音频'],
            '环境': ['氛围', '装修', '环境干净', '卫生', '环境方面', '店内环境'],
            '服务': ['服务态度', '服务员', '服务质量', '客服', '售后服务'],
            '菜品': ['味道', '口味', '菜', '食物', '味道好', '菜品质量'],
            '房间': ['客房', '住宿', '房间干净', '房间大小', '客房服务', '住房'],
            '床': ['床铺', '床垫', '床舒服', '床品'],
            '隔音': ['噪音', '安静', '隔音效果', '吵', '安静程度'],
            '面料': ['材质', '布料', '面料柔软', '料子'],
            '款式': ['样式', '设计', '款式好看', '版型', '风格'],
            '穿着': ['上身', '穿着效果', '穿着舒服', '穿戴'],
            '信号': ['网络', '信号强度', '信号质量'],
            '内存': ['存储', '容量', '存储空间', '运存'],
            '键盘': ['按键', '键盘手感', '输入'],
            '鼠标': ['指针', '鼠标手感'],
            '游戏': ['游戏性能', '游戏体验'],
            '视频': ['视频播放', '视频效果'],
        }
    
    def _build_sentiment_words(self) -> Dict[str, Dict[str, List[str]]]:
        return {
            'positive': {
                'general': ['好', '棒', '不错', '优秀', '出色', '完美', '满意', '喜欢', '赞', '好评', '推荐'],
                'quality': ['清晰', '流畅', '强劲', '细腻', '高清', '稳定', '耐用', '结实', '坚固'],
                'comfort': ['舒服', '舒适', '柔软', '轻便', '顺手', '顺滑'],
                'environment': ['干净', '安静', '整洁', '明亮', '宽敞', '温馨'],
                'service': ['热情', '周到', '耐心', '友好', '贴心', '专业'],
                'price': ['实惠', '便宜', '划算', '超值', '不贵', '性价比高'],
                'taste': ['好吃', '美味', '可口', '鲜美', '地道', '入味'],
            },
            'negative': {
                'general': ['差', '不好', '糟糕', '失望', '劣质', '不满意', '讨厌', '差评', '不推荐'],
                'quality': ['模糊', '卡顿', '慢', '差', '劣质', '不稳定', '易坏', '脆弱'],
                'comfort': ['不舒服', '硬', '重', '硌手', '闷热', '紧绷'],
                'environment': ['脏', '吵', '拥挤', '暗', '狭小', '破旧'],
                'service': ['冷淡', '不耐烦', '粗鲁', '不专业', '怠慢'],
                'price': ['贵', '昂贵', '不值', '性价比低', '坑'],
                'taste': ['难吃', '难吃', '淡', '咸', '苦', '不新鲜'],
            },
            'neutral': {
                'general': ['一般', '普通', '还行', '可以', '中等', '一般般', '还好']
            }
        }
    
    def _build_sentiment_antonyms(self) -> Dict[str, Dict[str, str]]:
        return {
            'adjective': {
                '好': '差', '不错': '糟糕', '棒': '差', '优秀': '劣质', '出色': '平庸',
                '清晰': '模糊', '流畅': '卡顿', '快': '慢', '稳定': '不稳定',
                '舒服': '不舒服', '柔软': '硬', '轻便': '沉重',
                '干净': '脏', '安静': '吵', '整洁': '脏乱', '宽敞': '狭小',
                '热情': '冷淡', '耐心': '不耐烦', '友好': '粗鲁',
                '便宜': '贵', '实惠': '昂贵', '划算': '不值',
                '好吃': '难吃', '美味': '难吃', '新鲜': '不新鲜',
                '喜欢': '讨厌', '满意': '失望', '推荐': '不推荐'
            },
            'adverb': {
                '很': '', '非常': '', '特别': '', '有点': '', '比较': ''
            }
        }
    
    def _build_aspect_category(self) -> Dict[str, str]:
        return {
            '屏幕': 'display', '拍照': 'camera', '电池': 'battery',
            '性能': 'performance', '价格': 'price', '外观': 'appearance',
            '手感': 'touch', '散热': 'heat', '系统': 'system',
            '音质': 'audio', '环境': 'environment', '服务': 'service',
            '菜品': 'food', '房间': 'room', '床': 'bed',
            '隔音': 'sound', '面料': 'material', '款式': 'style',
            '穿着': 'wear', '信号': 'signal', '内存': 'memory',
            '键盘': 'keyboard', '鼠标': 'mouse', '游戏': 'game',
            '视频': 'video'
        }
    
    def get_aspect_synonyms(self, aspect: str) -> List[str]:
        synonyms = [aspect]
        for main_aspect, syn_list in self.aspect_synonyms.items():
            if aspect == main_aspect or aspect in syn_list:
                synonyms.append(main_aspect)
                synonyms.extend(syn_list)
                break
        return list(set(synonyms))
    
    def find_aspect_in_text(self, text: str) -> List[Tuple[str, int, int]]:
        found_aspects = []
        
        for main_aspect, synonyms in self.aspect_synonyms.items():
            all_terms = [main_aspect] + synonyms
            for term in all_terms:
                pattern = r'(?<![\u4e00-\u9fff])(?:' + re.escape(term) + r')(?![\u4e00-\u9fff])'
                for match in re.finditer(pattern, text):
                    actual_start = match.start()
                    actual_end = match.start() + len(term)
                    
                    if actual_start > 0:
                        char_before = text[actual_start - 1]
                        if re.match(r'[\u4e00-\u9fff]', char_before):
                            continue
                    
                    if actual_end < len(text):
                        char_after = text[actual_end]
                        if re.match(r'[\u4e00-\u9fff]', char_after):
                            continue
                    
                    found_aspects.append((main_aspect, actual_start, actual_end))
        
        found_aspects.sort(key=lambda x: x[1])
        
        merged = []
        last_end = -1
        for aspect, start, end in found_aspects:
            if start > last_end:
                merged.append((aspect, start, end))
                last_end = end
        
        return merged
    
    def find_sentiment_words(self, text: str) -> List[Tuple[str, str, int, int]]:
        found_words = []
        
        for sentiment, categories in self.sentiment_words.items():
            for category, words in categories.items():
                for word in words:
                    pattern = r'(?<![\u4e00-\u9fff])(?:' + re.escape(word) + r')(?![\u4e00-\u9fff])'
                    for match in re.finditer(pattern, text):
                        actual_start = match.start()
                        actual_end = match.start() + len(word)
                        
                        if actual_start > 0:
                            char_before = text[actual_start - 1]
                            if re.match(r'[\u4e00-\u9fff]', char_before):
                                continue
                        
                        if actual_end < len(text):
                            char_after = text[actual_end]
                            if re.match(r'[\u4e00-\u9fff]', char_after):
                                continue
                        
                        found_words.append((word, sentiment, actual_start, actual_end))
        
        found_words.sort(key=lambda x: x[2])
        return found_words
    
    def get_antonym(self, word: str) -> Optional[str]:
        if word in self.sentiment_antonyms['adjective']:
            return self.sentiment_antonyms['adjective'][word]
        return None
    
    def flip_sentiment_word(self, word: str) -> Optional[str]:
        antonym = self.get_antonym(word)
        if antonym:
            return antonym
        
        for sentiment, categories in self.sentiment_words.items():
            for category, words in categories.items():
                if word in words:
                    opposite_sentiment = 'negative' if sentiment == 'positive' else 'positive'
                    opposite_words = []
                    for cat, w_list in self.sentiment_words[opposite_sentiment].items():
                        opposite_words.extend(w_list)
                    
                    if opposite_words:
                        return random.choice(opposite_words)
        
        return None
    
    def get_similar_aspects(self, aspect: str) -> List[str]:
        category = self.aspect_category.get(aspect)
        if not category:
            return []
        
        similar = []
        for asp, cat in self.aspect_category.items():
            if cat == category and asp != aspect:
                similar.append(asp)
        
        return similar


class AdversarialSampleGenerator:
    def __init__(self, knowledge_base: SentimentKnowledgeBase):
        self.kb = knowledge_base
    
    def flip_sentiment(self, text: str) -> Tuple[str, Dict]:
        sentiment_words = self.kb.find_sentiment_words(text)
        
        if not sentiment_words:
            return text, {'flipped': False}
        
        flipped_words = {}
        new_text = text
        offset = 0
        
        sentiment_words.sort(key=lambda x: x[2], reverse=True)
        
        for word, sentiment, start, end in sentiment_words:
            flipped = self.kb.flip_sentiment_word(word)
            if flipped:
                actual_start = start + offset
                actual_end = end + offset
                new_text = new_text[:actual_start] + flipped + new_text[actual_end:]
                offset += len(flipped) - len(word)
                flipped_words[word] = flipped
        
        return new_text, {
            'flipped': True,
            'flipped_words': flipped_words,
            'original_text': text
        }
    
    def swap_aspect_sentiment(self, text: str, aspects: List[str], 
                                original_sentiments: Dict[str, int]) -> Tuple[str, Dict]:
        if len(aspects) < 2:
            return text, {'swapped': False}
        
        sentiment_words = self.kb.find_sentiment_words(text)
        found_aspects = self.kb.find_aspect_in_text(text)
        
        if not sentiment_words:
            return text, {'swapped': False}
        
        aspect_sentiment_pairs = []
        for aspect_text, asp_start, asp_end in found_aspects:
            closest_sentiment = None
            min_distance = float('inf')
            
            for word, sentiment, word_start, word_end in sentiment_words:
                distance = min(abs(asp_start - word_end), abs(asp_end - word_start))
                if distance < min_distance:
                    min_distance = distance
                    closest_sentiment = (word, sentiment, word_start, word_end)
            
            if closest_sentiment:
                aspect_sentiment_pairs.append({
                    'aspect': aspect_text,
                    'aspect_pos': (asp_start, asp_end),
                    'sentiment_word': closest_sentiment[0],
                    'sentiment': closest_sentiment[1],
                    'sentiment_pos': (closest_sentiment[2], closest_sentiment[3])
                })
        
        if len(aspect_sentiment_pairs) < 2:
            return text, {'swapped': False}
        
        new_text = text
        offset = 0
        swap_details = []
        
        for i in range(len(aspect_sentiment_pairs) - 1):
            pair1 = aspect_sentiment_pairs[i]
            pair2 = aspect_sentiment_pairs[i + 1]
            
            if pair1['sentiment'] != pair2['sentiment']:
                word1_start, word1_end = pair1['sentiment_pos']
                word2_start, word2_end = pair2['sentiment_pos']
                
                actual_word1_start = word1_start + offset
                actual_word1_end = word1_end + offset
                actual_word2_start = word2_start + offset
                actual_word2_end = word2_end + offset
                
                word1_text = new_text[actual_word1_start:actual_word1_end]
                word2_text = new_text[actual_word2_start:actual_word2_end]
                
                temp = new_text[:actual_word1_start] + word2_text + new_text[actual_word1_end:actual_word2_start]
                temp = temp + word1_text + new_text[actual_word2_end:]
                
                swap_details.append({
                    'pair': (pair1['aspect'], pair2['aspect']),
                    'word_swap': (word1_text, word2_text)
                })
                
                new_text = temp
                offset += len(word2_text) - len(word1_text) + len(word1_text) - len(word2_text)
        
        return new_text, {
            'swapped': len(swap_details) > 0,
            'swap_details': swap_details,
            'original_text': text
        }
    
    def generate_counterfactual(self, text: str, target_aspect: str, 
                                  target_sentiment: int) -> Tuple[str, Dict]:
        sentiment_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
        target_sentiment_str = sentiment_map.get(target_sentiment, 'neutral')
        
        sentiment_words = self.kb.find_sentiment_words(text)
        found_aspects = self.kb.find_aspect_in_text(text)
        
        target_aspect_data = None
        for aspect, start, end in found_aspects:
            if aspect == target_aspect or target_aspect in self.kb.get_aspect_synonyms(aspect):
                target_aspect_data = (aspect, start, end)
                break
        
        if not target_aspect_data:
            return text, {'generated': False, 'reason': 'Target aspect not found'}
        
        aspect, asp_start, asp_end = target_aspect_data
        
        aspect_sentiment_words = []
        for word, sentiment, word_start, word_end in sentiment_words:
            distance = min(abs(asp_start - word_end), abs(asp_end - word_start))
            if distance < 30:
                aspect_sentiment_words.append((word, sentiment, word_start, word_end))
        
        if not aspect_sentiment_words:
            return text, {'generated': False, 'reason': 'No sentiment words near aspect'}
        
        new_text = text
        offset = 0
        modifications = []
        
        for word, sentiment, word_start, word_end in sorted(aspect_sentiment_words, key=lambda x: x[2], reverse=True):
            actual_start = word_start + offset
            actual_end = word_end + offset
            
            if sentiment != target_sentiment_str:
                replacement = self._get_sentiment_word(target_sentiment_str)
                if replacement:
                    new_text = new_text[:actual_start] + replacement + new_text[actual_end:]
                    modifications.append({
                        'original': word,
                        'replacement': replacement,
                        'original_sentiment': sentiment,
                        'target_sentiment': target_sentiment_str
                    })
                    offset += len(replacement) - len(word)
        
        return new_text, {
            'generated': len(modifications) > 0,
            'modifications': modifications,
            'target_aspect': target_aspect,
            'target_sentiment': target_sentiment_str,
            'original_text': text
        }
    
    def _get_sentiment_word(self, sentiment: str) -> Optional[str]:
        if sentiment in self.kb.sentiment_words:
            all_words = []
            for category, words in self.kb.sentiment_words[sentiment].items():
                all_words.extend(words)
            if all_words:
                return random.choice(all_words)
        return None
    
    def mask_text(self, text: str, mask_strategy: str = 'aspect_only') -> Tuple[str, Dict]:
        found_aspects = self.kb.find_aspect_in_text(text)
        sentiment_words = self.kb.find_sentiment_words(text)
        
        new_text = text
        offset = 0
        mask_details = []
        
        if mask_strategy == 'aspect_only':
            positions = [(asp[1], asp[2], 'aspect', asp[0]) for asp in found_aspects]
        elif mask_strategy == 'sentiment_only':
            positions = [(word[2], word[3], 'sentiment', word[0]) for word in sentiment_words]
        elif mask_strategy == 'both':
            positions = ([(asp[1], asp[2], 'aspect', asp[0]) for asp in found_aspects] +
                        [(word[2], word[3], 'sentiment', word[0]) for word in sentiment_words])
        elif mask_strategy == 'random':
            all_tokens = re.findall(r'\w+|[^\w\s]', text)
            num_masks = max(1, len(all_tokens) // 5)
            mask_indices = random.sample(range(len(all_tokens)), num_masks)
            
            current_pos = 0
            positions = []
            for i, token in enumerate(all_tokens):
                token_start = text.find(token, current_pos)
                if token_start != -1:
                    if i in mask_indices:
                        positions.append((token_start, token_start + len(token), 'random', token))
                    current_pos = token_start + len(token)
        else:
            return text, {'masked': False, 'reason': 'Unknown mask strategy'}
        
        positions.sort(key=lambda x: x[0], reverse=True)
        
        for start, end, mask_type, original in positions:
            actual_start = start + offset
            actual_end = end + offset
            mask_token = '[MASK]'
            new_text = new_text[:actual_start] + mask_token + new_text[actual_end:]
            mask_details.append({
                'type': mask_type,
                'original': original,
                'position': (actual_start, actual_end)
            })
            offset += len(mask_token) - (end - start)
        
        return new_text, {
            'masked': len(mask_details) > 0,
            'strategy': mask_strategy,
            'mask_details': mask_details,
            'original_text': text
        }


class DataAugmentor:
    def __init__(self, knowledge_base: SentimentKnowledgeBase):
        self.kb = knowledge_base
        self.adversarial_generator = AdversarialSampleGenerator(knowledge_base)
    
    def augment_sample(self, text: str, aspects: List[str], 
                        sentiments: List[int], 
                        augment_types: List[str] = None) -> List[Dict]:
        if augment_types is None:
            augment_types = ['flip', 'swap', 'counterfactual', 'mask']
        
        augmented = []
        sentiment_map = {0: '负面', 1: '中性', 2: '正面'}
        
        if 'flip' in augment_types:
            flipped_text, info = self.adversarial_generator.flip_sentiment(text)
            if info['flipped']:
                flipped_sentiments = [2 - s if s in [0, 2] else s for s in sentiments]
                augmented.append({
                    'text': flipped_text,
                    'aspects': aspects,
                    'sentiments': flipped_sentiments,
                    'augment_type': 'flip',
                    'info': info
                })
        
        if 'swap' in augment_types and len(aspects) >= 2:
            sentiment_dict = {asp: sent for asp, sent in zip(aspects, sentiments)}
            swapped_text, info = self.adversarial_generator.swap_aspect_sentiment(
                text, aspects, sentiment_dict
            )
            if info['swapped']:
                swapped_sentiments = list(reversed(sentiments))
                augmented.append({
                    'text': swapped_text,
                    'aspects': list(reversed(aspects)),
                    'sentiments': swapped_sentiments,
                    'augment_type': 'swap',
                    'info': info
                })
        
        if 'counterfactual' in augment_types and aspects:
            for i, aspect in enumerate(aspects):
                original_sentiment = sentiments[i]
                target_sentiments = [s for s in [0, 1, 2] if s != original_sentiment]
                
                for target_sent in target_sentiments[:1]:
                    cf_text, info = self.adversarial_generator.generate_counterfactual(
                        text, aspect, target_sent
                    )
                    if info['generated']:
                        new_sentiments = sentiments.copy()
                        new_sentiments[i] = target_sent
                        augmented.append({
                            'text': cf_text,
                            'aspects': aspects,
                            'sentiments': new_sentiments,
                            'augment_type': 'counterfactual',
                            'target_aspect': aspect,
                            'info': info
                        })
        
        if 'mask' in augment_types:
            strategies = ['aspect_only', 'sentiment_only', 'both', 'random']
            for strategy in strategies:
                masked_text, info = self.adversarial_generator.mask_text(text, strategy)
                if info['masked']:
                    augmented.append({
                        'text': masked_text,
                        'aspects': aspects,
                        'sentiments': sentiments,
                        'augment_type': 'mask',
                        'mask_strategy': strategy,
                        'info': info
                    })
        
        return augmented
    
    def augment_dataset(self, texts: List[str], aspects_list: List[List[str]],
                        sentiments_list: List[List[int]],
                        augment_ratio: float = 0.3) -> Tuple[List[str], List[List[str]], List[List[int]]]:
        new_texts = texts.copy()
        new_aspects = aspects_list.copy()
        new_sentiments = sentiments_list.copy()
        
        num_augments = int(len(texts) * augment_ratio)
        indices = random.sample(range(len(texts)), min(num_augments, len(texts)))
        
        for idx in indices:
            augmented_samples = self.augment_sample(
                texts[idx], aspects_list[idx], sentiments_list[idx]
            )
            
            for sample in augmented_samples:
                new_texts.append(sample['text'])
                new_aspects.append(sample['aspects'])
                new_sentiments.append(sample['sentiments'])
        
        return new_texts, new_aspects, new_sentiments
