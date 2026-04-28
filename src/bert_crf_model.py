import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional
from transformers import BertModel, BertPreTrainedModel, BertTokenizer


class CRF(nn.Module):
    def __init__(self, num_tags: int, batch_first: bool = True):
        super(CRF, self).__init__()
        self.num_tags = num_tags
        self.batch_first = batch_first
        
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        nn.init.uniform_(self.transitions, -0.1, 0.1)
    
    def _forward_alg(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.batch_first:
            emissions = emissions.transpose(0, 1)
            mask = mask.transpose(0, 1)
        
        seq_length, batch_size, num_tags = emissions.shape
        
        alpha = self.start_transitions + emissions[0]
        
        for i in range(1, seq_length):
            emit_score = emissions[i].unsqueeze(2)
            trans_score = self.transitions.unsqueeze(0)
            next_tag_var = alpha.unsqueeze(1) + trans_score + emit_score
            
            log_sum_exp_next = next_tag_var.logsumexp(dim=2)
            alpha = torch.where(mask[i].unsqueeze(1), log_sum_exp_next, alpha)
        
        alpha = alpha + self.end_transitions
        
        return alpha.logsumexp(dim=1)
    
    def _score_sentence(self, emissions: torch.Tensor, tags: torch.Tensor, 
                         mask: torch.Tensor) -> torch.Tensor:
        if self.batch_first:
            emissions = emissions.transpose(0, 1)
            tags = tags.transpose(0, 1)
            mask = mask.transpose(0, 1)
        
        seq_length, batch_size = tags.shape
        
        score = self.start_transitions[tags[0]]
        score += emissions[0, torch.arange(batch_size), tags[0]]
        
        for i in range(1, seq_length):
            score += self.transitions[tags[i-1], tags[i]] * mask[i]
            score += emissions[i, torch.arange(batch_size), tags[i]] * mask[i]
        
        seq_ends = mask.long().sum(dim=0) - 1
        last_tags = tags[seq_ends, torch.arange(batch_size)]
        score += self.end_transitions[last_tags]
        
        return score
    
    def neg_log_likelihood(self, emissions: torch.Tensor, tags: torch.Tensor,
                           mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is None:
            mask = torch.ones_like(tags, dtype=torch.bool)
        
        forward_score = self._forward_alg(emissions, mask)
        gold_score = self._score_sentence(emissions, tags, mask)
        
        return (forward_score - gold_score).mean()
    
    def viterbi_decode(self, emissions: torch.Tensor,
                        mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, List[List[int]]]:
        if mask is None:
            mask = emissions.new_ones(emissions.shape[:2], dtype=torch.bool)
        
        if self.batch_first:
            emissions = emissions.transpose(0, 1)
            mask = mask.transpose(0, 1)
        
        seq_length, batch_size, num_tags = emissions.shape
        
        backpointers = []
        
        viterbi_vars = []
        alpha = self.start_transitions + emissions[0]
        viterbi_vars.append(alpha)
        
        for i in range(1, seq_length):
            viterbi_var_t = alpha.unsqueeze(1) + self.transitions.unsqueeze(0)
            viterbi_var_t, backpointers_t = viterbi_var_t.max(dim=2)
            viterbi_var_t += emissions[i]
            
            alpha = torch.where(mask[i].unsqueeze(1), viterbi_var_t, alpha)
            backpointers.append(backpointers_t)
            viterbi_vars.append(alpha)
        
        alpha += self.end_transitions
        
        seq_ends = mask.long().sum(dim=0) - 1
        
        best_paths = []
        best_scores = []
        
        for batch_idx in range(batch_size):
            seq_end = seq_ends[batch_idx]
            
            best_last_tag = viterbi_vars[seq_end][batch_idx].argmax()
            best_path = [best_last_tag.item()]
            
            for i in range(seq_end, 0, -1):
                bp = backpointers[i-1]
                best_last_tag = bp[batch_idx][best_last_tag].item()
                best_path.append(best_last_tag)
            
            best_path.reverse()
            best_paths.append(best_path)
            
            best_score = viterbi_vars[seq_end][batch_idx].max().item()
            best_scores.append(best_score)
        
        best_scores = torch.tensor(best_scores, device=emissions.device)
        
        return best_scores, best_paths


class BertCrfForAspectExtraction(BertPreTrainedModel):
    def __init__(self, config, num_tags: int = 9):
        super().__init__(config)
        self.num_tags = num_tags
        self.config = config
        
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
        self.classifier = nn.Linear(config.hidden_size, num_tags)
        self.crf = CRF(num_tags, batch_first=True)
        
        self.init_weights()
    
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
    ) -> Dict:
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        
        sequence_output = outputs.last_hidden_state
        sequence_output = self.dropout(sequence_output)
        
        emissions = self.classifier(sequence_output)
        
        loss = None
        if labels is not None:
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
            
            mask = attention_mask.bool()
            loss = self.crf.neg_log_likelihood(emissions, labels, mask)
        
        best_scores, best_paths = self.crf.viterbi_decode(emissions, attention_mask.bool())
        
        return {
            'loss': loss,
            'emissions': emissions,
            'best_scores': best_scores,
            'best_paths': best_paths,
            'hidden_states': outputs.hidden_states,
            'attentions': outputs.attentions
        }
    
    def predict_tags(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                     token_type_ids: Optional[torch.Tensor] = None) -> List[List[int]]:
        with torch.no_grad():
            outputs = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
            return outputs['best_paths']


class AspectOpinionTagger:
    TAG_MAP = {
        'O': 0,
        'B-ASPECT': 1,
        'I-ASPECT': 2,
        'B-OPINION': 3,
        'I-OPINION': 4,
        'B-POS': 5,
        'I-POS': 6,
        'B-NEG': 7,
        'I-NEG': 8
    }
    
    ID2TAG = {v: k for k, v in TAG_MAP.items()}
    
    def __init__(self, model: BertCrfForAspectExtraction, tokenizer: BertTokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
    
    def tag_sentence(self, text: str) -> Dict:
        encoding = self.tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            max_length=128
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
        
        tags = outputs['best_paths'][0]
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
        
        valid_tokens = []
        valid_tags = []
        for token, tag_id in zip(tokens, tags):
            if token in ['<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>', '[SEP]', '[PAD]']:
                continue
            valid_tokens.append(token)
            valid_tags.append(self.ID2TAG[tag_id])
        
        aspects = self._extract_entities(valid_tokens, valid_tags, 'ASPECT')
        opinions = self._extract_entities(valid_tokens, valid_tags, 'OPINION')
        pos_words = self._extract_entities(valid_tokens, valid_tags, 'POS')
        neg_words = self._extract_entities(valid_tokens, valid_tags, 'NEG')
        
        return {
            'tokens': valid_tokens,
            'tags': valid_tags,
            'aspects': aspects,
            'opinions': opinions,
            'positive_words': pos_words,
            'negative_words': neg_words
        }
    
    def _extract_entities(self, tokens: List[str], tags: List[str], entity_type: str) -> List[str]:
        entities = []
        current_entity = []
        
        for token, tag in zip(tokens, tags):
            if tag == f'B-{entity_type}':
                if current_entity:
                    entities.append(''.join(current_entity))
                    current_entity = []
                current_entity.append(self._clean_token(token))
            elif tag == f'I-{entity_type}':
                current_entity.append(self._clean_token(token))
            else:
                if current_entity:
                    entities.append(''.join(current_entity))
                    current_entity = []
        
        if current_entity:
            entities.append(''.join(current_entity))
        
        return entities
    
    def _clean_token(self, token: str) -> str:
        if token.startswith('##'):
            return token[2:]
        return token


class BertCrfSentimentClassifier(BertPreTrainedModel):
    def __init__(self, config, num_labels: int = 3, num_tags: int = 9,
                 use_crf_for_sequence: bool = True):
        super().__init__(config)
        self.num_labels = num_labels
        self.num_tags = num_tags
        self.use_crf_for_sequence = use_crf_for_sequence
        
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
        if use_crf_for_sequence:
            self.sequence_classifier = nn.Linear(config.hidden_size, num_tags)
            self.crf = CRF(num_tags, batch_first=True)
        
        self.sentiment_classifier = nn.Linear(config.hidden_size, num_labels)
        
        self.init_weights()
    
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        sequence_labels: Optional[torch.Tensor] = None,
        sentiment_labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
    ) -> Dict:
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        
        sequence_output = outputs.last_hidden_state
        
        sequence_output = self.dropout(sequence_output)
        
        cls_output = sequence_output[:, 0, :]
        cls_output = self.dropout(cls_output)
        
        sentiment_logits = self.sentiment_classifier(cls_output)
        
        total_loss = None
        sequence_loss = None
        
        if self.use_crf_for_sequence:
            sequence_emissions = self.sequence_classifier(sequence_output)
            
            if sequence_labels is not None:
                if attention_mask is None:
                    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
                
                mask = attention_mask.bool()
                sequence_loss = self.crf.neg_log_likelihood(sequence_emissions, sequence_labels, mask)
                
                if sentiment_labels is not None:
                    sentiment_loss = F.cross_entropy(
                        sentiment_logits.view(-1, self.num_labels),
                        sentiment_labels.view(-1),
                        ignore_index=-100
                    )
                    total_loss = sequence_loss + sentiment_loss
                else:
                    total_loss = sequence_loss
            
            best_scores, best_paths = self.crf.viterbi_decode(
                sequence_emissions, 
                attention_mask.bool() if attention_mask is not None else None
            )
        else:
            if sentiment_labels is not None:
                total_loss = F.cross_entropy(
                    sentiment_logits.view(-1, self.num_labels),
                    sentiment_labels.view(-1),
                    ignore_index=-100
                )
            best_paths = None
            best_scores = None
        
        if total_loss is None and sentiment_labels is not None and not self.use_crf_for_sequence:
            total_loss = F.cross_entropy(
                sentiment_logits.view(-1, self.num_labels),
                sentiment_labels.view(-1),
                ignore_index=-100
            )
        
        return {
            'loss': total_loss,
            'sequence_loss': sequence_loss,
            'sentiment_logits': sentiment_logits,
            'best_paths': best_paths,
            'best_scores': best_scores,
            'hidden_states': outputs.hidden_states,
            'attentions': outputs.attentions
        }
    
    def predict_sentiment(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                          token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        with torch.no_grad():
            outputs = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
            return torch.argmax(outputs['sentiment_logits'], dim=-1)
