import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any
from transformers import BertModel, BertPreTrainedModel, BertTokenizer
import math

from .knowledge_graph import KnowledgeGraph


class KnowledgeAttentionMask(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, max_seq_length: int = 128):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.max_seq_length = max_seq_length
        
        self.knowledge_projection = nn.Linear(hidden_size, hidden_size)
        self.attention_scale = math.sqrt(self.head_dim)
        
        self.knowledge_gate = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Sigmoid()
        )
    
    def forward(self, 
                hidden_states: torch.Tensor,
                knowledge_weights: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_length, hidden_size = hidden_states.size()
        
        knowledge_proj = self.knowledge_projection(hidden_states)
        
        knowledge_weights_expanded = knowledge_weights.unsqueeze(-1).expand(-1, -1, hidden_size)
        
        gated_knowledge = knowledge_weights_expanded * knowledge_proj
        
        concat = torch.cat([hidden_states, gated_knowledge], dim=-1)
        gate = self.knowledge_gate(concat)
        
        enhanced_hidden = gate * gated_knowledge + (1 - gate) * hidden_states
        
        knowledge_attention_scores = self._compute_knowledge_attention(
            enhanced_hidden, knowledge_weights
        )
        
        if attention_mask is not None:
            if attention_mask.dim() == 2:
                attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
            knowledge_attention_scores = knowledge_attention_scores.masked_fill(
                attention_mask == 0, -1e9
            )
        
        knowledge_attention_probs = F.softmax(knowledge_attention_scores, dim=-1)
        
        return enhanced_hidden, knowledge_attention_probs
    
    def _compute_knowledge_attention(self, 
                                      hidden_states: torch.Tensor,
                                      knowledge_weights: torch.Tensor) -> torch.Tensor:
        batch_size, seq_length, hidden_size = hidden_states.size()
        
        Q = hidden_states.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        K = hidden_states.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        
        attention_scores = torch.matmul(Q, K.transpose(-1, -2)) / self.attention_scale
        
        knowledge_matrix = knowledge_weights.unsqueeze(2) * knowledge_weights.unsqueeze(1)
        knowledge_matrix = knowledge_matrix.unsqueeze(1)
        knowledge_matrix = knowledge_matrix.expand(-1, self.num_heads, -1, -1)
        
        enhanced_scores = attention_scores + knowledge_matrix * 0.5
        
        return enhanced_scores


class KnowledgeEnhancedAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, 
                 max_seq_length: int = 128, dropout_rate: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.max_seq_length = max_seq_length
        
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        
        self.knowledge_attention_mask = KnowledgeAttentionMask(
            hidden_size, num_heads, max_seq_length
        )
        
        self.dropout = nn.Dropout(dropout_rate)
        self.layer_norm = nn.LayerNorm(hidden_size)
        
        self.knowledge_fusion = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size)
        )
    
    def forward(self, 
                hidden_states: torch.Tensor,
                knowledge_weights: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        residual = hidden_states
        
        enhanced_hidden, knowledge_attention_probs = self.knowledge_attention_mask(
            hidden_states, knowledge_weights, attention_mask
        )
        
        Q = self.q_proj(enhanced_hidden)
        K = self.k_proj(enhanced_hidden)
        V = self.v_proj(enhanced_hidden)
        
        batch_size = Q.size(0)
        seq_length = Q.size(1)
        
        Q = Q.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        
        attention_scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.head_dim)
        
        attention_scores = attention_scores + torch.log(knowledge_attention_probs + 1e-9)
        
        if attention_mask is not None:
            if attention_mask.dim() == 2:
                attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
            attention_scores = attention_scores.masked_fill(attention_mask == 0, -1e9)
        
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        
        attention_output = torch.matmul(attention_probs, V)
        attention_output = attention_output.transpose(1, 2).contiguous()
        attention_output = attention_output.view(batch_size, seq_length, self.hidden_size)
        
        attention_output = self.out_proj(attention_output)
        attention_output = self.dropout(attention_output)
        
        output = self.layer_norm(residual + attention_output)
        
        return output, attention_probs


class KnowledgeEnhancedBertLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.intermediate_size = config.intermediate_size
        
        self.attention = KnowledgeEnhancedAttention(
            hidden_size=self.hidden_size,
            num_heads=self.num_attention_heads,
            dropout_rate=config.attention_probs_dropout_prob
        )
        
        self.intermediate = nn.Linear(self.hidden_size, self.intermediate_size)
        self.output = nn.Linear(self.intermediate_size, self.hidden_size)
        self.layer_norm = nn.LayerNorm(self.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
        self.activation = F.gelu
    
    def forward(self, 
                hidden_states: torch.Tensor,
                knowledge_weights: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        attention_output, attention_probs = self.attention(
            hidden_states, knowledge_weights, attention_mask
        )
        
        intermediate_output = self.intermediate(attention_output)
        intermediate_output = self.activation(intermediate_output)
        
        layer_output = self.output(intermediate_output)
        layer_output = self.dropout(layer_output)
        layer_output = self.layer_norm(attention_output + layer_output)
        
        return layer_output, attention_probs


class KnowledgeEnhancedBertModel(BertPreTrainedModel):
    def __init__(self, config, knowledge_graph: Optional[KnowledgeGraph] = None):
        super().__init__(config)
        self.config = config
        self.knowledge_graph = knowledge_graph if knowledge_graph else KnowledgeGraph()
        
        self.bert = BertModel(config)
        
        self.knowledge_enhanced_layers = nn.ModuleList([
            KnowledgeEnhancedBertLayer(config) 
            for _ in range(min(3, config.num_hidden_layers))
        ])
        
        self.knowledge_integration = nn.Sequential(
            nn.Linear(config.hidden_size + 1, config.hidden_size),
            nn.Tanh(),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.hidden_size, config.hidden_size)
        )
        
        self.init_weights()
    
    def forward(self,
                input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                token_type_ids: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.Tensor] = None,
                head_mask: Optional[torch.Tensor] = None,
                inputs_embeds: Optional[torch.Tensor] = None,
                knowledge_weights: Optional[torch.Tensor] = None,
                output_attentions: Optional[bool] = None,
                output_hidden_states: Optional[bool] = None,
                texts: Optional[List[str]] = None) -> Dict[str, Any]:
        
        if knowledge_weights is None and texts is not None:
            knowledge_weights = self._build_knowledge_weights_from_texts(
                texts, input_ids.size(1)
            ).to(input_ids.device)
        elif knowledge_weights is None:
            batch_size, seq_length = input_ids.size() if input_ids is not None else (1, 128)
            knowledge_weights = torch.zeros(batch_size, seq_length).to(self.device)
        
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=True,
            output_hidden_states=True
        )
        
        sequence_output = outputs.last_hidden_state
        all_hidden_states = outputs.hidden_states
        all_attentions = outputs.attentions
        
        knowledge_attentions = []
        
        for i, layer in enumerate(self.knowledge_enhanced_layers):
            if i < len(all_hidden_states):
                hidden_state = all_hidden_states[i + 1]
                sequence_output, attention_probs = layer(
                    hidden_state, knowledge_weights, attention_mask
                )
                knowledge_attentions.append(attention_probs)
        
        knowledge_weights_expanded = knowledge_weights.unsqueeze(-1)
        concat_output = torch.cat([sequence_output, knowledge_weights_expanded], dim=-1)
        enhanced_output = self.knowledge_integration(concat_output)
        
        return {
            'last_hidden_state': enhanced_output,
            'pooler_output': enhanced_output[:, 0, :],
            'sequence_output': sequence_output,
            'knowledge_weights': knowledge_weights,
            'knowledge_attentions': knowledge_attentions,
            'hidden_states': all_hidden_states,
            'attentions': all_attentions,
            'bert_outputs': outputs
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


class KnowledgeEnhancedSentimentModel(BertPreTrainedModel):
    def __init__(self, config, num_labels: int = 3, 
                 knowledge_graph: Optional[KnowledgeGraph] = None):
        super().__init__(config)
        self.num_labels = num_labels
        self.config = config
        
        self.knowledge_enhanced_bert = KnowledgeEnhancedBertModel(config, knowledge_graph)
        
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
        self.aspect_sentiment_classifier = nn.Sequential(
            nn.Linear(config.hidden_size * 2, config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.hidden_size, num_labels)
        )
        
        self.aspect_attention = nn.MultiheadAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_attention_heads,
            dropout=config.attention_probs_dropout_prob,
            batch_first=True
        )
        
        self.init_weights()
    
    def forward(self,
                input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                token_type_ids: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.Tensor] = None,
                head_mask: Optional[torch.Tensor] = None,
                inputs_embeds: Optional[torch.Tensor] = None,
                knowledge_weights: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None,
                texts: Optional[List[str]] = None,
                output_attentions: Optional[bool] = None,
                output_hidden_states: Optional[bool] = None) -> Dict[str, Any]:
        
        bert_outputs = self.knowledge_enhanced_bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            knowledge_weights=knowledge_weights,
            texts=texts,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states
        )
        
        sequence_output = bert_outputs['sequence_output']
        pooler_output = bert_outputs['pooler_output']
        
        cls_output = sequence_output[:, 0, :]
        
        aspect_attention_output, aspect_attention_weights = self.aspect_attention(
            sequence_output, sequence_output, sequence_output,
            key_padding_mask=attention_mask == 0 if attention_mask is not None else None
        )
        
        aspect_pooled = aspect_attention_output[:, 0, :]
        
        concat_features = torch.cat([cls_output, aspect_pooled], dim=-1)
        concat_features = self.dropout(concat_features)
        
        logits = self.aspect_sentiment_classifier(concat_features)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            
            if labels.dim() == 2:
                batch_size = labels.size(0)
                active_logits_list = []
                active_labels_list = []
                
                for i in range(batch_size):
                    sample_labels = labels[i]
                    valid_mask = sample_labels != -100
                    valid_sample_labels = sample_labels[valid_mask]
                    
                    if len(valid_sample_labels) > 0:
                        sample_logits = logits[i].unsqueeze(0)
                        num_valid = len(valid_sample_labels)
                        expanded_logits = sample_logits.repeat(num_valid, 1)
                        
                        active_logits_list.append(expanded_logits)
                        active_labels_list.append(valid_sample_labels)
                
                if active_logits_list:
                    active_logits = torch.cat(active_logits_list, dim=0)
                    active_labels = torch.cat(active_labels_list, dim=0)
                    loss = loss_fct(active_logits, active_labels)
                else:
                    loss = torch.tensor(0.0, device=logits.device)
            else:
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
        
        return {
            'loss': loss,
            'logits': logits,
            'hidden_states': bert_outputs['hidden_states'],
            'attentions': bert_outputs['attentions'],
            'knowledge_weights': bert_outputs['knowledge_weights'],
            'knowledge_attentions': bert_outputs['knowledge_attentions'],
            'aspect_attention_weights': aspect_attention_weights
        }
    
    def predict_sentiment(self,
                           input_ids: torch.Tensor,
                           attention_mask: torch.Tensor,
                           token_type_ids: Optional[torch.Tensor] = None,
                           knowledge_weights: Optional[torch.Tensor] = None,
                           texts: Optional[List[str]] = None) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            outputs = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                knowledge_weights=knowledge_weights,
                texts=texts
            )
            return torch.argmax(outputs['logits'], dim=-1)
