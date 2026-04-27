import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from transformers import BertModel, BertPreTrainedModel


class MeanPooling(nn.Module):
    def __init__(self):
        super(MeanPooling, self).__init__()
    
    def forward(self, last_hidden_state: torch.Tensor, 
                attention_mask: torch.Tensor) -> torch.Tensor:
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
        sum_mask = input_mask_expanded.sum(1)
        sum_mask = torch.clamp(sum_mask, min=1e-9)
        mean_embeddings = sum_embeddings / sum_mask
        return mean_embeddings


class MaxPooling(nn.Module):
    def __init__(self):
        super(MaxPooling, self).__init__()
    
    def forward(self, last_hidden_state: torch.Tensor, 
                attention_mask: torch.Tensor) -> torch.Tensor:
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        last_hidden_state[input_mask_expanded == 0] = -1e9
        max_embeddings = torch.max(last_hidden_state, 1)[0]
        return max_embeddings


class AttentionPooling(nn.Module):
    def __init__(self, hidden_size: int, attention_hidden_size: int = 128):
        super(AttentionPooling, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, attention_hidden_size),
            nn.Tanh(),
            nn.Linear(attention_hidden_size, 1)
        )
    
    def forward(self, last_hidden_state: torch.Tensor, 
                attention_mask: torch.Tensor) -> torch.Tensor:
        attn_weights = self.attention(last_hidden_state).squeeze(-1)
        
        attn_weights = attn_weights.masked_fill(attention_mask == 0, float('-inf'))
        attn_weights = F.softmax(attn_weights, dim=1)
        
        attn_weights_expanded = attn_weights.unsqueeze(-1)
        weighted_embeddings = last_hidden_state * attn_weights_expanded
        attention_embeddings = torch.sum(weighted_embeddings, dim=1)
        
        return attention_embeddings


class BertAspectSentimentModel(BertPreTrainedModel):
    def __init__(self, config, pooling_strategy: str = 'mean', 
                 attention_hidden_size: int = 128):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.pooling_strategy = pooling_strategy
        
        self.bert = BertModel(config)
        
        if pooling_strategy == 'mean':
            self.pooler = MeanPooling()
        elif pooling_strategy == 'max':
            self.pooler = MaxPooling()
        elif pooling_strategy == 'attention':
            self.pooler = AttentionPooling(
                config.hidden_size, 
                attention_hidden_size
            )
        else:
            raise ValueError(f"不支持的池化策略: {pooling_strategy}")
        
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        
        self.aspect_embedding = nn.Embedding(1, config.hidden_size)
        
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
        
        last_hidden_state = outputs.last_hidden_state
        
        pooled_output = self.pooler(last_hidden_state, attention_mask)
        pooled_output = self.dropout(pooled_output)
        
        logits = self.classifier(pooled_output)
        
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
            'hidden_states': outputs.hidden_states,
            'attentions': outputs.attentions,
            'pooled_output': pooled_output
        }
    
    def get_pooled_embeddings(self, input_ids: torch.Tensor, 
                               attention_mask: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            outputs = self.bert(
                input_ids,
                attention_mask=attention_mask,
                token_type_ids=None
            )
            
            last_hidden_state = outputs.last_hidden_state
            pooled_output = self.pooler(last_hidden_state, attention_mask)
            
            return pooled_output


class MultiAspectSentimentModel(nn.Module):
    def __init__(self, config: Dict, pooling_strategy: str = 'mean'):
        super(MultiAspectSentimentModel, self).__init__()
        
        model_name = config['model']['name']
        num_labels = config['model']['num_labels']
        hidden_size = config['model']['hidden_size']
        attention_hidden_size = config['pooling']['attention_hidden_size']
        
        from transformers import AutoConfig
        bert_config = AutoConfig.from_pretrained(model_name)
        bert_config.num_labels = num_labels
        
        self.bert_model = BertAspectSentimentModel.from_pretrained(
            model_name,
            config=bert_config,
            pooling_strategy=pooling_strategy,
            attention_hidden_size=attention_hidden_size
        )
        
        self.pooling_strategy = pooling_strategy
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                token_type_ids: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None) -> Dict:
        return self.bert_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels
        )
    
    def predict(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        with torch.no_grad():
            outputs = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
            logits = outputs['logits']
            predictions = torch.argmax(logits, dim=-1)
            return predictions
    
    def save_model(self, save_path: str):
        self.bert_model.save_pretrained(save_path)
    
    @classmethod
    def load_model(cls, load_path: str, config: Dict, pooling_strategy: str = 'mean'):
        from transformers import AutoConfig
        bert_config = AutoConfig.from_pretrained(load_path)
        
        model = cls(config, pooling_strategy)
        model.bert_model = BertAspectSentimentModel.from_pretrained(
            load_path,
            config=bert_config,
            pooling_strategy=pooling_strategy
        )
        
        return model
