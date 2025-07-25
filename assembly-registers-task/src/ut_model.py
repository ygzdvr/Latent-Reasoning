import torch
import torch.nn as nn
from transformers import GPT2Model, GPT2Config
import torch.nn.functional as F
from typing import Optional, Tuple
import random

import torch
import torch.nn as nn
from transformers import GPT2Model, GPT2Config
import torch.nn.functional as F
from typing import Optional, Tuple
import random

class GeneralTransformerModel(nn.Module):
    def __init__(self, n_dims, n_positions, n_embd=128, n_layer=12, n_head=4, linear_embedding=False):
        super(GeneralTransformerModel, self).__init__()
        configuration = GPT2Config(
            n_positions=n_positions,
            n_embd=n_embd,
            n_layer=n_layer,
            n_head=n_head,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            use_cache=False,
        )
        self.name = f"gpt2_embd={n_embd}_layer={n_layer}_head={n_head}"
        self.n_positions = n_positions
        self.n_dims = n_dims
        if linear_embedding:
            self._read_in = nn.Linear(n_dims, n_embd)
        else:
            self._read_in = nn.Embedding(n_dims, n_embd)
        self._backbone = GPT2Model(configuration)
        self._read_out = nn.Linear(n_embd, n_dims)

    def forward_no_position(self, zs, attention_mask=None):
        embeds = self._read_in(zs)
        output = self._backbone(inputs_embeds=embeds, attention_mask=attention_mask).last_hidden_state
        prediction = self._read_out(output)
        return prediction
    
    def forward_single(self, embeds, attention_mask=None):
        output = self._backbone(inputs_embeds=embeds, attention_mask=attention_mask).last_hidden_state
        return output
    
    def looped_forward(self, zs, horizon, attention_mask=None):
        # input injection
        zs = self._read_in(zs)
        output = torch.zeros_like(zs).to(zs.device)
        output_list = []
        for i in range(horizon):
            output = self.forward_single(output+zs, attention_mask)
            output_list.append(self._read_out(output).clone())
        return output_list
    
    def looped_forward_without(self, zs, horizon, attention_mask=None):
        # no injection
        output = self._read_in(zs)
        output_list = []
        for i in range(horizon):
            output = self.forward_single(output, attention_mask)
            output_list.append(self._read_out(output).clone())
        return output_list


class LoopedGPT(nn.Module):
    """
    Simple wrapper to make GeneralTransformerModel work with standard training script.
    """
    
    def __init__(self, config):
        super(LoopedGPT, self).__init__()
        
        # Extract config values
        self.vocab_size = config.vocab_size
        self.pad_token_id = getattr(config, 'pad_token_id', 0)
        
        # Looping parameters with defaults
        self.max_loops = getattr(config, 'max_loops', 8)
        self.min_loops = getattr(config, 'min_loops', 1)
        self.use_input_injection = getattr(config, 'use_input_injection', False)
        self.fixed_loops = getattr(config, 'fixed_loops', 4)
        
        # Create the underlying model
        self.model = GeneralTransformerModel(
            n_dims=self.vocab_size,  # n_dims = vocab_size for token prediction
            n_positions=config.block_size,
            n_embd=config.d_model,    # Your config uses d_model, not n_embd
            n_layer=config.n_layers,  # Your config uses n_layers, not n_layer
            n_head=config.n_heads,    # Your config uses n_heads, not n_head
            linear_embedding=False  # Use embedding for tokens
        )
        
        # For clarity: the _read_out layer IS the lm_head
        self.lm_head = self.model._read_out
    
    def get_num_loops(self):
        """Sample number of loops during training."""
        if self.training:
            return random.randint(self.min_loops, self.max_loops)
        else:
            return self.fixed_loops
    
    def forward(self, input_ids, labels=None, attention_mask=None):
        """
        Forward pass compatible with training script.
        
        Args:
            input_ids: [batch_size, seq_len] - the input tokens (already shifted by training script)
            labels: [batch_size, seq_len] - the target tokens (from create_loss_mask)
            attention_mask: [batch_size, seq_len] (optional)
            
        Returns:
            logits: [batch_size, seq_len, vocab_size] - predictions for each position
            loss: scalar loss if labels provided
        """
        num_loops = self.get_num_loops()
        
        # Run looped forward pass
        if self.use_input_injection:
            outputs = self.model.looped_forward(input_ids, num_loops, attention_mask)
        else:
            outputs = self.model.looped_forward_without(input_ids, num_loops, attention_mask)
        
        # Get final output (this already went through lm_head/_read_out in looped_forward)
        logits = outputs[-1]  # [batch_size, seq_len, vocab_size]
        
        # Loss calculation - exactly matching your training script expectation
        loss = None
        if labels is not None:
            # Labels are already properly masked by create_loss_mask function
            # Just compute cross entropy on flattened tensors
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),  # [batch_size * seq_len, vocab_size]
                labels.view(-1),                   # [batch_size * seq_len]
                ignore_index=-1
            )
        
        return logits, loss


def build_general_model(conf, y_dim=1):
    """Factory function for compatibility."""
    if conf.family == "gpt2":
        model = GeneralTransformerModel(
            n_dims=conf.n_dims,
            n_positions=conf.n_positions,
            n_embd=conf.n_embd,
            n_layer=conf.n_layer,
            n_head=conf.n_head,
            linear_embedding=conf.linear_embedding,
        )
    else:
        raise NotImplementedError
    return model