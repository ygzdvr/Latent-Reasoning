import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism with enhanced features"""
    
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        
        assert d_model % n_heads == 0
        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        
        # Enhanced: Learnable temperature parameter
        self.temperature = nn.Parameter(torch.ones(n_heads))
        
        # Enhanced: Relative position embeddings - Fixed to output n_heads dimensions
        self.max_positions = 512
        self.rel_pos_emb = nn.Embedding(2 * self.max_positions - 1, n_heads)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None, return_attention=False):
        batch_size, seq_len, d_model = x.shape
        
        # Compute Q, K, V
        q = self.q_proj(x)  # (batch, seq_len, d_model)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1))
        
        # Add relative position bias
        positions = torch.arange(seq_len, device=x.device)
        rel_positions = positions.unsqueeze(0) - positions.unsqueeze(1) + self.max_positions - 1
        rel_pos_bias = self.rel_pos_emb(rel_positions)  # (seq_len, seq_len, n_heads)
        # Reshape to match scores: (batch_size, n_heads, seq_len, seq_len)
        rel_pos_bias = rel_pos_bias.permute(2, 0, 1).unsqueeze(0)  # (1, n_heads, seq_len, seq_len)
        scores = scores + rel_pos_bias
        
        # Apply temperature scaling per head
        scores = scores / (np.sqrt(self.d_head) * self.temperature.view(1, -1, 1, 1))
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)
        
        # Concatenate heads
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, d_model
        )
        
        output = self.out_proj(attn_output)
        
        if return_attention:
            return output, attn_weights
        return output


class TransformerBlock(nn.Module):
    """Enhanced transformer block with additional features"""
    
    def __init__(self, d_model: int, n_heads: int, d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model
            
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        
        # Enhanced: GLU variant for feed-forward
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff * 2),
            nn.GLU(dim=-1),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        
        # Enhanced: Learnable residual weights
        self.residual_weight = nn.Parameter(torch.ones(2))
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None, return_attention=False):
        # Self-attention with residual connection
        if return_attention:
            attn_out, attn_weights = self.attention(self.ln1(x), mask, return_attention=True)
            x = x * self.residual_weight[0] + self.dropout(attn_out)
        else:
            attn_out = self.attention(self.ln1(x), mask)
            x = x * self.residual_weight[0] + self.dropout(attn_out)
            attn_weights = None
        
        # Feed-forward with residual connection
        ff_out = self.feed_forward(self.ln2(x))
        x = x * self.residual_weight[1] + ff_out
        
        if return_attention:
            return x, attn_weights
        return x


class LoopedGPT2(nn.Module):
    """Enhanced Looped GPT-2 model with research features"""
    
    def __init__(self, vocab_size: int, d_model: int = 256, n_heads: int = 8, 
                 n_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        
        # Enhanced embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(1024, d_model)
        
        # Enhanced: Segment embeddings for different instruction types
        self.segment_embedding = nn.Embedding(10, d_model)
        
        # Enhanced: Adaptive layer normalization
        self.adaptive_ln = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(5)  # For different loop counts
        ])
        
        # Transformer blocks (shared across loops)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)
        ])
        
        # Enhanced: Loop-specific adaptation layers
        self.loop_adapters = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(5)
        ])
        
        # Output head
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Enhanced: Auxiliary heads for analysis
        self.register_predictor = nn.Linear(d_model, 16)  # Predict register states
        self.complexity_predictor = nn.Linear(d_model, 1)  # Predict task complexity
        
        self.dropout = nn.Dropout(dropout)
        
        # Initialize embeddings
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights with specific strategies"""
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        nn.init.normal_(self.segment_embedding.weight, std=0.02)
        
    def forward(self, input_ids, n_loops=1, segment_ids=None, return_attention=False, 
                return_hidden_states=False, return_auxiliary=False):
        batch_size, seq_len = input_ids.shape
        
        # Create position IDs
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        
        # Embeddings
        token_embeds = self.token_embedding(input_ids)
        position_embeds = self.position_embedding(position_ids)
        
        x = token_embeds + position_embeds
        
        # Add segment embeddings if provided
        if segment_ids is not None:
            segment_embeds = self.segment_embedding(segment_ids)
            x = x + segment_embeds
            
        x = self.dropout(x)
        
        # Causal mask for autoregressive generation
        mask = torch.tril(torch.ones(seq_len, seq_len, device=input_ids.device))
        mask = mask.unsqueeze(0).unsqueeze(0)
        
        all_attentions = []
        all_hidden_states = []
        
        # CORE LOOPING MECHANISM: Loop through the same transformer layers multiple times
        for loop in range(n_loops):
            loop_attentions = []
            
            # Apply loop-specific adaptation
            if loop < len(self.loop_adapters):
                x = x + self.loop_adapters[loop](x)
            
            # Apply adaptive layer norm based on loop count
            if loop < len(self.adaptive_ln):
                x = self.adaptive_ln[loop](x)
            
            if return_hidden_states:
                all_hidden_states.append(x)
            
            # Process through all transformer blocks in this loop iteration
            for layer in self.blocks:
                if return_attention:
                    x, attn_weights = layer(x, mask, return_attention=True)
                    loop_attentions.append(attn_weights)
                else:
                    x = layer(x, mask)
            
            if return_attention:
                all_attentions.append(loop_attentions)
        
        # Final layer norm and projection
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        outputs = (logits,)
        
        if return_auxiliary:
            # Compute auxiliary predictions
            pooled = x.mean(dim=1)  # Simple pooling
            register_preds = self.register_predictor(pooled)
            complexity_pred = self.complexity_predictor(pooled)
            outputs = outputs + (register_preds, complexity_pred)
        
        if return_hidden_states:
            outputs = outputs + (all_hidden_states,)
            
        if return_attention:
            outputs = outputs + (all_attentions,)
            
        return outputs if len(outputs) > 1 else outputs[0]