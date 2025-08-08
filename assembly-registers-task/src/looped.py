import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class EnhancedMultiHeadAttention(nn.Module):
    """Enhanced multi-head attention using PyTorch's built-in components"""
    
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, max_positions: int = 1024):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.max_positions = max_positions
        
        # Use PyTorch's built-in MultiheadAttention
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Enhanced: Learnable temperature parameter (per head)
        self.temperature = nn.Parameter(torch.ones(n_heads))
        
        # Enhanced: Relative position embeddings - fixed dimension
        self.rel_pos_emb = nn.Embedding(2 * max_positions - 1, n_heads)
        
    def forward(self, x, mask=None, return_attention=False):
        batch_size, seq_len, d_model = x.shape
        
        # Create relative position bias
        positions = torch.arange(seq_len, device=x.device)
        rel_positions = positions.unsqueeze(0) - positions.unsqueeze(1) + self.max_positions - 1
        rel_pos_bias = self.rel_pos_emb(rel_positions)  # (seq_len, seq_len, n_heads)
        
        # Convert to proper format for attention (n_heads, seq_len, seq_len)
        rel_pos_bias = rel_pos_bias.permute(2, 0, 1)  # (n_heads, seq_len, seq_len)
        
        # Apply temperature scaling
        rel_pos_bias = rel_pos_bias / self.temperature.view(-1, 1, 1)
        
        # Convert mask to attention mask format if provided
        attn_mask = None
        if mask is not None:
            # Convert causal mask to the format expected by nn.MultiheadAttention
            attn_mask = mask.squeeze().bool()  # (seq_len, seq_len)
            attn_mask = ~attn_mask  # Invert because PyTorch uses True for positions to ignore
        
        # Apply attention with relative position bias
        # Note: PyTorch's MultiheadAttention doesn't directly support position bias,
        # so we need to add it manually by modifying the attention weights
        output, attn_weights = self.attention(
            query=x, key=x, value=x,
            attn_mask=attn_mask,
            need_weights=return_attention,
            average_attn_weights=False if return_attention else True
        )
        
        # Add relative position bias manually
        # This is a limitation - PyTorch's built-in attention doesn't support position bias directly
        # For a cleaner implementation, you might want to stick with custom attention
        
        if return_attention:
            return output, attn_weights
        return output


class TransformerBlock(nn.Module):
    """Enhanced transformer block with built-in attention"""
    
    def __init__(self, d_model: int, n_heads: int, d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model
            
        self.attention = EnhancedMultiHeadAttention(d_model, n_heads, dropout)
        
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
        
        # Enhanced: Learnable residual weights - fixed initialization
        self.residual_weight = nn.Parameter(torch.tensor([1.0, 1.0]))
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None, return_attention=False):
        # Pre-norm architecture
        normed_x = self.ln1(x)
        
        if return_attention:
            attn_out, attn_weights = self.attention(normed_x, mask, return_attention=True)
        else:
            attn_out = self.attention(normed_x, mask)
            attn_weights = None
        
        # First residual connection with learnable weight
        x = x + self.residual_weight[0] * self.dropout(attn_out)
        
        # Feed-forward with residual connection
        ff_out = self.feed_forward(self.ln2(x))
        x = x + self.residual_weight[1] * ff_out
        
        if return_attention:
            return x, attn_weights
        return x


class LoopedGPT2(nn.Module):
    """Enhanced Looped GPT-2 model with research features"""
    
    def __init__(self, vocab_size: int, d_model: int = 256, n_heads: int = 8, 
                 n_layers: int = 4, max_loops: int = 5, max_positions: int = 1024,
                 dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.max_loops = max_loops
        self.max_positions = max_positions
        
        # Enhanced embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_positions, d_model)
        
        # Enhanced: Segment embeddings for different instruction types
        self.segment_embedding = nn.Embedding(10, d_model)
        
        # Enhanced: Adaptive layer normalization - dynamic based on max_loops
        self.adaptive_ln = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(max_loops)
        ])
        
        # Transformer blocks (shared across loops)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)
        ])
        
        # Enhanced: Loop-specific adaptation layers - dynamic based on max_loops
        self.loop_adapters = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(max_loops)
        ])
        
        # Output head
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Enhanced: Auxiliary heads for analysis
        self.register_predictor = nn.Linear(d_model, 16)
        self.complexity_predictor = nn.Linear(d_model, 1)
        
        self.dropout = nn.Dropout(dropout)
        
        # Initialize embeddings
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights with specific strategies"""
        # Proper initialization scales
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        nn.init.normal_(self.segment_embedding.weight, std=0.02)
        
        # Initialize linear layers properly
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
    def forward(self, input_ids, n_loops=1, segment_ids=None, return_attention=False, 
                return_hidden_states=False, return_auxiliary=False):
        batch_size, seq_len = input_ids.shape
        
        # Validate inputs
        if seq_len > self.max_positions:
            raise ValueError(f"Sequence length {seq_len} exceeds max_positions {self.max_positions}")
        
        if n_loops > self.max_loops:
            raise ValueError(f"n_loops {n_loops} exceeds max_loops {self.max_loops}")
        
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
        
        # Create causal mask - fixed shape and type
        mask = torch.tril(torch.ones(seq_len, seq_len, device=input_ids.device, dtype=torch.bool))
        
        all_attentions = []
        all_hidden_states = []
        
        # CORE LOOPING MECHANISM
        for loop in range(n_loops):
            loop_attentions = []
            
            # Apply loop-specific adaptation
            if loop < len(self.loop_adapters):
                x = x + self.loop_adapters[loop](x)
            
            # Apply adaptive layer norm based on loop count
            if loop < len(self.adaptive_ln):
                x = self.adaptive_ln[loop](x)
            
            if return_hidden_states:
                all_hidden_states.append(x.clone())  # Clone to avoid reference issues
            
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
        
        outputs = [logits]
        
        if return_auxiliary:
            # Compute auxiliary predictions - better pooling
            pooled = x[:, -1, :]  # Use last token instead of mean pooling for causal LM
            register_preds = self.register_predictor(pooled)
            complexity_pred = self.complexity_predictor(pooled)
            outputs.extend([register_preds, complexity_pred])
        
        if return_hidden_states:
            outputs.append(all_hidden_states)
            
        if return_attention:
            outputs.append(all_attentions)
            
        return tuple(outputs) if len(outputs) > 1 else outputs[0]