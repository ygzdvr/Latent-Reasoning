import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Model, GPT2Config
import random

# Assuming ModelArgs is defined in src.configs
from src.configs import ModelArgs

class LoopedGPT(nn.Module):
    """
    A Looped Transformer model adapted for Next-Token Prediction (NTP).

    This model wraps a GPT-2 backbone and performs a random number of
    recurrent loops on the input sequence before generating logits.
    The number of loops is chosen randomly for each forward pass.
    """
    def __init__(self, model_cfg: ModelArgs, **kwargs):
        super(LoopedGPT, self).__init__()
        
        # GPT-2 model configuration, now built from the config object
        configuration = GPT2Config(
            n_positions=model_cfg.n_positions,
            n_embd=model_cfg.d_model,
            n_layer=model_cfg.n_layers,
            n_head=model_cfg.n_heads,
            resid_pdrop=model_cfg.dropout_rate,
            embd_pdrop=model_cfg.dropout_rate,
            attn_pdrop=model_cfg.dropout_rate,
            use_cache=False,
            # Set the vocab size from the config object
            vocab_size=model_cfg.vocab_size
        )
        
        # Store loop and injection settings from the config
        self.input_injection = model_cfg.use_input_injection
        self.min_loops = model_cfg.min_loops
        self.max_loops = model_cfg.max_loops
        
        # The backbone is a standard GPT2Model
        self._backbone = GPT2Model(configuration)
        
        # The lm_head projects the backbone's output to the vocabulary space.
        # It shares weights with the token embeddings, a common practice.
        self.lm_head = nn.Linear(model_cfg.d_model, model_cfg.vocab_size, bias=False)
        self.lm_head.weight = self._backbone.wte.weight


    def forward(self, idx, targets=None, attention_mask=None, num_loops_for_val=0):
        """
        Performs a forward pass with a random number of loops.

        Args:
            idx (torch.Tensor): Input token indices.
            targets (torch.Tensor, optional): Target token indices for loss calculation.
            attention_mask (torch.Tensor, optional): The attention mask.

        Returns:
            tuple: A tuple containing logits and the calculated loss.
        """
        device = idx.device
        batch_size, seq_len = idx.size()

        # 1. Get token embeddings from the backbone's embedding layer
        token_embeds = self._backbone.wte(idx)
        
        # 2. ✅ ADD POSITIONAL ENCODING
        # Create position IDs (0, 1, 2, ..., seq_len-1)
        position_ids = torch.arange(0, seq_len, dtype=torch.long, device=device).unsqueeze(0)
        # Get position embeddings from the backbone's position embedding layer
        position_embeds = self._backbone.wpe(position_ids)
        # Add token and position embeddings to get the final input embeddings
        initial_embeds = token_embeds + position_embeds

        # 3. Initialize the recurrent state based on the mode
        if self.input_injection:
            output_embeds = torch.zeros_like(initial_embeds)
        else:
            output_embeds = initial_embeds
        
        # 4. Determine the number of loops for this batch randomly
        n_loops = random.randint(self.min_loops, self.max_loops)

        # Optional: use a fixed number of loops for deterministic validation
        if num_loops_for_val > 0:
            n_loops = num_loops_for_val
            
        # 5. Perform the recurrent loops
        for _ in range(n_loops):
            if self.input_injection:
                input_for_this_loop = output_embeds + initial_embeds
            else:
                input_for_this_loop = output_embeds
            
            # The backbone processes the full sequence at once
            output_embeds = self._backbone(inputs_embeds=input_for_this_loop,
                                           attention_mask=attention_mask).last_hidden_state

        # 6. Final projection to logits
        logits = self.lm_head(output_embeds)
        
        # 7. Calculate NTP loss if targets are provided
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
            
        return logits, loss