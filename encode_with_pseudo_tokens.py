import torch
from clip.model import CLIP


def encode_with_pseudo_tokens(clip_model: CLIP, text: torch.Tensor, pseudo_tokens: torch.Tensor,
                              num_tokens=1) -> torch.Tensor:
    """
    FIXED: Use the CLIP model to encode a text with pseudo tokens.
    It replaces the word embedding of $ with the pseudo tokens for each element in the batch.
    Based on the original implementation of the CLIP model:
    https://github.com/openai/CLIP/blob/main/clip/model.py
    
    FIXES:
    - Proper multi-token indexing
    - Correct shape handling
    - Better error checking
    - Fixed ln_final call (line 59)
    """
    batch_size = text.shape[0]
    seq_len = text.shape[1]
    
    # Get token embeddings
    x = clip_model.token_embedding(text).type(clip_model.dtype)  # [batch_size, seq_len, d_model]
    
    # Normalize pseudo_tokens shape
    if len(pseudo_tokens.shape) == 2:  # [batch_size, dim] - single token
        pseudo_tokens = pseudo_tokens.unsqueeze(1)  # [batch_size, 1, dim]
        actual_num_tokens = 1
    elif len(pseudo_tokens.shape) == 3:  # [batch_size, num_tokens, dim]
        actual_num_tokens = pseudo_tokens.shape[1]
    else:
        raise ValueError(f"Invalid pseudo_tokens shape: {pseudo_tokens.shape}")
    
    # Find $ token positions (259 is the token ID for $)
    dollar_mask = (text == 259)  # [batch_size, seq_len]
    
    # Replace $ with pseudo tokens for each batch element
    for b in range(batch_size):
        dollar_positions = torch.where(dollar_mask[b])[0]
        
        if len(dollar_positions) == 0:
            continue  # No $ token in this sample
        
        # Use the first $ occurrence
        start_pos = dollar_positions[0].item()
        
        # Calculate end position (ensure we don't overflow sequence)
        end_pos = min(start_pos + actual_num_tokens, seq_len)
        tokens_to_insert = end_pos - start_pos
        
        # Replace the tokens
        if tokens_to_insert > 0:
            x[b, start_pos:end_pos] = pseudo_tokens[b, :tokens_to_insert].to(x.dtype)
    
    # Standard CLIP text encoding
    x = x + clip_model.positional_embedding.type(clip_model.dtype)
    x = x.permute(1, 0, 2)  # NLD -> LND
    x = clip_model.transformer(x)
    x = x.permute(1, 0, 2)  # LND -> NLD
    
    # FIX: Use clip_model.ln_final, not x.ln_final
    x = clip_model.ln_final(x).type(clip_model.dtype)
    
    # Take features from the eot embedding (eot_token is the highest number in each sequence)
    x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ clip_model.text_projection
    
    return x