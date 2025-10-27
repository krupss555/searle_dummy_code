import torch
from clip.model import CLIP


def encode_with_pseudo_tokens(clip_model: CLIP, text: torch.Tensor, pseudo_tokens: torch.Tensor,
                              num_tokens: int = 1) -> torch.Tensor:
    """
    FIXED MULTI-TOKEN IMPLEMENTATION
    
    CRITICAL: Multiple tokens are placed SEQUENTIALLY at multiple $ positions,
    NOT averaged into one position!
    
    Example with 3 tokens:
        Text: "a photo of $ $ $ that is red"
        Token[0] → replaces first $
        Token[1] → replaces second $  
        Token[2] → replaces third $
    
    This allows tokens to work TOGETHER in CLIP's transformer.
    """
    batch_size = text.shape[0]
    seq_len = text.shape[1]
    
    # Get token embeddings
    x = clip_model.token_embedding(text).type(clip_model.dtype)  # [B, seq_len, dim]
    
    # Normalize pseudo_tokens shape
    if len(pseudo_tokens.shape) == 2:  # [B, dim] - single token
        pseudo_tokens = pseudo_tokens.unsqueeze(1)  # [B, 1, dim]
        actual_num_tokens = 1
    elif len(pseudo_tokens.shape) == 3:  # [B, num_tokens, dim]
        actual_num_tokens = pseudo_tokens.shape[1]
    else:
        raise ValueError(f"Invalid pseudo_tokens shape: {pseudo_tokens.shape}")
    
    # Verify num_tokens matches
    if num_tokens != actual_num_tokens:
        print(f"Warning: num_tokens={num_tokens} but pseudo_tokens has {actual_num_tokens} tokens")
    
    # Find $ token positions (259 is $ in CLIP vocab)
    dollar_mask = (text == 259)  # [B, seq_len]
    
    # === CRITICAL: Replace EACH $ with its corresponding token ===
    for b in range(batch_size):
        dollar_positions = torch.where(dollar_mask[b])[0]
        
        if len(dollar_positions) == 0:
            continue  # No $ in this sample
        
        # Replace up to actual_num_tokens $ symbols
        num_to_replace = min(len(dollar_positions), actual_num_tokens)
        
        for token_idx in range(num_to_replace):
            pos = dollar_positions[token_idx].item()
            x[b, pos] = pseudo_tokens[b, token_idx].to(x.dtype)
    
    # Standard CLIP encoding
    x = x + clip_model.positional_embedding.type(clip_model.dtype)
    x = x.permute(1, 0, 2)  # NLD -> LND
    x = clip_model.transformer(x)
    x = x.permute(1, 0, 2)  # LND -> NLD
    x = clip_model.ln_final(x).type(clip_model.dtype)
    
    # Take features from EOT token
    x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ clip_model.text_projection
    
    return x


def create_multi_token_prompt(caption: str, num_tokens: int) -> str:
    """
    Create prompt with multiple $ placeholders for multi-token phi.
    
    Args:
        caption: "that is red"
        num_tokens: 3
    
    Returns:
        "a photo of $ $ $ that is red"
    """
    placeholders = " ".join(["$"] * num_tokens)
    return f"a photo of {placeholders} {caption}"