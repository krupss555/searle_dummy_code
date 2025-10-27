# 1. FIXED encode_with_pseudo_tokens.py
import torch
import torch.nn.functional as F
from clip.model import CLIP


def encode_with_pseudo_tokens(clip_model: CLIP, text: torch.Tensor, pseudo_tokens: torch.Tensor,
                              num_tokens: int = 1) -> torch.Tensor:
    """
    ✅ CRITICAL FIX: Replace EACH $ with its corresponding token SEQUENTIALLY
    NOT average or reduce - let CLIP's transformer process all tokens together!
    
    Args:
        clip_model: CLIP model
        text: Tokenized text with $ placeholders [B, seq_len]
        pseudo_tokens: [B, num_tokens, dim] or [B, dim]
        num_tokens: Number of tokens per sample
    
    Returns:
        Text features [B, embedding_dim]
    """
    batch_size = text.shape[0]
    seq_len = text.shape[1]
    
    # Get token embeddings
    x = clip_model.token_embedding(text).type(clip_model.dtype)  # [B, seq_len, dim]
    
    # Normalize pseudo_tokens shape
    if len(pseudo_tokens.shape) == 2:  # [B, dim]
        pseudo_tokens = pseudo_tokens.unsqueeze(1)  # [B, 1, dim]
        actual_num_tokens = 1
    elif len(pseudo_tokens.shape) == 3:  # [B, num_tokens, dim]
        actual_num_tokens = pseudo_tokens.shape[1]
    else:
        raise ValueError(f"Invalid shape: {pseudo_tokens.shape}")
    
    # Find $ positions (259 is CLIP's $ token)
    dollar_mask = (text == 259)  # [B, seq_len]
    
    # === CRITICAL: Replace EACH $ with its corresponding token ===
    for b in range(batch_size):
        dollar_positions = torch.where(dollar_mask[b])[0]
        
        if len(dollar_positions) == 0:
            continue
        
        # Replace tokens sequentially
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