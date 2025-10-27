import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Phi(nn.Module):
    """Original baseline Phi (single token)"""
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.layers(x)


import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTokenPhiWithNovelties(nn.Module):
    """
    ✅ ALL 4 NOVELTIES WITH FIXES:
    1. Multi-Scale Token Generation
    2. Cross-Attention Fusion  
    3. STRONG Diversity Loss (prevents collapse!)
    4. Prompt Ensemble Ready
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, 
                 dropout: float, num_tokens: int = 3):
        super().__init__()
        self.num_tokens = num_tokens
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        
        # Global token encoder
        self.global_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        
        # Local token encoders (different initialization!)
        self.local_encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout * 0.3),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            ) for _ in range(num_tokens - 1)
        ])
        
        # Self-attention among tokens
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=8, dropout=dropout, batch_first=True
        )
        self.self_attn_norm = nn.LayerNorm(hidden_dim)
        
        # Cross-attention: tokens ← image
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=8, dropout=dropout, batch_first=True
        )
        self.cross_attn_norm = nn.LayerNorm(hidden_dim)
        
        # Image projection
        self.image_proj = nn.Linear(input_dim, hidden_dim)
        
        # Feed-forward
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        
        # Positional embeddings
        self.position_embeddings = nn.Parameter(torch.randn(num_tokens, hidden_dim) * 0.02)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, image_features):
        batch_size = image_features.size(0)
        
        # Step 1: Multi-scale token generation
        global_token = self.global_encoder(image_features)
        local_tokens = [enc(image_features) for enc in self.local_encoders]
        all_tokens = torch.stack([global_token] + local_tokens, dim=1)  # [B, K, H]
        all_tokens = all_tokens + self.position_embeddings.unsqueeze(0)
        
        # Step 2: Self-attention
        attn_out, _ = self.self_attn(all_tokens, all_tokens, all_tokens)
        all_tokens = self.self_attn_norm(all_tokens + attn_out)
        
        # Step 3: Cross-attention
        image_hidden = self.image_proj(image_features).unsqueeze(1)  # [B, 1, H]
        cross_out, _ = self.cross_attn(all_tokens, image_hidden, image_hidden)
        all_tokens = self.cross_attn_norm(all_tokens + cross_out)
        
        # Step 4: FFN
        ffn_out = self.ffn(all_tokens)
        all_tokens = self.ffn_norm(all_tokens + ffn_out)
        
        # Step 5: Project to CLIP space
        final_tokens = self.output_proj(all_tokens)  # [B, K, D]
        final_tokens = F.normalize(final_tokens, dim=-1, p=2)
        
        return final_tokens  # [B, num_tokens, embedding_dim]
    
    def compute_diversity_loss(self, tokens):
        """
        ✅ STRONG diversity loss - prevents token collapse!
        """
        tokens_norm = F.normalize(tokens, dim=-1, p=2)  # [B, K, D]
        
        # Pairwise similarity [B, K, K]
        sim_matrix = torch.bmm(tokens_norm, tokens_norm.transpose(1, 2))
        
        batch_size, num_tokens, _ = sim_matrix.shape
        
        # Off-diagonal mask
        mask = ~torch.eye(num_tokens, dtype=torch.bool, device=tokens.device)
        mask = mask.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Get off-diagonal similarities
        off_diag_sim = sim_matrix[mask].reshape(batch_size, num_tokens, num_tokens - 1)
        
        # ✅ STRONG loss: penalize ANY high similarity
        # Use squared similarity for stronger gradient
        diversity_loss = (off_diag_sim ** 2).mean()
        
        return diversity_loss


def create_phi(input_dim: int, hidden_dim: int, output_dim: int, dropout: float,
               phi_type: str = 'original', num_tokens: int = 1):
    if phi_type == 'multi_token':
        if num_tokens < 2:
            num_tokens = 3
        return MultiTokenPhiWithNovelties(input_dim, hidden_dim, output_dim, dropout, num_tokens)
    else:
        raise ValueError(f"Unknown phi_type: {phi_type}")
