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


class MultiTokenPhiWithNovelties(nn.Module):
    """
    ✅ ALL 4 NOVELTIES INCLUDED:
    
    1. Multi-Scale Token Generation: Tokens at different semantic levels
    2. Cross-Attention Fusion: Tokens attend to image features
    3. Diversity Loss: Encourages different tokens (helps hard negatives)
    4. Prompt Ensemble Ready: Generates rich, diverse tokens
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, 
                 dropout: float, num_tokens: int = 3):
        super().__init__()
        self.num_tokens = num_tokens
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        
        # === NOVELTY 1: Multi-Scale Token Generation ===
        # Global token (coarse semantics)
        self.global_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        
        # Local token encoders (fine-grained details)
        self.local_encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout * 0.3),  # Less dropout for diversity
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            ) for _ in range(num_tokens - 1)
        ])
        
        # === NOVELTY 2: Cross-Attention Fusion ===
        # Self-attention among tokens
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        self.self_attn_norm = nn.LayerNorm(hidden_dim)
        
        # Cross-attention: tokens ← image features
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        self.cross_attn_norm = nn.LayerNorm(hidden_dim)
        
        # Image feature projection for cross-attention
        self.image_proj = nn.Linear(input_dim, hidden_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        
        # Final projection to CLIP embedding space
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        
        # === NOVELTY 4: Prompt Ensemble Support ===
        # Positional embeddings for token positions
        self.position_embeddings = nn.Parameter(torch.randn(num_tokens, hidden_dim) * 0.02)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, image_features):
        """
        Args:
            image_features: [B, input_dim] from CLIP image encoder
        
        Returns:
            tokens: [B, num_tokens, output_dim] - Multiple pseudo-tokens
        """
        batch_size = image_features.size(0)
        
        # === STEP 1: Multi-Scale Token Generation ===
        global_token = self.global_encoder(image_features)  # [B, hidden_dim]
        
        local_tokens = [encoder(image_features) for encoder in self.local_encoders]  # List of [B, hidden_dim]
        
        # Stack all tokens
        all_tokens = torch.stack([global_token] + local_tokens, dim=1)  # [B, num_tokens, hidden_dim]
        
        # Add positional embeddings
        all_tokens = all_tokens + self.position_embeddings.unsqueeze(0)
        
        # === STEP 2: Self-Attention Among Tokens ===
        attn_output, _ = self.self_attn(all_tokens, all_tokens, all_tokens)
        all_tokens = self.self_attn_norm(all_tokens + attn_output)  # Residual
        
        # === STEP 3: Cross-Attention with Image Features ===
        image_hidden = self.image_proj(image_features).unsqueeze(1)  # [B, 1, hidden_dim]
        
        cross_output, _ = self.cross_attn(
            query=all_tokens,
            key=image_hidden,
            value=image_hidden
        )
        all_tokens = self.cross_attn_norm(all_tokens + cross_output)  # Residual
        
        # === STEP 4: Feed-Forward Refinement ===
        ffn_output = self.ffn(all_tokens)
        all_tokens = self.ffn_norm(all_tokens + ffn_output)  # Residual
        
        # === STEP 5: Project to CLIP Embedding Space ===
        final_tokens = self.output_proj(all_tokens)  # [B, num_tokens, output_dim]
        
        # L2 normalize (CLIP embeddings are normalized)
        final_tokens = F.normalize(final_tokens, dim=-1, p=2)
        
        return final_tokens
    
    def compute_diversity_loss(self, tokens):
        """
        === NOVELTY 3: Diversity Loss ===
        Encourages tokens to be different from each other.
        This helps with hard negative mining by ensuring tokens capture different aspects.
        
        Args:
            tokens: [B, num_tokens, output_dim]
        
        Returns:
            diversity_loss: scalar
        """
        # Normalize tokens
        tokens_norm = F.normalize(tokens, dim=-1, p=2)
        
        # Compute pairwise similarity matrix
        # [B, num_tokens, output_dim] @ [B, output_dim, num_tokens] = [B, num_tokens, num_tokens]
        sim_matrix = torch.bmm(tokens_norm, tokens_norm.transpose(1, 2))
        
        # Mask out diagonal (self-similarity = 1)
        batch_size, num_tokens, _ = sim_matrix.shape
        mask = ~torch.eye(num_tokens, dtype=torch.bool, device=tokens.device)
        mask = mask.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Extract off-diagonal similarities
        off_diag_sim = sim_matrix[mask].reshape(batch_size, num_tokens, num_tokens - 1)
        
        # Loss: penalize high similarity between different tokens
        diversity_loss = off_diag_sim.abs().mean()
        
        return diversity_loss


def create_phi(input_dim: int, hidden_dim: int, output_dim: int, dropout: float,
               phi_type: str = 'original', num_tokens: int = 1):
    """
    Factory function to create Phi models.
    
    Args:
        phi_type: 'original' or 'multi_token'
        num_tokens: number of tokens for multi_token type
    """
    if phi_type == 'original':
        return Phi(input_dim, hidden_dim, output_dim, dropout)
    elif phi_type == 'multi_token':
        if num_tokens < 2:
            print(f"Warning: multi_token requires num_tokens >= 2, got {num_tokens}. Using 3.")
            num_tokens = 3
        return MultiTokenPhiWithNovelties(input_dim, hidden_dim, output_dim, dropout, num_tokens)
    else:
        raise ValueError(f"Unknown phi_type: {phi_type}")