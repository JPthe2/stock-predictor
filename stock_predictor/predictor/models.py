"""
Implémentations simplifiées des 3 modèles de prédiction de séries temporelles.
- Informer  : Transformer avec attention ProbSparse
- Autoformer: Transformer avec Auto-Correlation
- PatchTST  : Transformer qui découpe la série en patches
"""
import torch
import torch.nn as nn
import math


# ─────────────────────────────────────────────
# Briques communes
# ─────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """Encodage positionnel standard (sinusoïdal)."""
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


# ─────────────────────────────────────────────
# 1. INFORMER
# ─────────────────────────────────────────────

class ProbSparseAttention(nn.Module):
    """
    Attention ProbSparse de l'Informer.
    Sélectionne les top-u requêtes les plus « importantes »
    pour réduire la complexité de O(L²) à O(L log L).
    """
    def __init__(self, d_model, n_heads, factor=5):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.factor = factor
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, L, _ = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.n_heads, self.d_k)
        Q, K, V = qkv[:,:,0], qkv[:,:,1], qkv[:,:,2]
        Q = Q.permute(0,2,1,3)   # (B, H, L, d_k)
        K = K.permute(0,2,1,3)
        V = V.permute(0,2,1,3)

        # Sélectionner top-u requêtes selon leur « énergie »
        u = max(1, int(self.factor * math.log(L + 1)))
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        # Importance de chaque requête = max score - mean score
        importance = scores.max(-1).values - scores.mean(-1)
        top_idx = importance.topk(min(u, L), dim=-1).indices   # (B, H, u)

        # Attention réduite sur les top-u requêtes
        Q_sparse = Q.gather(2, top_idx.unsqueeze(-1).expand(-1,-1,-1,self.d_k))
        scores_sparse = torch.matmul(Q_sparse, K.transpose(-2,-1)) / math.sqrt(self.d_k)
        attn = torch.softmax(scores_sparse, dim=-1)
        ctx = torch.matmul(attn, V)   # (B, H, u, d_k)

        # Remettre en place (valeurs non-sparses = mean(V))
        out = V.mean(2, keepdim=True).expand_as(Q)  # fallback = moyenne
        out = out.scatter(2, top_idx.unsqueeze(-1).expand_as(ctx), ctx)

        out = out.permute(0,2,1,3).reshape(B, L, -1)
        return self.out(out)


class InformerLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn  = ProbSparseAttention(d_model, n_heads)
        self.ff    = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm1(x + self.drop(self.attn(x)))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x


class Informer(nn.Module):
    """
    Informer : Transformer efficace pour longues séries temporelles.
    L'attention ProbSparse ne calcule que les interactions les plus utiles.
    """
    def __init__(self, input_len=60, pred_len=10, d_model=64, n_heads=4,
                 n_layers=2, d_ff=128, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_enc    = PositionalEncoding(d_model, max_len=input_len + 10)
        self.layers     = nn.ModuleList([InformerLayer(d_model, n_heads, d_ff, dropout)
                                         for _ in range(n_layers)])
        self.head       = nn.Linear(d_model, pred_len)

    def forward(self, x):
        # x : (B, input_len)
        x = x.unsqueeze(-1)                  # (B, L, 1)
        x = self.pos_enc(self.input_proj(x)) # (B, L, d_model)
        for layer in self.layers:
            x = layer(x)
        return self.head(x[:, -1, :])        # (B, pred_len)


# ─────────────────────────────────────────────
# 2. AUTOFORMER
# ─────────────────────────────────────────────

class SeriesDecomp(nn.Module):
    """
    Décomposition tendance/saisonnalité via moving-average.
    C'est le cœur de l'Autoformer.
    """
    def __init__(self, kernel_size=25):
        super().__init__()
        # padding pour conserver la longueur
        pad = kernel_size // 2
        self.avg = nn.AvgPool1d(kernel_size, stride=1, padding=pad)

    def forward(self, x):
        # x : (B, L, d)
        trend    = self.avg(x.permute(0,2,1)).permute(0,2,1)
        trend    = trend[:, :x.size(1), :]   # ajust longueur si nécessaire
        seasonal = x - trend
        return seasonal, trend


class AutoCorrelation(nn.Module):
    """
    Auto-Corrélation : remplace le self-attention par une corrélation
    circulaire dans le domaine fréquentiel → O(L log L).
    Capture la périodicité naturelle des séries financières.
    """
    def __init__(self, d_model, n_heads, top_k=3):
        super().__init__()
        self.n_heads = n_heads
        self.d_k     = d_model // n_heads
        self.top_k   = top_k
        self.qkv     = nn.Linear(d_model, 3 * d_model)
        self.out     = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, L, _ = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.n_heads, self.d_k)
        Q, K, V = [qkv[:,:,i].permute(0,2,1,3) for i in range(3)]

        # Corrélation via FFT
        Q_f = torch.fft.rfft(Q, dim=2)
        K_f = torch.fft.rfft(K, dim=2)
        corr = torch.fft.irfft(Q_f * K_f.conj(), n=L, dim=2)  # (B,H,L,d_k)

        # Sélectionner les top-k décalages (lags)
        corr_mean = corr.mean(-1)                       # (B, H, L)
        top_idx   = corr_mean.topk(self.top_k, dim=-1).indices  # (B, H, top_k)

        # Agréger V selon les lags sélectionnés
        out = torch.zeros_like(Q)
        for i in range(self.top_k):
            lag = top_idx[:, :, i]                      # (B, H)
            for b in range(B):
                for h in range(self.n_heads):
                    shift = lag[b, h].item()
                    out[b, h] += torch.roll(V[b, h], shifts=shift, dims=0)
        out = (out / self.top_k).permute(0,2,1,3).reshape(B, L, -1)
        return self.out(out)


class AutoformerLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.decomp1 = SeriesDecomp()
        self.decomp2 = SeriesDecomp()
        self.attn    = AutoCorrelation(d_model, n_heads)
        self.ff      = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.drop    = nn.Dropout(dropout)

    def forward(self, x):
        seasonal, _ = self.decomp1(x + self.drop(self.attn(x)))
        seasonal, _ = self.decomp2(seasonal + self.drop(self.ff(seasonal)))
        return seasonal


class Autoformer(nn.Module):
    """
    Autoformer : exploite la décomposition tendance/saisonnalité
    et l'auto-corrélation pour des prévisions précises.
    """
    def __init__(self, input_len=60, pred_len=10, d_model=64, n_heads=4,
                 n_layers=2, d_ff=128, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_enc    = PositionalEncoding(d_model, max_len=input_len + 10)
        self.layers     = nn.ModuleList([AutoformerLayer(d_model, n_heads, d_ff, dropout)
                                         for _ in range(n_layers)])
        self.head       = nn.Linear(d_model, pred_len)

    def forward(self, x):
        x = x.unsqueeze(-1)
        x = self.pos_enc(self.input_proj(x))
        for layer in self.layers:
            x = layer(x)
        return self.head(x[:, -1, :])


# ─────────────────────────────────────────────
# 3. PatchTST
# ─────────────────────────────────────────────

class PatchTST(nn.Module):
    """
    PatchTST : découpe la série en segments (patches) puis applique
    un Transformer standard sur ces patches.
    Avantage : chaque token représente un intervalle de temps → meilleure
    représentation locale ET globale.
    """
    def __init__(self, input_len=60, pred_len=10, patch_len=10, stride=5,
                 d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride    = stride
        # Nombre de patches
        n_patches = (input_len - patch_len) // stride + 1
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_enc    = PositionalEncoding(d_model, max_len=n_patches + 10)
        encoder_layer   = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head    = nn.Linear(d_model * n_patches, pred_len)
        self.n_patches = n_patches

    def forward(self, x):
        # x : (B, input_len)
        # Découpage en patches
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        # patches : (B, n_patches, patch_len)
        patches = self.patch_proj(patches)              # (B, n_patches, d_model)
        patches = self.pos_enc(patches)
        out     = self.encoder(patches)                 # (B, n_patches, d_model)
        out     = out.reshape(out.size(0), -1)          # (B, n_patches * d_model)
        return self.head(out)                           # (B, pred_len)
