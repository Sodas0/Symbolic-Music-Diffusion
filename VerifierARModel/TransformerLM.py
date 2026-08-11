import torch
import torch.nn as nn
import torch.nn.functional as F
import math



class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, init_len=1024, base=10000):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        inv_freq = 1.0 / (base ** (2*torch.arange(0, head_dim//2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.build_cache(init_len)

    def build_cache(self, seq_len):
        t = torch.arange(seq_len, device=self.inv_freq.device).float()
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None], persistent=False)
        # can reference these as self.cos_cached and self.sin_cached
        # just don't want to save them with the model so made this way

    def forward(self, q, k):
        ###########
        # Q1
        ###########
        # 1. Get the current sequence length from the input
        t_seq = q.shape[2]

        # 2. Truncate the cached cos/sin matrices to the current sequence length
        # self.cos_cached is (1, 1, T_cache, d), so we slice the 3rd dimension
        cos = self.cos_cached[:, :, :t_seq, :]
        sin = self.sin_cached[:, :, :t_seq, :]

        # 3. Calculate the midpoint of the head dimension
        d_half = q.shape[-1] // 2

        # 4. Apply RoPE to Queries (q)
        # Split q into top half [0 : d/2] and bottom half [d/2 : d]
        q_top, q_bottom = q[:, :, :, :d_half], q[:, :, :, d_half:]
        
        # q_rot_top = cos * q_top - sin * q_bottom
        # q_rot_bottom = cos * q_bottom + sin * q_top
        # Note: we use the first half of cos/sin for the top and the second half for the bottom
        q_rot_top = cos[:, :, :, :d_half] * q_top - sin[:, :, :, :d_half] * q_bottom
        q_rot_bottom = cos[:, :, :, d_half:] * q_bottom + sin[:, :, :, d_half:] * q_top
        q_rot = torch.cat([q_rot_top, q_rot_bottom], dim=-1)

        # 5. Apply RoPE to Keys (k)
        k_top, k_bottom = k[:, :, :, :d_half], k[:, :, :, d_half:]
        
        k_rot_top = cos[:, :, :, :d_half] * k_top - sin[:, :, :, :d_half] * k_bottom
        k_rot_bottom = cos[:, :, :,d_half:] * k_bottom + sin[:, :, :, d_half:] * k_top
        k_rot = torch.cat([k_rot_top, k_rot_bottom], dim=-1)

        return q_rot, k_rot




###########
# Q2
###########
class CausalSelfAttention(nn.Module):
    def __init__(self, dim, n_heads, rope, n_groups):
        super().__init__()
        self.n_heads  = n_heads
        self.n_groups = n_groups
        self.head_dim = dim // n_heads
        
        self.qkv  = nn.Linear(dim, self.head_dim*(n_heads+2*n_groups), bias=False)
        self.out = nn.Linear(n_heads*self.head_dim, dim, bias=False)
        self.rope = rope
        self.qnorm = nn.RMSNorm(self.head_dim)
        self.knorm = nn.RMSNorm(self.head_dim)
        
        
    def forward(self, x):
        B, T, C = x.shape
        
        # TODO: apply qkv and split, reshape to (B, H or G, T, head_dim)
        z = self.qkv(x)
        Q, K, V = torch.split(z, [self.head_dim*self.n_heads, self.head_dim*self.n_groups, self.head_dim*self.n_groups], dim=-1)
        Q = Q.view(B, T, self.n_heads, self.head_dim).transpose(1,2)
        K = K.view(B, T, self.n_groups, self.head_dim).transpose(1,2)
        V = V.view(B, T, self.n_groups, self.head_dim).transpose(1,2)
        # TODO: apply RoPE then Norm to QK
        Q_rot, K_rot = self.rope(Q, K)
        Q_rot_norm = self.qnorm(Q_rot)
        K_rot_norm = self.knorm(K_rot)
        # TODO: apply scaled_dot_product_attention with enable_gqa=True
        attention = nn.functional.scaled_dot_product_attention(Q_rot_norm, K_rot_norm, V, is_causal=True, enable_gqa = True)
        # TODO: reshape and project output
        attention = attention.transpose(1, 2).reshape(B, T, self.head_dim*self.n_heads)
        out = self.out(attention)

        return out.contiguous()


###########
# Q3
###########
class FeedForwardBlock(nn.Module):
    def __init__(self, dim, bottleneck_factor=2):
        super().__init__()
        self.w12 = nn.Linear(dim, 2*dim*bottleneck_factor)
        self.out = nn.Linear(dim*bottleneck_factor, dim)

    def forward(self, x):
        B, T, d = x.shape

        # [B,T, 2*dim*bottleneck_factor]
        xw12 = self.w12(x) 
        # 2x[B,T, dim*bottleneck_factor]
        xw1, xw2 = torch.chunk(xw12, 2, dim=-1)
        sxw2 = nn.functional.silu(xw2)
        # [B, T, dim]
        out = self.out(xw1*sxw2) 

        return out


class TransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, rope, bottleneck_factor=2, n_groups=2):
        super().__init__()
        self.ln1  = nn.RMSNorm(dim)
        self.ln2  = nn.RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads, rope, n_groups)
        self.ffn  = FeedForwardBlock(dim, bottleneck_factor)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, dim=512, depth=8, n_heads=8, max_len=1024):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        rope = RotaryEmbedding(dim // n_heads, init_len=max_len)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, n_heads, rope) for _ in range(depth)]
        )
        self.ln_f = nn.RMSNorm(dim)
        
        self.init_weights()
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

    def init_weights(self):
        for name, module in self.named_modules():
            if "out" in name:
                # Depth scaling 
                nn.init.normal_(module.weight, mean=0.0, std=0.02/math.sqrt(len(self.blocks)))
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.RMSNorm):
                nn.init.ones_(module.weight)

    def forward(self, idx):
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x) # x is [B, T, dim]
        x = self.ln_f(x)
        return F.linear(x, self.tok_emb.weight) #[B, T, vocab_size]

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=50, temp=1.0, top_p=0.9, max_context=1024):
        for _ in range(max_new_tokens):
            # -max_context = only use the most recent max_context (1024 default) tokens as input
            # [:, -1, :] = only grab the predictions for the next-token predictions for the last
            # position (we don't need the token predictions for positions where we already
            # know the next word becasue it is in the input). We are just interested in what the
            # next token to add to the end of the sequence will be.
            logits = self(idx[:, -max_context:])[:, -1, :] / temp #[B, 1, vocab_size]
            probs  = torch.softmax(logits, dim=-1) 

            ###########
            # Q4
            ###########
            # Version 1/outline: (INEFFICIENT, DOESN'T WORK)
            # new_probs = torch.zeros(probs.size())
            # while new_probs.sum < top_p:
            #     val, ind = torch.max(probs, dim=-1) 
            #     new_probs[ind] = val
            #     probs[ind] = 0
            # new_probs = new_probs/torch.sum(new_probs) # re-normalize to sum to 1
            # idx = torch.multinomial(new_probs, num_samples=1)
            # next_token = self.tok_emb[idx]

            # sorted_indices is the original index of each value in sorted_probs in the original probs
            # Fix: probs is [B, V] (the [:, -1, :] above collapsed the time axis), and .size is a
            # method — unpack .shape into two names instead of three.
            B, V = probs.shape
            sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)

            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

            # 0 = set to 0, 1 = keep
            indices_to_keep = cumulative_probs < top_p
            # issue: first value with cumulative prob >= top_p gets excluded, so we need to
            # add one more 1
            extra_1s = torch.ones((B, 1), dtype=indices_to_keep.dtype, device=indices_to_keep.device)
            indices_to_keep = torch.cat([extra_1s, indices_to_keep[:, :-1]], dim=-1)

            sorted_pruned_probs = sorted_probs*indices_to_keep

            # Re-normalize so probs sum to 1
            sorted_pruned_probs = sorted_pruned_probs/torch.sum(sorted_pruned_probs, dim=-1, keepdim=True) # [B, V]

            selected_token_idx = torch.multinomial(sorted_pruned_probs, num_samples=1) # [B, 1]

            # This is what torch.gather basically does:
            # selected_token_idx = selected_token_idx.flatten() # [B]
            # b_idxs = torch.arange(0, B, 1, dtype=int) # [B]
            # next_token = sorted_indices[b_idxs, 1, selected_token_idx]
            next_token = torch.gather(sorted_indices, dim=-1, index=selected_token_idx)

            idx = torch.cat([idx, next_token], dim=1)
        return idx

if __name__=="__main__":

    # Quick unit test to see if RoPE actually only cares about relative position
    # Also checks if the cache automatically expands
    dim = 128
    rope = RotaryEmbedding(head_dim=dim, init_len=64)
 
    q_vec = torch.randn(1, 1, 1, dim)
    k_vec = torch.randn(1, 1, 1, dim)

    def rotated_dot(q_pos, k_pos):
        q_seq = torch.zeros(1, 1, q_pos + 1, dim)
        k_seq = torch.zeros(1, 1, k_pos + 1, dim)
        q_seq[..., q_pos, :] = q_vec
        k_seq[..., k_pos, :] = k_vec
        q_r, _ = rope(q_seq, q_seq)
        _, k_r = rope(k_seq, k_seq)
        return (q_r[..., q_pos, :] * k_r[..., k_pos, :]).sum()

    dot_0_3 = rotated_dot(0, 3)   # relative offset = 3
    dot_2_5 = rotated_dot(52, 55)   # relative offset = 3
    assert torch.isclose(dot_0_3, dot_2_5, atol=1e-5), (
        f"RoPE inner products differ for same relative offset: "
        f"{dot_0_3.item():.6f} vs {dot_2_5.item():.6f}"
    )
