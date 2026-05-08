"""
GPT-2 Inference Engine — Built From Scratch
============================================
Based on gpt2_analysis.ipynb weight/architecture exploration.

Architecture (GPT-2 small):
  - vocab_size  = 50257
  - n_ctx        = 1024  (max sequence length)
  - n_embd       = 768   (embedding dim)
  - n_layer      = 12    (transformer blocks)
  - n_head       = 12    (attention heads)
  - head_dim     = 64    (n_embd // n_head)

No PyTorch used in the forward pass — only NumPy.
Weights are pulled from HuggingFace once, then used raw.
"""

import numpy as np
import tiktoken
from transformers import AutoModelForCausalLM

#  1.  WEIGHT LOADING

def load_weights(model_name: str = "gpt2") -> dict[str, np.ndarray]:
    """Load GPT-2 weights from HuggingFace and convert to NumPy."""
    print(f"Loading weights from '{model_name}'...")
    model = AutoModelForCausalLM.from_pretrained(model_name)
    weights = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    print(f"  ✓ {len(weights)} weight arrays loaded\n")
    return weights


#  2.  PRIMITIVE OPS

def gelu(x: np.ndarray) -> np.ndarray:
    """
    Gaussian Error Linear Unit — GPT-2 uses the approximate tanh form.
      GELU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
    """
    return 0.5 * x * (1.0 + np.tanh(
        np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)
    ))


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically-stable row-wise softmax."""
    x = x - x.max(axis=-1, keepdims=True)   # subtract max for stability
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """
    Layer Normalisation — applied before each sub-layer in GPT-2.
      y = (x - μ) / √(σ² + ε) * w + b
    """
    mean = x.mean(axis=-1, keepdims=True)
    var  = x.var(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * w + b


def linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Linear (dense) layer: y = x @ w + b

    HuggingFace GPT-2 uses Conv1D, which stores weights as (in_features, out_features).
    That's the natural matmul order — NO transpose needed.
      c_attn.weight : (768, 2304)  →  x @ w  gives (T, 2304)  ✓
      c_proj.weight : (768, 768)   →  x @ w  gives (T, 768)   ✓
      mlp.c_fc      : (768, 3072)  →  x @ w  gives (T, 3072)  ✓
      mlp.c_proj    : (3072, 768)  →  x @ w  gives (T, 768)   ✓
    """
    return x @ w + b


#  3.  MULTI-HEAD CAUSAL SELF-ATTENTION

def attention(x: np.ndarray, c_attn_w, c_attn_b, c_proj_w, c_proj_b,
              n_head: int) -> np.ndarray:
    """
    Multi-head causal self-attention.

    Steps:
      1. Project input to Q, K, V  (one big linear → split into 3)
      2. Split each into n_head heads
      3. Scaled dot-product attention with causal mask
      4. Concatenate heads, project back to n_embd

    x shape: (T, C)  where T = seq_len, C = n_embd
    """
    T, C = x.shape
    head_dim = C // n_head

    # 1. QKV projection: (T, C) → (T, 3C)
    qkv = linear(x, c_attn_w, c_attn_b)          # (T, 3*C)
    q, k, v = np.split(qkv, 3, axis=-1)           # each: (T, C)

    # 2. Reshape into heads: (T, C) → (n_head, T, head_dim)
    def split_heads(t):
        t = t.reshape(T, n_head, head_dim)         # (T, n_head, head_dim)
        return t.transpose(1, 0, 2)               # (n_head, T, head_dim)

    q, k, v = split_heads(q), split_heads(k), split_heads(v)

    # 3. Scaled dot-product attention
    #    scores: (n_head, T, T)
    scale  = np.sqrt(head_dim).astype(np.float32)
    scores = q @ k.transpose(0, 2, 1) / scale     # (n_head, T, T)

    # Causal mask: upper-triangle set to -inf so future tokens are invisible
    mask   = np.triu(np.full((T, T), -np.inf), k=1)
    scores = scores + mask                          # broadcast over heads

    weights = softmax(scores)                       # (n_head, T, T)
    out     = weights @ v                           # (n_head, T, head_dim)

    # 4. Merge heads: (n_head, T, head_dim) → (T, C)
    out = out.transpose(1, 0, 2).reshape(T, C)

    # Output projection
    return linear(out, c_proj_w, c_proj_b)


#  4.  FEED-FORWARD NETWORK (MLP)

def mlp(x: np.ndarray, c_fc_w, c_fc_b, c_proj_w, c_proj_b) -> np.ndarray:
    """
    Position-wise feed-forward network:
      FFN(x) = GELU(x W1 + b1) W2 + b2

    Inner dim is 4 * n_embd = 3072 for GPT-2 small.
    """
    x = gelu(linear(x, c_fc_w, c_fc_b))   # (T, 4*C)
    return linear(x, c_proj_w, c_proj_b)  # (T, C)


#  5.  TRANSFORMER BLOCK

def transformer_block(x: np.ndarray, block_weights: dict, n_head: int) -> np.ndarray:
    """
    Single GPT-2 transformer block:
      x = x + Attention(LayerNorm1(x))
      x = x + FFN(LayerNorm2(x))

    Pre-norm architecture (LayerNorm before each sub-layer).
    """
    w = block_weights

    # — Pre-norm attention
    ln1_out = layer_norm(x, w["ln_1.weight"], w["ln_1.bias"])
    attn_out = attention(
        ln1_out,
        w["attn.c_attn.weight"], w["attn.c_attn.bias"],
        w["attn.c_proj.weight"], w["attn.c_proj.bias"],
        n_head=n_head,
    )
    x = x + attn_out   # residual

    # — Pre-norm MLP
    ln2_out = layer_norm(x, w["ln_2.weight"], w["ln_2.bias"])
    mlp_out = mlp(
        ln2_out,
        w["mlp.c_fc.weight"],   w["mlp.c_fc.bias"],
        w["mlp.c_proj.weight"], w["mlp.c_proj.bias"],
    )
    x = x + mlp_out    # residual

    return x


#  6.  FULL GPT-2 FORWARD PASS

def gpt2_forward(token_ids: list[int], weights: dict,
                 n_layer: int = 12, n_head: int = 12) -> np.ndarray:
    """
    Full GPT-2 forward pass — returns logits over vocab for each position.

    Pipeline:
      token_ids → token_embed + pos_embed
               → 12 × TransformerBlock
               → final LayerNorm
               → linear projection to vocab logits

    Returns: logits of shape (T, vocab_size)
    """
    T = len(token_ids)

    # ① Embeddings
    wte = weights["transformer.wte.weight"]    # (50257, 768)
    wpe = weights["transformer.wpe.weight"]    # (1024,  768)

    token_emb = wte[token_ids]                 # (T, 768)
    pos_emb   = wpe[np.arange(T)]             # (T, 768)
    x = (token_emb + pos_emb).astype(np.float32)   # (T, 768)

    # ② Transformer blocks
    for i in range(n_layer):
        prefix = f"transformer.h.{i}."
        block_w = {
            k[len(prefix):]: v
            for k, v in weights.items()
            if k.startswith(prefix)
        }
        x = transformer_block(x, block_w, n_head=n_head)

    # ③ Final LayerNorm
    x = layer_norm(
        x,
        weights["transformer.ln_f.weight"],
        weights["transformer.ln_f.bias"],
    )

    # ④ LM head: project to vocab (weight-tied with wte)
    logits = x @ wte.T   # (T, 50257)

    return logits

#  7.  SAMPLING STRATEGIES


def greedy_sample(logits: np.ndarray) -> int:
    """Pick the highest-probability token."""
    return int(np.argmax(logits))


def temperature_sample(logits: np.ndarray, temperature: float = 1.0) -> int:
    """
    Sample from the distribution scaled by temperature.
      - temperature < 1  →  sharper, more confident
      - temperature > 1  →  flatter, more random
      - temperature → 0  →  equivalent to greedy
    """
    if temperature == 0:
        return greedy_sample(logits)
    scaled = logits / temperature
    probs  = softmax(scaled)
    return int(np.random.choice(len(probs), p=probs))


def top_k_sample(logits: np.ndarray, k: int = 50, temperature: float = 1.0) -> int:
    """
    Keep only the top-k logits, zero out the rest, then sample.
    Prevents sampling from the long tail of unlikely tokens.
    """
    if k <= 0:
        return temperature_sample(logits, temperature)

    # Zero out everything outside top-k
    top_k_indices = np.argpartition(logits, -k)[-k:]
    mask = np.full_like(logits, -np.inf)
    mask[top_k_indices] = logits[top_k_indices]

    scaled = mask / max(temperature, 1e-8)
    # Re-softmax only over valid tokens
    valid = scaled[top_k_indices]
    valid -= valid.max()
    probs_valid = np.exp(valid) / np.exp(valid).sum()

    chosen_local = np.random.choice(len(top_k_indices), p=probs_valid)
    return int(top_k_indices[chosen_local])


#  8.  AUTOREGRESSIVE GENERATION LOOP

def generate(
    prompt: str,
    weights: dict,
    max_new_tokens: int = 30,
    temperature: float = 0.8,
    top_k: int = 50,
    n_layer: int = 12,
    n_head: int = 12,
    n_ctx: int = 1024,
    seed: int | None = None,
) -> str:
    """
    Autoregressive text generation.

    For each step:
      1. Run full forward pass on current context
      2. Take logits at the last position
      3. Sample next token
      4. Append to context, repeat
    """
    if seed is not None:
        np.random.seed(seed)

    enc        = tiktoken.get_encoding("gpt2")
    token_ids  = enc.encode(prompt)
    print(f"Prompt tokens ({len(token_ids)}): {token_ids}")
    print(f"Generating {max_new_tokens} tokens  [temp={temperature}, top_k={top_k}]\n")
    print(f"{'─'*60}")
    print(prompt, end="", flush=True)

    for step in range(max_new_tokens):
        # Respect context window
        context = token_ids[-n_ctx:]

        # Forward pass
        logits = gpt2_forward(context, weights, n_layer=n_layer, n_head=n_head)

        # Logits for the last token only
        next_logits = logits[-1]   # (vocab_size,)

        # Sample next token
        next_token = top_k_sample(next_logits, k=top_k, temperature=temperature)
        token_ids.append(next_token)

        # Decode and stream
        token_text = enc.decode([next_token])
        print(token_text, end="", flush=True)

        # Stop at EOS
        if next_token == enc.eot_token:
            break

    print(f"\n{'─'*60}")
    full_text = enc.decode(token_ids)
    return full_text


#  9.  INTERNALS INSPECTOR

def inspect_architecture(weights: dict):
    """Print a clean architecture summary derived from weight shapes."""
    wte = weights["transformer.wte.weight"]
    wpe = weights["transformer.wpe.weight"]
    n_blocks = sum(1 for k in weights if k.startswith("transformer.h.") and k.endswith("ln_1.weight"))

    print("=" * 55)
    print("  GPT-2 Architecture (derived from weights)")
    print("=" * 55)
    print(f"  vocab_size    : {wte.shape[0]:,}")
    print(f"  n_embd        : {wte.shape[1]}")
    print(f"  n_ctx         : {wpe.shape[0]:,}")
    print(f"  n_layer       : {n_blocks}")
    # GPT-2 small uses 12 heads for 768-dim; derive from known ratio
    n_head = 12 if wte.shape[1] == 768 else (16 if wte.shape[1] == 1024 else 20)
    print(f"  n_head        : {n_head}")
    print(f"  head_dim      : {wte.shape[1] // n_head}")
    fc_w = weights["transformer.h.0.mlp.c_fc.weight"]
    # Conv1D layout: (in_features, out_features) → inner dim is axis 1
    print(f"  ffn_inner_dim : {fc_w.shape[1]:,}")

    total_params = sum(v.size for v in weights.values())
    print(f"\n  Total parameters: {total_params:,}  (~{total_params/1e6:.0f}M)")
    print("=" * 55)
    print()


#  MAIN 

if __name__ == "__main__":
    weights = load_weights("gpt2")

    inspect_architecture(weights)

    # ── Demo 1: greedy (temp=0)
    print("\n[Demo 1] Greedy decoding")
    generate(
        prompt="The meaning of life is",
        weights=weights,
        max_new_tokens=20,
        temperature=0.0,
        top_k=0,
    )

    # ── Demo 2: temperature + top-k sampling
    print("\n\n[Demo 2] Temperature=0.8, top_k=50")
    generate(
        prompt="In the beginning,",
        weights=weights,
        max_new_tokens=30,
        temperature=0.8,
        top_k=50,
        seed=42,
    )

    # ── Demo 3: creative / high temp
    print("\n\n[Demo 3] Temperature=1.2 (more creative)")
    generate(
        prompt="Once upon a time",
        weights=weights,
        max_new_tokens=30,
        temperature=1.2,
        top_k=40,
        seed=7,
    )
