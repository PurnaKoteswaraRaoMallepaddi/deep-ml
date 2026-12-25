import numpy as np
from typing import Tuple

def compute_qkv(X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Query, Key, and Value matrices.
    
    Args:
        X: Input matrix of shape (seq_len, d_model)
        W_q, W_k, W_v: Weight matrices of shape (d_model, d_model)
    
    Returns:
        Q, K, V matrices each of shape (seq_len, d_model)
    """
    # Your code here
    Q = np.dot(X, W_q)
    K = np.dot(X, W_k)
    V = np.dot(X, W_v)
    
    return Q,K,V

def self_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """
    Compute scaled dot-product self-attention.
    
    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_k)
    
    Returns:
        Attention output of shape (seq_len, d_k)
    """
    mid = np.dot(Q, np.transpose(K))/np.sqrt(K.shape[1])
    mid = mid - np.max(mid, axis=1, keepdims=1)
    soft_max = np.exp(mid) / np.sum(np.exp(mid), axis=1, keepdims=1)

    return np.dot(soft_max, V)

def multi_head_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, n_heads: int) -> np.ndarray:
    """
    Compute multi-head attention.
    
    Args:
        Q, K, V: Matrices of shape (seq_len, d_model)
        n_heads: Number of attention heads
    
    Returns:
        Attention output of shape (seq_len, d_model)
    """
    Q_heads = np.split(Q, n_heads, axis=1)
    K_heads = np.split(K, n_heads, axis=1)
    V_heads = np.split(V, n_heads, axis=1)

    # Run attention separately on each matching (q, k, v) chunk
    outputs = [self_attention(q, k, v)
               for q, k, v in zip(Q_heads, K_heads, V_heads)]

    # Join the head outputs back along the columns
    return np.concatenate(outputs, axis=1)

    