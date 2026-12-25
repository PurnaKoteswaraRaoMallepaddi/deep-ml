import numpy as np

def compute_qkv(X, W_q, W_k, W_v):
    """Compute Query, Key, Value matrices from input X and weight matrices."""
    Q = np.dot(X, W_q)
    K = np.dot(X, W_k)
    V = np.dot(X, W_v)
    return Q, K, V

def self_attention(Q, K, V):
    """
    Compute scaled dot-product self-attention.
    
    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_v)
    
    Returns:
        Attention output of shape (seq_len, d_v)
    """
    # Your code here
    # print("Q", Q.shape, Q.tolist())
    # print("K", K.shape, K.tolist())
    # print("V", V.shape, V.tolist())
    Kt = np.transpose(K)
    # print("Kt", Kt.shape, Kt.tolist())
    mid = np.dot(Q, Kt) / np.sqrt(K.shape[1])
    # print("mid", mid.shape, mid.tolist())
    exp_mid = np.exp(mid)
    # print("exp_mid", exp_mid.shape, exp_mid.tolist())
    sum_exp = np.sum(exp_mid, axis=1, keepdims=1 )
    # print("sum_exp", sum_exp.shape, sum_exp.tolist())
    soft_max = exp_mid / sum_exp
    # print("soft_max", soft_max.shape, soft_max.tolist())
    final = np.dot(soft_max,V)
    # print("final", final.shape, final.tolist())
    return final
