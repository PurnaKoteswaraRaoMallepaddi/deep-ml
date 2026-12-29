import numpy as np

def combined_sampling(logits: list[float], temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0, seed: int = 42) -> dict:
    """
    Apply a combined sampling pipeline to raw logits.
    
    Args:
        logits: Raw unnormalized scores for each token
        temperature: Scaling factor for logit sharpness (0 = greedy)
        top_k: Number of top tokens to keep (0 = disabled)
        top_p: Cumulative probability threshold for nucleus sampling (1.0 = disabled)
        seed: Random seed for reproducible sampling
    
    Returns:
        Dict with 'probabilities' (list of floats rounded to 4 decimals)
        and 'sampled_token' (int index of chosen token)
    """
    
    if temperature > 0:
        logits = np.asarray(logits) / temperature
    else:
        max_ind = np.argmax(logits)
        final = np.zeros_like(logits)
        final[max_ind] = 1
        return {"probabilities": final, "sampled_token": max_ind}

    logits = logits - np.max(logits)

    probs = np.exp(logits) / np.sum(np.exp(logits))
    indicies = np.argsort(probs)
    if top_k > 0:
        indicies = indicies[-top_k:]
    filter_probs = np.zeros_like(probs)
    filter_probs[indicies] = probs[indicies]
    filter_probs = filter_probs / np.sum(filter_probs)

    topp_ind = filter_probs.argsort()[::-1]
    final_probs = np.zeros_like(probs)
    final_ind = []
    if top_p < 1:
        total = 0
        for ind in topp_ind:
            total += filter_probs[ind]
            final_ind.append(ind)
            if total >= top_p:
                break

        final_probs[final_ind] = filter_probs[final_ind]
        final_probs = final_probs / np.sum(final_probs)  
    else:
        final_probs = filter_probs
    
    rng = np.random.default_rng(seed)
    sampled_token = rng.choice(len(final_probs), p=final_probs)
    return {"probabilities": final_probs, "sampled_token": sampled_token}
