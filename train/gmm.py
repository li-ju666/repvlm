import math
import os
import torch

def fit_gmm_pytorch(
    X, K, max_iter=100, tol=1e-3, reg_covar=1e-5, batch_size=50000, seed=None
):
    N, D = X.shape
    device = X.device

    if seed is not None:
        torch.manual_seed(seed)

    print(f"Initializing GMM with {K} clusters on {device}...")

    # 1. INITIALIZATION
    indices = torch.randperm(N, device=device)[:K]
    mu = X[indices].clone()

    global_var = X.var(dim=0, unbiased=False)
    var = global_var.unsqueeze(0).repeat(K, 1) + reg_covar

    log_pi = torch.log(torch.ones(K, device=device) / K)
    prev_log_likelihood = -float("inf")

    # Optional: Precompute squared X if VRAM allows it (~6GB for 3 Million 512-dim vectors)
    # If this causes an OOM error, just move it inside the batch loop.
    X_sq = X.pow(2)

    print("Starting EM Algorithm...")
    for iteration in range(max_iter):
        N_k_acc = torch.zeros(K, device=device)
        mu_acc = torch.zeros(K, D, device=device)
        var_acc = torch.zeros(K, D, device=device)
        
        # Keep as a tensor to prevent CPU-GPU synchronization blocks!
        total_log_likelihood = torch.tensor(0.0, device=device)

        # ==========================================
        # HOIST LOOP INVARIANTS (Precompute before batching)
        # ==========================================
        inv_var = 1.0 / var
        inv_var_T = inv_var.T.contiguous()            # Make contiguous for faster matmuls
        mu_inv_var_T = (mu * inv_var).T.contiguous()  
        term3 = (mu.pow(2) * inv_var).sum(dim=1).unsqueeze(0)
        
        log_det = var.log().sum(dim=1)
        const_term = -0.5 * (D * math.log(2 * math.pi) + log_det) + log_pi

        # ==========================================
        # EXPECTATION & MAXIMIZATION ACCUMULATION STEP
        # ==========================================
        for i in range(0, N, batch_size):
            X_b = X[i : i + batch_size]
            X_b_sq = X_sq[i : i + batch_size]

            # Matrix multiplications
            term1 = X_b_sq @ inv_var_T
            term2 = X_b @ mu_inv_var_T

            dist = term1 - 2.0 * term2 + term3
            log_resp = const_term - 0.5 * dist

            # Numerically stable log-sum-exp
            log_resp_norm = torch.logsumexp(log_resp, dim=1, keepdim=True)
            total_log_likelihood += log_resp_norm.sum() # Look: No .item() here!

            resp = torch.exp(log_resp - log_resp_norm)

            # Maximization Accumulation
            N_k_acc += resp.sum(dim=0)
            mu_acc += resp.T @ X_b
            var_acc += resp.T @ X_b_sq

        # ==========================================
        # MAXIMIZATION PARAMETER UPDATE
        # ==========================================
        # NOW we call .item(), safely syncing CPU/GPU exactly once per EM iteration
        avg_log_likelihood = total_log_likelihood.item() / N

        # Handle collapsed components
        min_N_k = 1e-8 * N
        collapsed = N_k_acc < min_N_k
        if collapsed.any():
            n_collapsed = collapsed.sum().item()
            print(f"  Warning: {n_collapsed} component(s) collapsed, reinitializing...")

            reinit_indices = torch.randperm(N, device=device)[: int(n_collapsed)]
            mu[collapsed] = X[reinit_indices].clone()
            var[collapsed] = global_var.unsqueeze(0) + reg_covar
            N_k_acc[collapsed] = N / K
            mu_acc[collapsed] = mu[collapsed] * N_k_acc[collapsed].unsqueeze(1)
            var_acc[collapsed] = (var[collapsed] + mu[collapsed].pow(2)) * N_k_acc[collapsed].unsqueeze(1)

        # Update Pi, Mu, Var
        log_pi = torch.log(N_k_acc / N_k_acc.sum())
        mu = mu_acc / N_k_acc.unsqueeze(1)
        var = (var_acc / N_k_acc.unsqueeze(1)) - mu.pow(2)
        var = var.clamp(min=reg_covar)

        diff = avg_log_likelihood - prev_log_likelihood
        print(f"Iter {iteration + 1:02d} | Log-Likelihood: {avg_log_likelihood:.4f} | Change: {diff:.6f}")

        if diff < tol and iteration > 0:
            print(f"Converged beautifully at iteration {iteration + 1}!")
            break

        prev_log_likelihood = avg_log_likelihood

    # Final pass to get cluster assignments
    print("\nExtracting final cluster labels...")
    labels = torch.zeros(N, dtype=torch.long, device=device)
    
    # Precalculate for label extraction
    inv_var = 1.0 / var
    inv_var_T = inv_var.T.contiguous()
    mu_inv_var_T = (mu * inv_var).T.contiguous()
    term3 = (mu.pow(2) * inv_var).sum(dim=1).unsqueeze(0)
    log_det = var.log().sum(dim=1)
    const_term = -0.5 * (D * math.log(2 * math.pi) + log_det) + log_pi

    for i in range(0, N, batch_size):
        X_b = X[i : i + batch_size]
        X_b_sq = X_sq[i : i + batch_size]
        dist = X_b_sq @ inv_var_T - 2.0 * (X_b @ mu_inv_var_T) + term3
        log_resp = const_term - 0.5 * dist
        labels[i : i + batch_size] = torch.argmax(log_resp, dim=1)

    return labels, mu, var

# ==========================================
# EXECUTION & SAVING RESULTS
# ==========================================
def main(dataset="cc", K=100, seed=42):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    modalities = ["image", "text"]

    for modal in modalities:
        print(f"Loading data for {modal}...")
        X = torch.load(f"embeddings/{dataset}/{modal}.pth")
        
        # CRITICAL FIX: MOVE DATA TO GPU
        # If dataset is too large to fit in VRAM, keep this commented out and instead 
        # do `X_b = X[i:i+batch_size].to(device)` inside the loops.
        X = X.to(device) 

        with torch.no_grad():
            labels, cluster_means, cluster_vars = fit_gmm_pytorch(
                X=X, K=K, max_iter=100, tol=1e-3, seed=seed
            )

        print("Saving results to disk...")
        save_dict = {
            "labels": labels.cpu(),
            "cluster_means": cluster_means.cpu(),
            "cluster_variances": cluster_vars.cpu(),
        }

        save_dir = f"checkpoints/{dataset}/gmm/{seed}/{modal}.pth"
        os.makedirs(os.path.dirname(save_dir), exist_ok=True)
        torch.save(save_dict, save_dir)
        print(f"Saved successfully to {save_dir}!")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="cc")
    parser.add_argument("--K", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.dataset, args.K, args.seed)