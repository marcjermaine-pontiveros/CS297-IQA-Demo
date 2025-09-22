import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cosine, euclidean
from tqdm import tqdm
import math
import time

# Import functions from your existing project files
from rssi_sim import compute_rssi_d, compute_rssi
from swap_test_circuit import qubit_by_qubit_swaptest, run_circuit
from swaptest import fp_database, ap_database

# --- CONFIGURATION FOR THE EXPERIMENT ---

# Reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Simulation Parameters
NOISE_STD_DEV = 5.0
NUM_TRIALS_PER_LOCATION = 50
TOTAL_LOCATIONS = len(fp_database)
TOTAL_TRIALS_PER_N = NUM_TRIALS_PER_LOCATION * TOTAL_LOCATIONS

# Experiment Parameters
SHOTS_RANGE = np.linspace(100, 2000, 20, dtype=int)

# Theoretical Bound Parameters
CONFIDENCE_LEVEL = 0.99
DELTA = 1 - CONFIDENCE_LEVEL
CI_CONFIDENCE = 0.95 # Confidence for error bars on the plot

# --- HELPER FUNCTIONS ---

def _preprocess_vector(vector):
    """Pads and normalizes a single vector."""
    vector_dim = len(vector)
    if vector_dim == 0: return None
    v_np = np.array(vector, dtype=float)
    num_qubits = math.ceil(math.log2(vector_dim)) if vector_dim > 0 else 0
    required_dim = 2**num_qubits
    if vector_dim < required_dim:
        v_padded = np.pad(v_np, (0, required_dim - vector_dim), "constant")
    else:
        v_padded = v_np
    norm_v = np.linalg.norm(v_padded)
    if norm_v == 0: return None
    return v_padded / norm_v

def classify_classical(test_vector_raw, reference_vectors_raw, method='cosine'):
    """Classifies using a classical method (cosine similarity or Euclidean distance)."""
    if method == 'cosine':
        test_vec_proc = _preprocess_vector(test_vector_raw)
        if test_vec_proc is None: return None, -1
        
        scores = {}
        for key, ref_vec_raw in reference_vectors_raw.items():
            ref_vec_proc = _preprocess_vector(ref_vec_raw)
            if ref_vec_proc is not None:
                scores[key] = 1 - cosine(test_vec_proc, ref_vec_proc) # Similarity
        
        if not scores: return None, -1
        best_loc = max(scores, key=scores.get)
        return best_loc, scores

    elif method == 'euclidean':
        test_vec_raw = np.array(test_vector_raw)
        scores = {}
        for key, ref_vec_raw in reference_vectors_raw.items():
            scores[key] = euclidean(test_vec_raw, ref_vec_raw) # Distance
        
        if not scores: return None, -1
        best_loc = min(scores, key=scores.get) # Location with minimum distance
        return best_loc, scores
    else:
        raise ValueError("Unknown classical method")


def classify_quantum(test_vector_raw, reference_vectors_raw, shots):
    """Classifies using the SWAP test."""
    v1_norm = _preprocess_vector(test_vector_raw)
    if v1_norm is None: return None, -1
    
    scores = {}
    for key, ref_vec_raw in reference_vectors_raw.items():
        v2_norm = _preprocess_vector(ref_vec_raw)
        if v2_norm is not None:
            qc, _ = qubit_by_qubit_swaptest(v1_norm, v2_norm)
            result = run_circuit(qc, shots=shots)
            counts = result.get_counts(0)
            scores[key] = counts.get("0", 0) / shots
            
    if not scores: return None, -1
    best_loc = max(scores, key=scores.get)
    return best_loc, scores

def calculate_min_delta_f_from_scores(true_loc_key, scores, is_distance=False):
    """Calculates the gap between the best and second-best score for a trial."""
    if true_loc_key not in scores: return 2.0 # Should not happen

    if is_distance: # For Euclidean, smaller is better
        sorted_scores = sorted(scores.values())
        if len(sorted_scores) < 2: return 2.0
        # Gap is difference between worst dist (2nd) and best dist (1st)
        # We don't use this for the quantum bound, but it's good practice
        return sorted_scores[1] - sorted_scores[0]
    else: # For similarity/probability, larger is better
        true_score = scores[true_loc_key]
        
        second_best_score = -1.0
        for key, score in scores.items():
            if key != true_loc_key and score > second_best_score:
                second_best_score = score
        
        # Convert from p_acc to overlap F
        f_true = 2 * true_score - 1
        f_second_best = 2 * second_best_score - 1
        
        return f_true - f_second_best


def hoeffding_ci(phat, n, alpha=0.05):
    """Calculate Hoeffding's confidence interval for a Bernoulli parameter."""
    epsilon = math.sqrt(math.log(2 / alpha) / (2 * n))
    return max(0, phat - epsilon), min(1, phat + epsilon)

# --- MAIN EXPERIMENT SCRIPT (REVISED) ---
if __name__ == "__main__":
    print("--- Starting Quantitative Experiment ---")
    print(f"Config: Noise Std Dev={NOISE_STD_DEV}, Trials/Location={NUM_TRIALS_PER_LOCATION}, Seed={RANDOM_SEED}")
    
    print("Generating noise-free reference radio map...")
    fp_rssi_ground_truth = compute_rssi_d(fp_database, ap_database, noise_std_dev=0.0)

    # Generate all noisy test vectors upfront for efficiency
    print("Generating all noisy test vectors for the experiment...")
    noisy_test_vectors = {}
    for true_loc_key, true_loc_coords in fp_database.items():
        noisy_test_vectors[true_loc_key] = [
            compute_rssi(true_loc_coords, ap_database, noise_std_dev=NOISE_STD_DEV)
            for _ in range(NUM_TRIALS_PER_LOCATION)
        ]

    # Data storage
    quantum_accuracies, quantum_ci_low, quantum_ci_high = [], [], []
    c_cos_correct, c_euc_correct = 0, 0
    min_delta_f_observed = 2.0

    # --- Run Classical Baselines (once) ---
    print("Running classical baseline trials...")
    start_time_c = time.time()
    for true_loc_key in fp_database.keys():
        for test_vector_noisy in noisy_test_vectors[true_loc_key]:
            c_cos_prediction, _ = classify_classical(test_vector_noisy, fp_rssi_ground_truth, method='cosine')
            if c_cos_prediction == true_loc_key: c_cos_correct += 1
            
            c_euc_prediction, _ = classify_classical(test_vector_noisy, fp_rssi_ground_truth, method='euclidean')
            if c_euc_prediction == true_loc_key: c_euc_correct += 1
    end_time_c = time.time()
    
    classical_cosine_accuracy = c_cos_correct / TOTAL_TRIALS_PER_N
    classical_euclidean_accuracy = c_euc_correct / TOTAL_TRIALS_PER_N
    
    # --- Run Quantum Trials ---
    print(f"\nRunning quantum simulation for shot counts: {SHOTS_RANGE}")
    start_time_q = time.time()
    for n_shots in tqdm(SHOTS_RANGE, desc="Simulating Shots"):
        q_correct = 0
        
        for true_loc_key in fp_database.keys():
            for test_vector_noisy in noisy_test_vectors[true_loc_key]:
                q_prediction, q_scores = classify_quantum(test_vector_noisy, fp_rssi_ground_truth, shots=n_shots)
                if q_prediction == true_loc_key:
                    q_correct += 1
                    delta_f = calculate_min_delta_f_from_scores(true_loc_key, q_scores)
                    # A gap must be positive to be meaningful
                    if delta_f > 0 and delta_f < min_delta_f_observed:
                        min_delta_f_observed = delta_f

        q_acc = q_correct / TOTAL_TRIALS_PER_N
        quantum_accuracies.append(q_acc)
        low, high = hoeffding_ci(q_acc, TOTAL_TRIALS_PER_N, alpha=1 - CI_CONFIDENCE)
        quantum_ci_low.append(low)
        quantum_ci_high.append(high)
    end_time_q = time.time()
    
    # --- Calculate Theoretical N from Observed Gap (REVISED BLOCK) ---
    print("\nCalculating theoretical shot requirement based on observed gap...")
    K = len(fp_database)
    
    # REVISED: Check if a meaningful (positive) gap was ever observed.
    if min_delta_f_observed > 1.9: # If it's still near the initial value of 2.0
        min_delta_f_observed = 0.0 # No valid positive gap was found
        theoretical_n_observed = float('inf')
    else:
        theoretical_n_observed = (8 / min_delta_f_observed**2) * math.log(2 * (K - 1) / DELTA)

    print(f"Empirically observed minimum overlap gap (Delta F) = {min_delta_f_observed:.4f}")
    
    # REVISED: Handle the print statement gracefully for infinity.
    if math.isinf(theoretical_n_observed):
        print(f"Theoretical shots (N) for {CONFIDENCE_LEVEL*100}% confidence from this gap = Undefined (gap is zero)")
    else:
        print(f"Theoretical shots (N) for {CONFIDENCE_LEVEL*100}% confidence from this gap = {math.ceil(theoretical_n_observed)}")

    # --- Print Final Results ---
    print("\n--- Experiment Complete ---")
    print(f"Classical Cosine Accuracy: {classical_cosine_accuracy:.4f}")
    print(f"Classical Euclidean Accuracy: {classical_euclidean_accuracy:.4f}")
    print(f"Final Quantum Accuracy (at N={SHOTS_RANGE[-1]}): {quantum_accuracies[-1]:.4f}")
    print(f"\nTotal time for all quantum queries: {end_time_q - start_time_q:.2f} seconds")
    print(f"Total time for all classical (x2) queries: {end_time_c - start_time_c:.2f} seconds")

    # --- PLOTTING ---
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(SHOTS_RANGE, quantum_accuracies, marker='o', linestyle='-', label='Quantum (SWAP Test)')
    ax.fill_between(SHOTS_RANGE, quantum_ci_low, quantum_ci_high, alpha=0.2, label=f'{int(CI_CONFIDENCE*100)}% C.I. (Hoeffding)')
    
    ax.axhline(y=classical_cosine_accuracy, color='r', linestyle='--', label=f'Classical (Cosine Similarity) Acc: {classical_cosine_accuracy:.2f}')
    ax.axhline(y=classical_euclidean_accuracy, color='purple', linestyle='-.', label=f'Classical (Euclidean Distance) Acc: {classical_euclidean_accuracy:.2f}')
    
    if not math.isinf(theoretical_n_observed) and theoretical_n_observed < SHOTS_RANGE[-1] * 1.5:
        ax.axvline(x=theoretical_n_observed, color='g', linestyle=':', linewidth=2, 
                    label=f'Theoretical N from Observed $\\Delta F$ (N={math.ceil(theoretical_n_observed)})')

    ax.set_title(f'Localization Accuracy vs. Shots (Noise Std Dev = {NOISE_STD_DEV} dBm)', fontsize=14)
    ax.set_xlabel('Number of Shots (N)', fontsize=12)
    ax.set_ylabel('Top-1 Localization Accuracy', fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig('accuracy_vs_shots_final.png', dpi=300)
    print("\nPlot saved as 'accuracy_vs_shots_final.png'")
    plt.show()