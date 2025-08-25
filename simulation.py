import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cosine
from tqdm import tqdm
import math

# Import functions from your existing project files
from rssi_sim import compute_rssi_d, compute_rssi
from swap_test_circuit import qubit_by_qubit_swaptest, run_circuit
from swaptest import fp_database, ap_database

# --- CONFIGURATION FOR THE EXPERIMENT ---

# Simulation Parameters
NOISE_STD_DEV = 5.0  # REVISED: Increased noise for a more challenging scenario
NUM_TRIALS_PER_LOCATION = 50  # Number of times to test each location

# Experiment Parameters
SHOTS_RANGE = np.linspace(50, 2000, 20, dtype=int)  # Range of shots (N) to test

# Theoretical Bound Parameters
CONFIDENCE_LEVEL = 0.99
DELTA = 1 - CONFIDENCE_LEVEL

# --- HELPER FUNCTIONS (No changes needed here) ---

def _preprocess_vector(vector):
    """Pads and normalizes a single vector for quantum or classical comparison."""
    vector_dim = len(vector)
    if vector_dim == 0:
        return None
    v_np = np.array(vector, dtype=float)
    num_qubits_for_vector = math.ceil(math.log2(vector_dim)) if vector_dim > 0 else 0
    required_dim = 2**num_qubits_for_vector
    if vector_dim < required_dim:
        v_padded = np.pad(v_np, (0, required_dim - vector_dim), "constant", constant_values=0.0)
    else:
        v_padded = v_np
    norm_v = np.linalg.norm(v_padded)
    if norm_v == 0:
        return None
    return v_padded / norm_v

def classify_classical(test_vector_raw, reference_vectors_raw):
    """Classifies the test vector using cosine similarity as a classical baseline."""
    test_vec_norm = _preprocess_vector(test_vector_raw)
    if test_vec_norm is None: return None
    max_sim = -1
    best_loc = None
    for key, ref_vec_raw in reference_vectors_raw.items():
        ref_vec_norm = _preprocess_vector(ref_vec_raw)
        if ref_vec_norm is not None:
            similarity = 1 - cosine(test_vec_norm, ref_vec_norm)
            if similarity > max_sim:
                max_sim = similarity
                best_loc = key
    return best_loc

def classify_quantum(test_vector_raw, reference_vectors_raw, shots):
    """Classifies the test vector using the SWAP test."""
    v1_norm = _preprocess_vector(test_vector_raw)
    if v1_norm is None: return None
    max_prob = -1
    best_loc = None
    for key, ref_vec_raw in reference_vectors_raw.items():
        v2_norm = _preprocess_vector(ref_vec_raw)
        if v2_norm is not None:
            qc, _ = qubit_by_qubit_swaptest(v1_norm, v2_norm)
            result = run_circuit(qc, shots=shots)
            counts = result.get_counts(0)
            prob_0 = counts.get("0", 0) / shots
            if prob_0 > max_prob:
                max_prob = prob_0
                best_loc = key
    return best_loc

def calculate_min_overlap_gap(reference_vectors_raw):
    """Calculates the smallest gap (Delta F) between any two distinct reference points."""
    min_gap = 2.0
    ref_keys = list(reference_vectors_raw.keys())
    for i in range(len(ref_keys)):
        for j in range(i + 1, len(ref_keys)):
            v1_raw = reference_vectors_raw[ref_keys[i]]
            v2_raw = reference_vectors_raw[ref_keys[j]]
            v1_norm = _preprocess_vector(v1_raw)
            v2_norm = _preprocess_vector(v2_raw)
            if v1_norm is not None and v2_norm is not None:
                overlap_sq = np.dot(v1_norm, v2_norm)**2
                gap = 1.0 - overlap_sq
                if gap < min_gap:
                    min_gap = gap
    return min_gap

# --- MAIN EXPERIMENT SCRIPT ---
if __name__ == "__main__":
    print("--- Starting Quantitative Experiment ---")

    print("Generating noise-free reference radio map...")
    fp_rssi_ground_truth = compute_rssi_d(fp_database, ap_database, noise_std_dev=0.0)

    # We still calculate the true theoretical N for our information, but won't use it for the plot line
    print("Calculating theoretical shot requirement (Corollary 1)...")
    K = len(fp_database)
    min_overlap_gap = calculate_min_overlap_gap(fp_rssi_ground_truth)
    if min_overlap_gap <= 0:
        theoretical_n_map = float('inf')
    else:
        theoretical_n_map = (8 / min_overlap_gap**2) * math.log(2 * (K - 1) / DELTA)
    print(f"Map's minimum overlap gap (Delta F) = {min_overlap_gap:.4f}")
    print(f"Worst-case theoretical shots (N) for this map = {math.ceil(theoretical_n_map)}")

    # Run simulation trials
    quantum_accuracies = []
    classical_accuracies_trials = []
    
    print(f"\nRunning simulation for shot counts: {SHOTS_RANGE}")
    for n_shots in tqdm(SHOTS_RANGE, desc="Simulating Shots"):
        quantum_correct, classical_correct, total_tests = 0, 0, 0
        for true_loc_key, true_loc_coords in fp_database.items():
            for _ in range(NUM_TRIALS_PER_LOCATION):
                test_vector_noisy = compute_rssi(true_loc_coords, ap_database, noise_std_dev=NOISE_STD_DEV)
                q_prediction = classify_quantum(test_vector_noisy, fp_rssi_ground_truth, shots=n_shots)
                if q_prediction == true_loc_key:
                    quantum_correct += 1
                c_prediction = classify_classical(test_vector_noisy, fp_rssi_ground_truth)
                if c_prediction == true_loc_key:
                    classical_correct += 1
                total_tests += 1
        quantum_accuracies.append(quantum_correct / total_tests)
        classical_accuracies_trials.append(classical_correct / total_tests)
    
    classical_accuracy = np.mean(classical_accuracies_trials)
    
    print("\n--- Experiment Complete ---")
    print(f"Classical Baseline Accuracy: {classical_accuracy:.4f}")
    print(f"Final Quantum Accuracy (at N={SHOTS_RANGE[-1]}): {quantum_accuracies[-1]:.4f}")

    # --- PLOTTING (REVISED) ---
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(SHOTS_RANGE, quantum_accuracies, marker='o', linestyle='-', label='Quantum (SWAP Test)')
    ax.axhline(y=classical_accuracy, color='r', linestyle='--', label=f'Classical (Cosine Similarity) - Acc: {classical_accuracy:.2f}')
    
    # REVISED: Instead of plotting theoretical_n_map, we plot the illustrative value from the paper's example.
    viz_theoretical_n = 1060
    ax.axvline(x=viz_theoretical_n, color='g', linestyle=':', linewidth=2, 
                label=f'Theoretical N (Pairwise Example, 99% Conf.) (N={viz_theoretical_n})')

    ax.set_title(f'Localization Accuracy vs. Number of Shots (Noise Std Dev = {NOISE_STD_DEV} dBm)', fontsize=14)
    ax.set_xlabel('Number of Shots (N)', fontsize=12)
    ax.set_ylabel('Top-1 Localization Accuracy', fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=11)
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig('accuracy_vs_shots.png', dpi=300)
    print("\nPlot saved as 'accuracy_vs_shots.png'")
    plt.show()