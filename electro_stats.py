# statistics_comparison.py
import numpy as np
import scipy.stats as stats
import h5py
import matplotlib.pyplot as plt
from scipy import signal
import warnings

warnings.filterwarnings('ignore')


def extract_spike_snippets(filename, ch_list, fs, window_samples, max_spikes_per_ch=5):
    """
    Extract spike snippets from HDF5 file (similar to MATLAB function)

    Parameters:
    -----------
    filename : str
        Path to HDF5 file (.h5)
    ch_list : list or array
        Channel indices to process (0-based in Python)
    fs : float
        Sampling rate
    window_samples : int
        Number of samples in spike window
    max_spikes_per_ch : int
        Maximum spikes per channel

    Returns:
    --------
    snippets : ndarray
        Array of spike snippets (n_spikes x n_samples)
    """
    # Convert filename from .mat to .h5 if needed
    if filename.endswith('.mat'):
        filename = filename.replace('.mat', '.h5')

    snippets = []

    # Design bandpass filter (300-2000 Hz, 4th order Butterworth)
    b_bp, a_bp = signal.butter(4, [300, 2000], btype='bandpass', fs=fs)
    refractory_samples = int(2 * fs / 1000)
    search_samples = int(1.5 * fs / 1000)

    with h5py.File(filename, 'r') as f:
        trace_uV = f['trace_uV'][:]

        for ch in ch_list:
            signal_raw = trace_uV[ch, :].copy()
            # Detrend and filter
            signal_processed = signal.detrend(signal_raw, type='constant')
            signal_processed = signal.filtfilt(b_bp, a_bp, signal_processed)

            # Detect spikes
            threshold = -5 * np.std(signal_processed)
            spike_indices = np.where(signal_processed < threshold)[0]

            if len(spike_indices) == 0:
                continue

            # Enforce refractory period
            true_spikes = [spike_indices[0]]
            for idx in spike_indices[1:]:
                if idx - true_spikes[-1] > refractory_samples:
                    true_spikes.append(idx)
            true_spikes = np.array(true_spikes)

            # Take up to max_spikes_per_ch
            n_use = min(max_spikes_per_ch, len(true_spikes))

            for i in range(n_use):
                idx = true_spikes[i]

                # Check bounds
                if idx <= window_samples or idx >= len(signal_processed) - window_samples:
                    continue

                # Extract snippet
                snippet = signal_processed[idx - window_samples:idx + window_samples + 1]

                # Align to min in ±1.5 ms
                s_start = max(0, window_samples - search_samples)
                s_end = min(len(snippet), window_samples + search_samples + 1)

                search_segment = snippet[s_start:s_end]
                min_idx_local = np.argmin(search_segment)
                min_idx_global = s_start + min_idx_local

                # Re-align to center
                aligned = np.zeros(2 * window_samples + 1)
                shift = window_samples - min_idx_global

                if shift >= 0:
                    aligned[:len(snippet) - shift] = snippet[shift:]
                else:
                    aligned[-shift:] = snippet[:len(snippet) + shift]

                snippets.append(aligned)

    return np.array(snippets) if snippets else np.array([])


def compare_spike_shapes(file1, file2, ch_list=None, fs=20000, window_ms=3,
                         max_spikes_per_ch=5, save_plot=None):
    """
    Compare spike shapes between two datasets (e.g., C9 vs Isogenic)

    Parameters:
    -----------
    file1, file2 : str
        Paths to the two HDF5 files
    ch_list : list or array, optional
        Channel indices to analyze (default: first 200 channels)
    fs : float
        Sampling rate (Hz)
    window_ms : float
        Spike window in milliseconds
    max_spikes_per_ch : int
        Maximum spikes per channel to extract
    save_plot : str, optional
        Path to save the plot (if None, plot is shown)

    Returns:
    --------
    results : dict
        Dictionary containing statistical comparison results
    """
    # Configuration
    window_samples = int(window_ms * fs / 1000)
    t_wave = np.arange(-window_samples, window_samples + 1) / fs * 1000  # in ms

    if ch_list is None:
        ch_list = list(range(200))  # First 200 channels

    print(f"Extracting spike snippets from {file1}...")
    all_snippets_1 = extract_spike_snippets(file1, ch_list, fs, window_samples, max_spikes_per_ch)

    print(f"Extracting spike snippets from {file2}...")
    all_snippets_2 = extract_spike_snippets(file2, ch_list, fs, window_samples, max_spikes_per_ch)

    # Check data
    if len(all_snippets_1) == 0 or len(all_snippets_2) == 0:
        raise ValueError("One or both datasets contain no valid spikes.")

    print(f"Dataset 1: {len(all_snippets_1)} spikes")
    print(f"Dataset 2: {len(all_snippets_2)} spikes")

    # Compute grand averages and SEMs
    grand_avg_1 = np.mean(all_snippets_1, axis=0)
    grand_sem_1 = np.std(all_snippets_1, axis=0, ddof=1) / np.sqrt(len(all_snippets_1))

    grand_avg_2 = np.mean(all_snippets_2, axis=0)
    grand_sem_2 = np.std(all_snippets_2, axis=0, ddof=1) / np.sqrt(len(all_snippets_2))

    # Pointwise t-test (two-sample, unequal variance - Welch's t-test)
    p_values = np.zeros(len(t_wave))
    t_stats = np.zeros(len(t_wave))

    for i in range(len(t_wave)):
        t_stat, p_val = stats.ttest_ind(all_snippets_1[:, i], all_snippets_2[:, i],
                                        equal_var=False, nan_policy='omit')
        t_stats[i] = t_stat
        p_values[i] = p_val

    # Correct for multiple comparisons (Bonferroni)
    alpha = 0.05
    # FDR correction if you want (requires statsmodels or use Benjamini-Hochberg)
    # For now, use Bonferroni
    signif_idx = p_values < (alpha / len(t_wave))

    # Plot
    plt.figure(figsize=(10, 6))

    # Plot condition 1 (C9) - blue line + shaded SEM
    h1_line, = plt.plot(t_wave, grand_avg_1, 'b-', linewidth=2, label='C9')
    plt.fill_between(t_wave,
                     grand_avg_1 - grand_sem_1,
                     grand_avg_1 + grand_sem_1,
                     color='b', alpha=0.2)

    # Plot condition 2 (Isogenic) - red line + shaded SEM
    h2_line, = plt.plot(t_wave, grand_avg_2, 'r-', linewidth=2, label='Isogenic')
    plt.fill_between(t_wave,
                     grand_avg_2 - grand_sem_2,
                     grand_avg_2 + grand_sem_2,
                     color='r', alpha=0.2)

    # Mark significant time points
    if np.any(signif_idx):
        y_max = np.max([grand_avg_1 + grand_sem_1, grand_avg_2 + grand_sem_2])
        y_top = y_max * 1.1
        plt.plot(t_wave[signif_idx], y_top * np.ones(np.sum(signif_idx)),
                 'k*', markersize=8, label='p < 0.05 (Bonferroni)')

    plt.xlabel('Time (ms)')
    plt.ylabel('Voltage (µV)')
    plt.title(f'Average Spike Shapes: {len(all_snippets_1)} vs {len(all_snippets_2)} Spikes')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    plt.xlim([-2, 2])
    plt.tight_layout()

    if save_plot:
        plt.savefig(save_plot, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_plot}")
    else:
        plt.show()

    # Return results
    results = {
        'snippets_1': all_snippets_1,
        'snippets_2': all_snippets_2,
        'grand_avg_1': grand_avg_1,
        'grand_avg_2': grand_avg_2,
        'grand_sem_1': grand_sem_1,
        'grand_sem_2': grand_sem_2,
        'p_values': p_values,
        't_stats': t_stats,
        'signif_idx': signif_idx,
        'n_spikes_1': len(all_snippets_1),
        'n_spikes_2': len(all_snippets_2)
    }

    return results


def compare_burst_rates(burst_rates_1, burst_rates_2, label1='Organoid A', label2='Organoid B'):
    """
    Compare burst rates between two conditions using Welch's t-test

    Parameters:
    -----------
    burst_rates_1, burst_rates_2 : array-like
        Burst rates for each condition (bursts/sec)
    label1, label2 : str
        Labels for the two conditions

    Returns:
    --------
    results : dict
        Statistical test results
    """
    # Remove NaNs
    burst_rates_clean_1 = burst_rates_1[~np.isnan(burst_rates_1)]
    burst_rates_clean_2 = burst_rates_2[~np.isnan(burst_rates_2)]

    # Perform Welch's t-test (unequal variances)
    t_stat, p_value = stats.ttest_ind(burst_rates_clean_1, burst_rates_clean_2,
                                      equal_var=False, nan_policy='omit')

    # Calculate degrees of freedom for Welch's t-test
    n1, n2 = len(burst_rates_clean_1), len(burst_rates_clean_2)
    v1, v2 = np.var(burst_rates_clean_1, ddof=1), np.var(burst_rates_clean_2, ddof=1)

    # Welch-Satterthwaite equation for degrees of freedom
    df = ((v1 / n1 + v2 / n2) ** 2) / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))

    # Display results
    print('\n' + '=' * 50)
    print('BURST RATE COMPARISON')
    print('=' * 50)
    print(
        f'{label1} (mean ± std): {np.mean(burst_rates_clean_1):.4f} ± {np.std(burst_rates_clean_1):.4f} bursts/sec (n = {n1})')
    print(
        f'{label2} (mean ± std): {np.mean(burst_rates_clean_2):.4f} ± {np.std(burst_rates_clean_2):.4f} bursts/sec (n = {n2})')
    print(f"Welch's t-test: t({df:.1f}) = {t_stat:.3f}, p = {p_value:.4f}")

    if p_value < 0.05:
        print('✅ Significant difference (p < 0.05)')
    else:
        print('❌ No significant difference (p >= 0.05)')

    # Return results
    return {
        't_stat': t_stat,
        'p_value': p_value,
        'df': df,
        'mean_1': np.mean(burst_rates_clean_1),
        'mean_2': np.mean(burst_rates_clean_2),
        'std_1': np.std(burst_rates_clean_1),
        'std_2': np.std(burst_rates_clean_2),
        'n_1': n1,
        'n_2': n2
    }


def compare_spikes_per_burst(spikes_per_burst_1, spikes_per_burst_2,
                             label1='Organoid A', label2='Organoid B'):
    """
    Compare spikes per burst between two conditions

    Parameters:
    -----------
    spikes_per_burst_1, spikes_per_burst_2 : array-like
        Number of spikes per burst for each condition
    label1, label2 : str

    Returns:
    --------
    results : dict
        Statistical test results
    """
    # Flatten arrays and remove any NaNs
    x1 = np.array(spikes_per_burst_1).flatten()
    x2 = np.array(spikes_per_burst_2).flatten()

    x1 = x1[~np.isnan(x1)]
    x2 = x2[~np.isnan(x2)]

    if len(x1) == 0 or len(x2) == 0:
        print('⚠️  Not enough burst data to compare "spikes per burst".')
        return None

    # Welch's t-test
    t_stat_t, p_value_t = stats.ttest_ind(x1, x2, equal_var=False, nan_policy='omit')

    # Calculate degrees of freedom
    n1, n2 = len(x1), len(x2)
    v1, v2 = np.var(x1, ddof=1), np.var(x2, ddof=1)
    df_t = ((v1 / n1 + v2 / n2) ** 2) / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))

    # Mann-Whitney U test (non-parametric)
    u_stat, p_value_mw = stats.mannwhitneyu(x1, x2, alternative='two-sided')

    print('\n' + '=' * 50)
    print('SPIKES PER BURST COMPARISON')
    print('=' * 50)
    print(f'{label1}: {np.mean(x1):.2f} ± {np.std(x1):.2f} (n = {n1} bursts)')
    print(f'{label2}: {np.mean(x2):.2f} ± {np.std(x2):.2f} (n = {n2} bursts)')
    print(f"Welch's t-test: t({df_t:.1f}) = {t_stat_t:.3f}, p = {p_value_t:.4f}")
    print(f"Mann-Whitney U: U = {u_stat:.0f}, p = {p_value_mw:.4f}")

    return {
        't_test': {'t_stat': t_stat_t, 'p_value': p_value_t, 'df': df_t},
        'mann_whitney': {'u_stat': u_stat, 'p_value': p_value_mw},
        'mean_1': np.mean(x1), 'mean_2': np.mean(x2),
        'std_1': np.std(x1), 'std_2': np.std(x2),
        'n_1': n1, 'n_2': n2
    }


def compare_burst_durations(durations_1, durations_2,
                            label1='Organoid A', label2='Organoid B'):
    """
    Compare burst durations between two conditions

    Parameters:
    -----------
    durations_1, durations_2 : array-like
        Burst durations in ms for each condition
    label1, label2 : str

    Returns:
    --------
    results : dict
        Statistical test results
    """
    # Flatten arrays and remove NaNs
    x1 = np.array(durations_1).flatten()
    x2 = np.array(durations_2).flatten()

    x1 = x1[~np.isnan(x1)]
    x2 = x2[~np.isnan(x2)]

    if len(x1) == 0 or len(x2) == 0:
        print('⚠️  Not enough burst data to compare "burst durations".')
        return None

    # Welch's t-test
    t_stat_t, p_value_t = stats.ttest_ind(x1, x2, equal_var=False, nan_policy='omit')

    # Calculate degrees of freedom
    n1, n2 = len(x1), len(x2)
    v1, v2 = np.var(x1, ddof=1), np.var(x2, ddof=1)
    df_t = ((v1 / n1 + v2 / n2) ** 2) / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))

    # Mann-Whitney U test
    u_stat, p_value_mw = stats.mannwhitneyu(x1, x2, alternative='two-sided')

    print('\n' + '=' * 50)
    print('BURST DURATION COMPARISON')
    print('=' * 50)
    print(f'{label1}: {np.mean(x1):.2f} ± {np.std(x1):.2f} ms (n = {n1} bursts)')
    print(f'{label2}: {np.mean(x2):.2f} ± {np.std(x2):.2f} ms (n = {n2} bursts)')
    print(f"Welch's t-test: t({df_t:.1f}) = {t_stat_t:.3f}, p = {p_value_t:.4f}")
    print(f"Mann-Whitney U: U = {u_stat:.0f}, p = {p_value_mw:.4f}")

    return {
        't_test': {'t_stat': t_stat_t, 'p_value': p_value_t, 'df': df_t},
        'mann_whitney': {'u_stat': u_stat, 'p_value': p_value_mw},
        'mean_1': np.mean(x1), 'mean_2': np.mean(x2),
        'std_1': np.std(x1), 'std_2': np.std(x2),
        'n_1': n1, 'n_2': n2
    }


def compare_isi_distributions(isi_1, isi_2, label1='Organoid A', label2='Organoid B'):
    """
    Compare ISI distributions between two conditions

    Parameters:
    -----------
    isi_1, isi_2 : array-like
        ISI values in ms for each condition
    label1, label2 : str

    Returns:
    --------
    results : dict
        Statistical test results
    """
    # Remove NaNs and ensure arrays are 1D
    data_A = np.array(isi_1).flatten()
    data_B = np.array(isi_2).flatten()

    data_A = data_A[~np.isnan(data_A)]
    data_B = data_B[~np.isnan(data_B)]

    # Filter to reasonable range (0-2000 ms)
    data_A = data_A[(data_A >= 0) & (data_A <= 2000)]
    data_B = data_B[(data_B >= 0) & (data_B <= 2000)]

    # 1. Parametric tests
    # Compare means (Welch's t-test)
    t_stat_mean, p_t_mean = stats.ttest_ind(data_A, data_B, equal_var=False, nan_policy='omit')

    # Compare variances (F-test for variance ratio)
    if len(data_A) > 1 and len(data_B) > 1:
        f_stat = np.var(data_A, ddof=1) / np.var(data_B, ddof=1)
        p_f_var = stats.f.sf(f_stat, len(data_A) - 1, len(data_B) - 1) * 2  # two-tailed
    else:
        f_stat, p_f_var = np.nan, np.nan

    # 2. Non-parametric tests
    # Mann-Whitney U test for distribution comparison
    u_stat, p_u = stats.mannwhitneyu(data_A, data_B, alternative='two-sided')

    # 3. Display results
    print('\n' + '=' * 50)
    print('ISI DISTRIBUTION COMPARISON')
    print('=' * 50)
    print(f'{label1}:')
    print(f'  Mean: {np.mean(data_A):.1f} ms, Median: {np.median(data_A):.1f} ms')
    print(f'  Std: {np.std(data_A):.1f} ms, n = {len(data_A)} ISIs')
    print(f'{label2}:')
    print(f'  Mean: {np.mean(data_B):.1f} ms, Median: {np.median(data_B):.1f} ms')
    print(f'  Std: {np.std(data_B):.1f} ms, n = {len(data_B)} ISIs')
    print('\nStatistical Tests:')
    print(f'  Mean comparison (Welch\'s t-test): t = {t_stat_mean:.3f}, p = {p_t_mean:.4f}')
    print(f'  Distribution comparison (Mann-Whitney U): U = {u_stat:.0f}, p = {p_u:.4f}')
    if not np.isnan(p_f_var):
        print(f'  Variance comparison (F-test): F = {f_stat:.3f}, p = {p_f_var:.4f}')

    # Create comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Histogram comparison
    bins = np.linspace(0, 2000, 100)
    axes[0].hist(data_A, bins=bins, alpha=0.5, color='blue', label=label1, density=True)
    axes[0].hist(data_B, bins=bins, alpha=0.5, color='red', label=label2, density=True)
    axes[0].set_xlabel('ISI (ms)')
    axes[0].set_ylabel('Density')
    axes[0].set_title('ISI Distribution Comparison')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Cumulative distribution
    sorted_A = np.sort(data_A)
    sorted_B = np.sort(data_B)
    cum_A = np.arange(1, len(sorted_A) + 1) / len(sorted_A)
    cum_B = np.arange(1, len(sorted_B) + 1) / len(sorted_B)

    axes[1].plot(sorted_A, cum_A, 'b-', linewidth=2, label=label1)
    axes[1].plot(sorted_B, cum_B, 'r-', linewidth=2, label=label2)
    axes[1].set_xlabel('ISI (ms)')
    axes[1].set_ylabel('Cumulative Probability')
    axes[1].set_title('Cumulative Distribution Functions')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim([0, 1000])  # Focus on first 1000 ms

    plt.tight_layout()
    plt.show()

    return {
        'mean_comparison': {'t_stat': t_stat_mean, 'p_value': p_t_mean},
        'variance_comparison': {'f_stat': f_stat, 'p_value': p_f_var},
        'distribution_comparison': {'u_stat': u_stat, 'p_value': p_u},
        'stats_1': {
            'mean': np.mean(data_A), 'median': np.median(data_A),
            'std': np.std(data_A), 'n': len(data_A)
        },
        'stats_2': {
            'mean': np.mean(data_B), 'median': np.median(data_B),
            'std': np.std(data_B), 'n': len(data_B)
        }
    }


def run_full_statistical_comparison(file_c9, file_isogenic, results_folder,
                                    ch_list=None, fs=20000, window_ms=3):
    """
    Run full statistical comparison between C9 and Isogenic datasets

    Parameters:
    -----------
    file_c9, file_isogenic : str
        Paths to C9 and Isogenic HDF5 files
    results_folder : str
        Folder to save comparison plots
    ch_list : list, optional
        Channel indices to analyze
    fs : float
        Sampling rate
    window_ms : float
        Spike window in ms
    """
    import os
    import pickle

    if not os.path.exists(results_folder):
        os.makedirs(results_folder)

    print('=' * 60)
    print('RUNNING FULL STATISTICAL COMPARISON: C9 vs ISOGENIC')
    print('=' * 60)

    # 1. Compare spike shapes
    print('\n1. Comparing spike shapes...')
    spike_shape_results = compare_spike_shapes(
        file_c9, file_isogenic, ch_list=ch_list, fs=fs, window_ms=window_ms,
        save_plot=os.path.join(results_folder, 'spike_shape_comparison.png')
    )

    # 2. Load burst analysis results (assuming they were saved by the main analysis)
    burst_results_c9 = np.load(os.path.join(results_folder, 'burst_comparison_results_c9.npy'),
                               allow_pickle=True).item()
    burst_results_iso = np.load(os.path.join(results_folder.replace('c9', 'iso'),
                                             'burst_comparison_results_iso.npy'),
                                allow_pickle=True).item()

    # 3. Compare burst rates (standard parameters)
    print('\n2. Comparing burst rates...')
    burst_rates_c9 = burst_results_c9['standard_params']['burst_rates']
    burst_rates_iso = burst_results_iso['standard_params']['burst_rates']
    burst_rate_results = compare_burst_rates(burst_rates_c9, burst_rates_iso,
                                             'C9', 'Isogenic')

    # 4. Compare spikes per burst
    print('\n3. Comparing spikes per burst...')
    spikes_per_burst_c9 = burst_results_c9['standard_params']['all_spikes_per_burst']
    spikes_per_burst_iso = burst_results_iso['standard_params']['all_spikes_per_burst']
    spikes_per_burst_results = compare_spikes_per_burst(
        spikes_per_burst_c9, spikes_per_burst_iso, 'C9', 'Isogenic'
    )

    # 5. Compare burst durations
    print('\n4. Comparing burst durations...')
    durations_c9 = burst_results_c9['standard_params']['all_durations']
    durations_iso = burst_results_iso['standard_params']['all_durations']
    burst_duration_results = compare_burst_durations(
        durations_c9, durations_iso, 'C9', 'Isogenic'
    )

    # 6. Load ISI results
    print('\n5. Comparing ISI distributions...')
    # Assuming ISI data was saved somewhere, you might need to load it differently
    # This is a placeholder - adjust based on how you save ISI data
    try:
        isi_data_c9 = np.load(os.path.join(results_folder, 'isi_data_c9.npy'),
                              allow_pickle=True).item()
        isi_data_iso = np.load(os.path.join(results_folder.replace('c9', 'iso'),
                                            'isi_data_iso.npy'),
                               allow_pickle=True).item()

        isi_c9 = isi_data_c9['all_ISIs_ms_clean']
        isi_iso = isi_data_iso['all_ISIs_ms_clean']
        isi_results = compare_isi_distributions(isi_c9, isi_iso, 'C9', 'Isogenic')
    except FileNotFoundError:
        print("⚠️  ISI data files not found. Skipping ISI comparison.")
        isi_results = None

    # Save all results
    all_results = {
        'spike_shape': spike_shape_results,
        'burst_rates': burst_rate_results,
        'spikes_per_burst': spikes_per_burst_results,
        'burst_durations': burst_duration_results,
        'isi': isi_results
    }

    results_file = os.path.join(results_folder, 'full_statistical_comparison.pkl')
    with open(results_file, 'wb') as f:
        pickle.dump(all_results, f)

    print(f'\n✅ All comparison results saved to: {results_file}')

    return all_results


# Example usage from run_analysis.py:
if __name__ == "__main__":
    # Example paths
    file_c9 = r'D:\temp_brw\trace_uV_cleaned_c9.h5'
    file_isogenic = r'D:\temp_brw\trace_uV_cleaned_iso.h5'
    results_folder = r'D:\Segni files\figures and results\comparison'

    # Run comparison
    results = run_full_statistical_comparison(
        file_c9=file_c9,
        file_isogenic=file_isogenic,
        results_folder=results_folder,
        ch_list=list(range(200)),  # First 200 channels
        fs=20000,
        window_ms=3
    )