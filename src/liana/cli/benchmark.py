# -*- coding: utf-8 -*-
import argparse
import os
import time
import csv
import pickle
import lmdb
import numpy as np
import tempfile
import subprocess
import io
import logging
import json
import gc
import threading
import psutil
from pathlib import Path
from typing import List, Tuple, Optional
from tqdm import tqdm

import torch

# Your liana modeling modules
from liana.models.layers import ConvGCNUNet
from liana.models.regressors import UNetRegressor
from popgenml import pgml
import zlib

# Tree seq tools
from popgenml.data import PGTreeSequence, relate, singer
from popgenml.data.functions import flip

from liana import liana

def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark Relate vs Custom GCN-UNet + Rust Builder on LMDB simulations.")
    
    # I/O Arguments
    parser.add_argument("-i", "--input", type=str, required=True,
                    help="Path to a single LMDB or a directory containing multiple LMDBs.")
    parser.add_argument("-o", "--output", type=str, required=True,
                        help="Path to save the benchmark results CSV.")
    parser.add_argument("--verbose", action="store_true", help="Print inference progress.")
    parser.add_argument("--haploid", action="store_true", help="use if haploid data.")
    parser.add_argument("--thin", default = 20, type = int)
    
    # Benchmarking Targets
    parser.add_argument("-b", "--bench_against", choices=['all', 'singer', 'relate', 'none'], default='all',
                        help="Which baseline tools to benchmark against Liana. Default is 'all'.")
    
    # Samples Argument
    parser.add_argument("-n", "--n_samples", type=int, default=None,
                        help="Number of replicates/chunks to process per database. Defaults to all.")
    
    parser.add_argument("--n", default = 2, type = int, help = "number of diploid pairs to evaluate on")
    
    # Rust Builder Argument
    parser.add_argument("--tsq_builder", default="./target/release/tsq_builder",
                        help="Path to the compiled Rust tsq_builder executable.")
    
    # Genetic Parameters (Fallbacks)
    parser.add_argument("--mu", default=1.5e-8, type=float, help="Default mutation rate.")
    parser.add_argument("--r", default=1.007e-8, type=float, help="Default recombination rate.")
    
    # Custom Model Arguments 
    parser.add_argument("-w", "--weights", default="models/n16_k11_cheby/best_model.pth", help="Path to PyTorch weights")
    parser.add_argument("--two_pop", action = "store_true", help = "For two-pop data.  Assumes the same number of haploids in each population when downsampling to 2*n haploids")
    parser.add_argument("--skip_liana", action="store_true", help="Skip running the Liana model entirely.")
    parser.add_argument("--L", default=2.5e6, type=float, help="length in bp of simulated chroms")
    parser.add_argument(
        "--save_preds",
        type=str,
        default=None,
        help="Optional directory to save per-replicate prediction diagnostics (JSONL summaries and pickled PGTreeSequences).",
    )
    
    args = parser.parse_args()
    
    # Force logging to INFO so memory logs always show, even without --verbose
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=log_level, format='%(levelname)s: %(message)s')
        
    return args

def log_mem(step_name):
    """Helper function to log current memory usage in MB."""
    process = psutil.Process(os.getpid())
    mem_mb = process.memory_info().rss / (1024 ** 2)
    logging.info(f"[MEMORY] {step_name}: {mem_mb:.2f} MB")

def _read_vmhwm_bytes(pid: int) -> int:
    """Reads kernel peak RSS (VmHWM) in bytes from /proc/<pid>/status on Linux."""
    try:
        with open(f"/proc/{pid}/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0

class PeakMemoryMonitor:
    """
    Context manager that samples peak RSS (in MB) of the current process and
    all descendant subprocesses (e.g., Relate, RelateCoalescentRate, SINGER),
    plus optional CUDA peak VRAM.
    """
    def __init__(self, interval: float = 0.01, track_gpu: bool = False):
        self.interval = interval
        self.track_gpu = track_gpu and torch.cuda.is_available()
        self._proc = psutil.Process(os.getpid())
        self._stop = threading.Event()
        self._thread = None
        self.baseline_self_mb = 0.0
        self.peak_self_mb = 0.0
        self.peak_self_delta_mb = 0.0
        self.peak_children_mb = 0.0
        self.peak_total_mb = 0.0
        self.peak_gpu_mb = 0.0

    def _sample(self):
        try:
            self_bytes = self._proc.memory_info().rss
        except psutil.Error:
            self_bytes = 0
        child_bytes = 0
        try:
            for child in self._proc.children(recursive=True):
                try:
                    rss = child.memory_info().rss
                    hwm = _read_vmhwm_bytes(child.pid)
                    child_bytes += max(rss, hwm)
                except psutil.Error:
                    continue
        except psutil.Error:
            pass

        self_mb = self_bytes / (1024 ** 2)
        child_mb = child_bytes / (1024 ** 2)
        total_mb = self_mb + child_mb
        delta_mb = max(0.0, self_mb - self.baseline_self_mb)

        if self_mb > self.peak_self_mb:
            self.peak_self_mb = self_mb
        if delta_mb > self.peak_self_delta_mb:
            self.peak_self_delta_mb = delta_mb
        if child_mb > self.peak_children_mb:
            self.peak_children_mb = child_mb
        if total_mb > self.peak_total_mb:
            self.peak_total_mb = total_mb

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def __enter__(self):
        try:
            self.baseline_self_mb = self._proc.memory_info().rss / (1024 ** 2)
        except psutil.Error:
            self.baseline_self_mb = 0.0
        self.peak_self_mb = self.baseline_self_mb
        self.peak_total_mb = self.baseline_self_mb
        if self.track_gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._sample()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.track_gpu:
            torch.cuda.synchronize()
            self.peak_gpu_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        return False

def watterson_estimate_N(S, n, mu, L):
    """Computes Watterson's estimate for the diploid effective population size (N)."""
    if S == 0 or n <= 1:
        return 10000.0
    a_n = sum(1.0 / i for i in range(1, n))
    return S / (4.0 * mu * L * a_n)

def find_lmdb_envs(target_path):
    target = Path(target_path)
    if target.suffix == '.lmdb' or (target.is_dir() and (target / "data.mdb").exists()):
        return [target]
    if target.is_dir():
        envs = list(target.rglob("*.lmdb")) + [p.parent for p in target.rglob("data.mdb")]
        return list(set(envs))
    return []

def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)

def _summarize_ts(ts: PGTreeSequence) -> dict:
    snps = np.asarray(ts.snps, dtype=np.int64)
    bps = np.cumsum(snps)[:-1].tolist() if len(snps) > 1 else []
    return {
        "num_trees": int(ts.num_trees),
        "total_snps": int(snps.sum()) if len(snps) else 0,
        "snps_per_tree_min": int(snps.min()) if len(snps) else 0,
        "snps_per_tree_median": float(np.median(snps)) if len(snps) else 0.0,
        "snps_per_tree_mean": float(snps.mean()) if len(snps) else 0.0,
        "snps_per_tree_max": int(snps.max()) if len(snps) else 0,
        "n_zero_snp_trees": int(np.sum(snps == 0)) if len(snps) else 0,
        "n_single_snp_trees": int(np.sum(snps == 1)) if len(snps) else 0,
        "breakpoints": bps,
    }

def _save_prediction_artifacts(
    save_dir: Path,
    db_path: Path,
    key_str: str,
    metadata: dict,
    pos: np.ndarray,
    sim_L: float,
    row: dict,
    ts_true: PGTreeSequence,
    ts_liana: Optional[PGTreeSequence] = None,
    ts_relate: Optional[PGTreeSequence] = None,
    ts_singer: Optional[PGTreeSequence] = None,
):
    preds_dir = save_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    db_stem = db_path.stem
    safe_key = key_str.replace("/", "_")

    true_summary = _summarize_ts(ts_true)
    record = {
        "db_name": db_path.name,
        "key": key_str,
        "metadata": _json_safe(metadata),
        "metrics": _json_safe(row),
        "true": true_summary,
    }
    for name, ts_est in [("liana", ts_liana), ("relate", ts_relate), ("singer", ts_singer)]:
        if ts_est is not None:
            est_summary = _summarize_ts(ts_est)
            est_summary["ntrees_signed_err"] = est_summary["num_trees"] - true_summary["num_trees"]
            est_summary["ntrees_abs_err"] = abs(est_summary["ntrees_signed_err"])
            record[name] = est_summary

    summary_path = save_dir / f"{db_stem}_summary.jsonl"
    with open(summary_path, "a") as sf:
        sf.write(json.dumps(record) + "\n")

    pkl_payload = {
        "db_name": db_path.name,
        "key": key_str,
        "metadata": metadata,
        "metrics": row,
        "pos": pos,
        "pos_bp": pos * sim_L,
        "ts_true": ts_true,
        "ts_liana": ts_liana,
        "ts_relate": ts_relate,
        "ts_singer": ts_singer,
    }
    pkl_path = preds_dir / f"{db_stem}__{safe_key}.pkl"
    with open(pkl_path, "wb") as pf:
        pickle.dump(pkl_payload, pf, protocol=pickle.HIGHEST_PROTOCOL)

def summarize_results(csv_path: str, run_relate: bool, run_singer: bool):
    # [Unchanged]
    pass

def main():
    args = parse_args()
    
    # Establish which baselines to run
    run_relate = args.bench_against in ['all', 'relate']
    run_singer = args.bench_against in ['all', 'singer']
    
    # ---------------------------------------------------------
    # Load Model Hyperparameters from JSON
    # ---------------------------------------------------------
    weights_path = Path(args.weights)
    json_path = weights_path.parent / "arguments.json"
    
    if json_path.exists():
        with open(json_path, "r") as f:
            config = json.load(f)
            parsed_args = config.get("parsed_args", {})
            
            for key, value in parsed_args.items():
                if not (key in ["weights", "n", "save_preds"]):
                    setattr(args, key, value)
                
        if hasattr(args, 'L'):
            args.window_size = args.L
            
        logging.info(f"Successfully loaded model hyper-parameters from {json_path}")
    else:
        logging.warning(f"arguments.json not found at {json_path}!")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using {device} for liana model inference")

    if '.lmdb' in args.input:
        lmdb_paths = [Path(args.input)]
    else:
        lmdb_paths = sorted(find_lmdb_envs(args.input))
        if not lmdb_paths:
            print(f"No valid LMDB environments found at: {args.input}")
            return
        print(f"Found {len(lmdb_paths)} LMDB environment(s). Starting benchmark...")

    save_preds_dir = Path(args.save_preds) if args.save_preds else None
    if save_preds_dir is not None:
        save_preds_dir.mkdir(parents=True, exist_ok=True)
        logging.info(f"Saving per-replicate prediction diagnostics to {save_preds_dir}")

    # 3. Setup Outputs
    csv_columns = [
        'db_name', 'key', 'N_est', 
        'relate_time', 'liana_time', 'singer_time',
        'relate_peak_ram_mb', 'liana_peak_ram_mb', 'liana_peak_vram_mb', 'singer_peak_ram_mb',
        'relate_kc', 'liana_kc', 'singer_kc',
        'relate_rf', 'liana_rf', 'singer_rf',
        'relate_rms_log_coal', 'liana_rms_log_coal', 'singer_rms_log_coal',
        'relate_chamfer', 'liana_chamfer', 'singer_chamfer',
        'relate_ntrees', 'liana_ntrees', 'singer_ntrees',
        'relate_kl', 'liana_kl', 'singer_kl'
    ]
    
    with open(args.output, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=csv_columns)
        writer.writeheader()

        for db_path in tqdm(lmdb_paths, desc=f"Processing databases"):
            env = lmdb.open(str(db_path), readonly=True, lock=False)
            
            with env.begin() as txn:
                cursor = txn.cursor()
                keys = [key for key, _ in cursor]
                if args.n_samples is not None:
                    keys = keys[:args.n_samples]
                    
                #log_mem(f"Before DB loop ({len(keys)} keys loaded)")

                for key in keys:
                    #log_mem(f"Start of loop (Key: {key.decode('ascii')})")
                    value = txn.get(key)
                    key_str = key.decode('ascii')
                    
                    try:
                        try:
                            raw_bytes = zlib.decompress(value)
                        except zlib.error:
                            raw_bytes = value
                        data = pickle.loads(raw_bytes)
                    except Exception as e:
                        logging.error(f"Failed to unpickle key {key_str}: {e}")
                        continue
                        
                    #log_mem(f"After unpickling data (Key: {key_str})")

                    x = data['x'].astype(np.float32)
                    pos = data['pos']
                    params = data.get('params', {})
                    
                    ts_raw = data['ts']
                    n_diploids_total = x.shape[0] // 2
                    ii = None
                    
                    if hasattr(args, 'n') and args.n is not None and args.n < n_diploids_total:
                        paired_indices = np.array([[2*u, 2*u + 1] for u in range(n_diploids_total)], dtype=np.int32)
                        n = args.n
                        total_pairs = x.shape[0] // 2
                        
                        if args.two_pop:
                            half_n = n // 2
                            mid = total_pairs // 2
                            first_half = paired_indices[:mid]
                            last_half = paired_indices[mid:]
                            selected_pairs = np.vstack((first_half[:half_n], last_half[:half_n]))
                        else:
                            selected_pairs = paired_indices[:n]
       
                        ii = np.sort(selected_pairs.flatten())
                        x = x[ii, :]
                        
                        is_ref = (x == 0)
                        is_alt = (x == 1)
                        valid_sites = np.where(is_ref.any(axis=0) & is_alt.any(axis=0))[0]
                        
                        x = x[:, valid_sites]
                        pos = pos[valid_sites]
                        
                    x = flip(x)
                                        
                    n_samples = x.shape[0]
                    
                    mu = params.get('mu', args.mu)
                    r = params.get('r', args.r)
                    sim_L = params.get('L', args.L) 
                    
                    if isinstance(ts_raw, list):
                        ts_true = PGTreeSequence.from_tree_list(
                            ts_raw, data['intervals'], samples_to_keep=ii, positions=pos * sim_L
                        )
                    else:
                        ts_true = PGTreeSequence.from_tskit(ts_raw, ii, positions=pos * sim_L)
                    
                    N_est = watterson_estimate_N(S=len(pos), n=n_samples, mu=mu, L=sim_L)

                    relate_time, singer_time, pytorch_time = 0.0, 0.0, 0.0
                    relate_peak_ram_mb, singer_peak_ram_mb = 0.0, 0.0
                    liana_peak_ram_mb, liana_peak_vram_mb = 0.0, 0.0
                    
                    try:
                        if run_relate:
                            with PeakMemoryMonitor() as mem_mon:
                                start_time = time.perf_counter()
                                ts_est_relate = relate(x.astype(np.uint8), pos, n_samples, mu, r, sim_L, None, diploid=(not args.haploid), verbose=False)
                                relate_time = time.perf_counter() - start_time
                            relate_peak_ram_mb = max(mem_mon.peak_children_mb, mem_mon.peak_self_delta_mb)
                
                        
                        if run_singer:
                            with PeakMemoryMonitor() as mem_mon:
                                start_time = time.perf_counter()
                                ts_est_singer = next(singer(x.astype(np.uint8), pos, mu, r, sim_L, thin=args.thin))
                                singer_time = time.perf_counter() - start_time
                            singer_peak_ram_mb = max(mem_mon.peak_children_mb, mem_mon.peak_self_delta_mb)
                        
                        row = {
                            'db_name': db_path.name,
                            'key': key_str,
                            'N_est': round(N_est, 2),
                        }
                        
                        # Conditionally run Liana
                        if not args.skip_liana:
                            with PeakMemoryMonitor(track_gpu=True) as mem_mon:
                                if torch.cuda.is_available():
                                    torch.cuda.synchronize()
                                start_time = time.perf_counter()
                                ts_est_liana = liana(args.weights, x, pos, args.L, args.window_size, device_str='cuda')
                                if torch.cuda.is_available():
                                    torch.cuda.synchronize()
                                pytorch_time = time.perf_counter() - start_time
                            liana_peak_ram_mb = mem_mon.peak_total_mb
                            liana_peak_vram_mb = mem_mon.peak_gpu_mb
                            
                            row.update({
                                'liana_time': round(pytorch_time, 4),
                                'liana_peak_ram_mb': round(liana_peak_ram_mb, 2),
                                'liana_peak_vram_mb': round(liana_peak_vram_mb, 2),
                                'liana_kc': ts_est_liana.kc_distance(ts_true),
                                'liana_rf': ts_est_liana.rf_distance(ts_true),
                                'liana_rms_log_coal': ts_est_liana.rms_log_coal_error(ts_true),
                                'liana_kl': ts_est_liana.symmetric_kl_divergence(ts_true),
                                'liana_chamfer': ts_est_liana.breakpoint_chamfer_distance(ts_true),
                                'liana_ntrees': np.abs(ts_est_liana.num_trees - ts_true.num_trees),
                            })
                        
                        if run_relate:
                            row.update({
                                'relate_time': round(relate_time, 4),
                                'relate_peak_ram_mb': round(relate_peak_ram_mb, 2),
                                'relate_kc': ts_est_relate.kc_distance(ts_true),
                                'relate_rf': ts_est_relate.rf_distance(ts_true),
                                'relate_rms_log_coal': ts_est_relate.rms_log_coal_error(ts_true),
                                'relate_kl': ts_est_relate.symmetric_kl_divergence(ts_true),
                                'relate_chamfer': ts_est_relate.breakpoint_chamfer_distance(ts_true),
                                'relate_ntrees': np.abs(ts_est_relate.num_trees - ts_true.num_trees),
                            })
                            
                        if run_singer:
                            row.update({
                                'singer_time': round(singer_time, 4),
                                'singer_peak_ram_mb': round(singer_peak_ram_mb, 2),
                                'singer_kc': ts_est_singer.kc_distance(ts_true),
                                'singer_rf': ts_est_singer.rf_distance(ts_true),
                                'singer_rms_log_coal': ts_est_singer.rms_log_coal_error(ts_true),
                                'singer_kl': ts_est_singer.symmetric_kl_divergence(ts_true),
                                'singer_chamfer': ts_est_singer.breakpoint_chamfer_distance(ts_true),
                                'singer_ntrees': np.abs(ts_est_singer.num_trees - ts_true.num_trees),
                            })
                            
                        writer.writerow(row)
                  
                        csvfile.flush()
                        os.fsync(csvfile.fileno())     

                        if save_preds_dir is not None:
                            pos_bp = pos * sim_L
                            metadata = {
                                "n_samples": int(n_samples),
                                "n_snps": int(len(pos)),
                                "mu": float(mu),
                                "r": float(r),
                                "L": float(sim_L),
                                "N_est": float(N_est),
                                "haploid": bool(args.haploid),
                                "pos_bp_min": float(pos_bp[0]) if len(pos_bp) else 0.0,
                                "pos_bp_max": float(pos_bp[-1]) if len(pos_bp) else 0.0,
                                "pos_bp_span": float(pos_bp[-1] - pos_bp[0]) if len(pos_bp) else 0.0,
                                "params": params,
                            }
                            _save_prediction_artifacts(
                                save_dir=save_preds_dir,
                                db_path=db_path,
                                key_str=key_str,
                                metadata=metadata,
                                pos=pos,
                                sim_L=sim_L,
                                row=row,
                                ts_true=ts_true,
                                ts_liana=ts_est_liana if not args.skip_liana else None,
                                ts_relate=ts_est_relate if run_relate else None,
                                ts_singer=ts_est_singer if run_singer else None,
                            )
                  
                        del data, x, pos, ts_true
                        if run_relate: del ts_est_relate
                        if run_singer: del ts_est_singer
                        if not args.skip_liana: del ts_est_liana                       

                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception as e:
                        print('Error in processing {}, key: {}...:'.format(db_path.name, key_str))
                        print(e)
                        pass
                        
            env.close()
            
    summarize_results(args.output, run_relate, run_singer)
    print(f"\nBenchmarking complete. Results saved to {args.output}")

if __name__ == '__main__':
    main()