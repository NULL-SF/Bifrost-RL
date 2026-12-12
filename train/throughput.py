"""Route Stage 3 inference between ResNet-MCTS and PVS-NNUE using measured speed.
Share startup checks and sustained-throughput monitoring with Stage 4 export."""
import math
import time
import pvs_engine as cpu


# --- Share throughput measurements and CPU fallback decisions between players ---
class MCTSThroughputRouting:
    # --- Validate speed thresholds and initialize routing measurements ---
    def _configure_throughput_routing(self, r_min=0.0, s_abs_min=0.0, enabled=False):
        self.r_min = float(r_min)
        self.s_abs_min = float(s_abs_min)
        if (not math.isfinite(self.r_min) or self.r_min < 0.0
                or not math.isfinite(self.s_abs_min) or self.s_abs_min < 0.0):
            raise ValueError("Routing thresholds must be finite and nonnegative")
        self.enable_throughput_failover = bool(enabled or self.r_min > 0 or self.s_abs_min > 0)
        self.cpu_pvs_nps = 1000000.0
        self.init_gpu_sims_s = 0.0
        self.init_r_ratio = 0.0
        self.low_perf_streak = 0

    # --- Measure CPU search speed and clear benchmark search state ---
    def _benchmark_cpu_pvs_nps(self):
        self.s_i8[:81] = cpu.INIT_ARR
        self.s_u64[cpu.O64_HIST] = cpu.compute_zobrist(cpu.INIT_ARR, True, cpu.ZOBRIST_TABLE)
        t0 = time.perf_counter()
        try:
            _, _, nodes, _ = cpu.search_root_packed(
                5, -cpu.WIN_SCORE, cpu.WIN_SCORE, True, -30, 1, self.use_nnue, 0, t0 + 0.4,
                self.s_i8, self.s_i16, self.s_i32, self.s_u64, self.s_f32, self.w_f32)
            return max(50000.0, float(nodes) / max(1e-4, time.perf_counter() - t0))
        finally:
            self.s_i8[cpu.O8_TT_FLAG:cpu.O8_TT_FLAG + cpu.TT_SIZE] = cpu.TT_EMPTY
            self.s_i16[cpu.O16_KILLERS:cpu.O16_KILLERS + cpu.MAX_PLY * 2] = -1
            self.s_i16[cpu.O16_CM:cpu.O16_CM + 6561] = -1
            self.s_i32[cpu.O32_HIST_TBL:cpu.O32_HIST_TBL + 2 * 6561] = 0

    # --- Compare startup GPU throughput with absolute and CPU-relative thresholds ---
    def _apply_initial_throughput_gate(self, batches, elapsed):
        self.full_batch_s = max(0.001, float(elapsed) / float(batches))
        self.init_gpu_sims_s = float(batches * self.batch_size) / max(1e-4, float(elapsed))
        self.init_r_ratio = self.init_gpu_sims_s / (self.cpu_pvs_nps / 1e6)
        if self.enable_throughput_failover and (
                self.init_gpu_sims_s < self.s_abs_min or self.init_r_ratio < self.r_min):
            self._release_gpu()
        else:
            self.use_gpu = True

    # --- Switch to CPU after repeated low GPU throughput measurements ---
    def _monitor_throughput(self, n_sims, search_dt):
        """Fail over after two consecutive slow qualifying moves.

        Qualifying moves have n_sims >= 64 and search_dt >= 0.15s; shorter
        moves are skipped to avoid timer-jitter false triggers.
        """
        if self.enable_throughput_failover and n_sims >= 64 and search_dt >= 0.15:
            sims_s = float(n_sims) / search_dt
            ratio = sims_s / (self.cpu_pvs_nps / 1e6)
            if ratio < self.r_min * 0.80 or sims_s < self.s_abs_min * 0.80:
                self.low_perf_streak += 1
                if self.low_perf_streak >= 2:
                    self._release_gpu()
            else:
                self.low_perf_streak = 0

    # --- Release GPU resources and enable CPU search ---
    def _release_gpu(self):
        self.use_gpu = False
        self.use_cuda_graph = False
        # Drop every GPU tensor/graph reference before clearing the allocator.
        for name in ("resnet", "cuda_graph", "cg_static_x", "cg_static_p32",
                     "cg_static_vatt", "cg_out_p_pin", "cg_out_v_pin",
                     "cg_out_p_np", "cg_out_v_np", "b_feats_pin"):
            setattr(self, name, None)
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
