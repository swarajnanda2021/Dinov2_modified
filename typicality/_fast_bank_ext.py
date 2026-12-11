"""
Lightweight pure-C++ shared-library accelerator (loaded via ctypes) for the
sequential host loop inside FastCountedCoverageBank._update.

Why ctypes + g++ -O3 (strict IEEE-754, NO -ffast-math):
  - Compiles in ~0.15s with zero PyTorch C++ header / pybind11 / ninja overhead.
  - Atomic rename makes multi-rank torchrun initialization completely race-free.
  - Runs the exact same IEEE-754 float32 comparisons, tie-breaks (strict < / >),
    and updates as CountedCoverageBank._update, while keeping all GPU torch.cdist
    calls untouched in Python.
  - On any dirty row (evicted argmin slot), returns early at row index `t` so
    Python runs the exact 1-row GPU cdist fallback and resumes at `t`.
"""

import ctypes
import hashlib
import os
import subprocess
import tempfile

_CPP_SRC = r"""
#include <cstdint>
#include <cstring>
#include <cmath>

static inline void apply_est_col(
    int64_t t, int64_t cs, int64_t slot,
    const float* col_ptr, int64_t col_stride,
    float* de, int64_t* be, uint8_t* dirty
) {
    for (int64_t i = t + 1; i < cs; ++i) {
        float d = col_ptr[i * col_stride];
        float cur = de[i];
        int64_t cb = be[i];
        if ((d < cur) || (d == cur && slot <= cb)) {
            de[i] = d;
            be[i] = slot;
        } else if (cb == slot && d > cur) {
            dirty[i] = 1;
        }
    }
}

static inline void record_pending(
    int64_t slot, const float* src_row, int64_t K_prime,
    int32_t* slot_to_pend, int64_t* pend_slots, float* pend_rows, int64_t* p_n_pend
) {
    int32_t idx = slot_to_pend[slot];
    if (idx < 0) {
        idx = static_cast<int32_t>(*p_n_pend);
        slot_to_pend[slot] = idx;
        pend_slots[idx] = slot;
        (*p_n_pend)++;
    }
    std::memcpy(pend_rows + static_cast<int64_t>(idx) * K_prime,
                src_row, static_cast<size_t>(K_prime) * sizeof(float));
}

extern "C" int64_t bank_update_chunk(
    int64_t t_start,
    int64_t cs,
    int64_t M,
    int64_t cap,
    int64_t cap_stride,
    int64_t K_prime,
    int64_t grad_hits,
    double s_thresh,
    float eps32,
    int64_t* p_ne,
    int64_t* p_nr,
    float* est_S,
    float* est_E,
    int64_t* est_age,
    float* lam,
    int32_t* p_lam_valid,
    float* res_b,
    float* res_S,
    float* res_E,
    int64_t* res_age,
    float* res_hits,
    const float* chunk_b,
    float* de,
    int64_t* be,
    uint8_t* dirty,
    float* Dres,
    const float* G,
    int32_t* slot_to_pend,
    int64_t* pend_slots,
    float* pend_rows,
    int64_t* p_n_pend,
    int64_t* p_n_grad,
    int64_t* p_n_admits,
    int64_t* p_n_flushed,
    double* evict_lams_out,
    int64_t* p_n_evict,
    int64_t* exit_ages_out,
    int64_t* p_n_exit
) {
    int64_t ne = *p_ne;
    int64_t nr = *p_nr;
    int32_t lam_valid = *p_lam_valid;
    int64_t n_grad = *p_n_grad;
    int64_t n_admits = *p_n_admits;
    int64_t n_flushed = *p_n_flushed;
    int64_t n_evict = *p_n_evict;
    int64_t n_exit = *p_n_exit;
    const double grad_hits_d = static_cast<double>(grad_hits);

    for (int64_t t = t_start; t < cs; ++t) {
        if (ne == 0 && nr == 0) {
            int64_t slot = ne;
            record_pending(slot, chunk_b + t * K_prime, K_prime,
                           slot_to_pend, pend_slots, pend_rows, p_n_pend);
            est_S[slot] = 0.0f;
            est_E[slot] = 0.0f;
            est_age[slot] = 0;
            ne += 1;
            n_admits += 1;
            apply_est_col(t, cs, slot, G + t, cs, de, be, dirty);
            continue;
        }

        if (dirty[t]) {
            *p_ne = ne;
            *p_nr = nr;
            *p_lam_valid = lam_valid;
            *p_n_grad = n_grad;
            *p_n_admits = n_admits;
            *p_n_flushed = n_flushed;
            *p_n_evict = n_evict;
            *p_n_exit = n_exit;
            return t;
        }

        double dist_est = static_cast<double>(de[t]);
        int64_t best_est = be[t];

        int64_t best_res = -1;
        double dist_res = INFINITY;
        if (nr > 0) {
            const float* row = Dres + t * cap_stride;
            int64_t br = 0;
            float bv = row[0];
            for (int64_t j = 1; j < nr; ++j) {
                float v = row[j];
                if (v < bv) {
                    bv = v;
                    br = j;
                }
            }
            best_res = br;
            dist_res = static_cast<double>(bv);
        }

        bool in_reserve = (dist_res < dist_est);  // est wins ties
        double nearest_dist = in_reserve ? dist_res : dist_est;

        if (nearest_dist <= s_thresh) {
            if (in_reserve) {
                res_S[best_res] += 1.0f;
                res_hits[best_res] += 1.0f;
                if (static_cast<double>(res_hits[best_res]) >= grad_hits_d) {
                    int64_t r = best_res;
                    int64_t slot;
                    if (ne >= M) {
                        if (!lam_valid) {
                            for (int64_t i = 0; i < M; ++i) {
                                lam[i] = est_S[i] / (est_E[i] + eps32);
                            }
                            lam_valid = 1;
                        }
                        int64_t min_i = 0;
                        float min_v = lam[0];
                        for (int64_t i = 1; i < M; ++i) {
                            float v = lam[i];
                            if (v < min_v) {
                                min_v = v;
                                min_i = i;
                            }
                        }
                        slot = min_i;
                        evict_lams_out[n_evict++] = static_cast<double>(min_v);
                    } else {
                        slot = ne;
                        ne += 1;
                    }

                    record_pending(slot, res_b + r * K_prime, K_prime,
                                   slot_to_pend, pend_slots, pend_rows, p_n_pend);
                    est_S[slot] = res_S[r];
                    est_E[slot] = res_E[r];
                    est_age[slot] = res_age[r];
                    if (lam_valid) {
                        lam[slot] = est_S[slot] / (est_E[slot] + eps32);
                    }
                    n_grad += 1;
                    exit_ages_out[n_exit++] = res_age[r];

                    // Fold promoted reserve column r into remaining rows BEFORE shifting Dres
                    apply_est_col(t, cs, slot, Dres + r, cap_stride, de, be, dirty);

                    // Compact reserve (shift left by 1)
                    if (r < nr - 1) {
                        size_t n_shift = static_cast<size_t>(nr - 1 - r);
                        std::memmove(res_b + r * K_prime, res_b + (r + 1) * K_prime,
                                     n_shift * static_cast<size_t>(K_prime) * sizeof(float));
                        std::memmove(res_S + r, res_S + r + 1, n_shift * sizeof(float));
                        std::memmove(res_E + r, res_E + r + 1, n_shift * sizeof(float));
                        std::memmove(res_age + r, res_age + r + 1, n_shift * sizeof(int64_t));
                        std::memmove(res_hits + r, res_hits + r + 1, n_shift * sizeof(float));
                        for (int64_t i = t + 1; i < cs; ++i) {
                            float* dr = Dres + i * cap_stride;
                            std::memmove(dr + r, dr + r + 1, n_shift * sizeof(float));
                        }
                    }
                    int64_t last = nr - 1;
                    std::memset(res_b + last * K_prime, 0, static_cast<size_t>(K_prime) * sizeof(float));
                    res_S[last] = 0.0f;
                    res_E[last] = 0.0f;
                    res_age[last] = 0;
                    res_hits[last] = 0.0f;
                    nr -= 1;
                }
            } else {
                est_S[best_est] += 1.0f;
                if (lam_valid) {
                    lam[best_est] = est_S[best_est] / (est_E[best_est] + eps32);
                }
            }
        } else {
            if (ne < M) {
                int64_t slot = ne;
                record_pending(slot, chunk_b + t * K_prime, K_prime,
                               slot_to_pend, pend_slots, pend_rows, p_n_pend);
                est_S[slot] = 0.0f;
                est_E[slot] = 0.0f;
                est_age[slot] = 0;
                ne += 1;
                n_admits += 1;
                apply_est_col(t, cs, slot, G + t, cs, de, be, dirty);
            } else {
                int64_t j;
                if (nr < cap) {
                    j = nr;
                    nr += 1;
                } else {
                    int64_t max_i = 0;
                    int64_t max_v = res_age[0];
                    for (int64_t i = 1; i < nr; ++i) {
                        int64_t v = res_age[i];
                        if (v > max_v) {
                            max_v = v;
                            max_i = i;
                        }
                    }
                    j = max_i;
                    n_flushed += 1;
                    exit_ages_out[n_exit++] = res_age[j];
                }
                std::memcpy(res_b + j * K_prime, chunk_b + t * K_prime,
                            static_cast<size_t>(K_prime) * sizeof(float));
                res_S[j] = 0.0f;
                res_E[j] = 0.0f;
                res_age[j] = 0;
                res_hits[j] = 0.0f;
                for (int64_t i = t + 1; i < cs; ++i) {
                    Dres[i * cap_stride + j] = G[i * cs + t];
                }
                n_admits += 1;
            }
        }
    }

    *p_ne = ne;
    *p_nr = nr;
    *p_lam_valid = lam_valid;
    *p_n_grad = n_grad;
    *p_n_admits = n_admits;
    *p_n_flushed = n_flushed;
    *p_n_evict = n_evict;
    *p_n_exit = n_exit;
    return cs;
}
"""

_LIB = None
_TRIED = False


def _find_cxx():
    """Find a working C++ compiler from $CXX or PATH."""
    import shutil
    cands = []
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        cands.append(env_cxx)
    cands.extend(["g++", "c++", "x86_64-conda-linux-gnu-g++", "clang++", "/usr/bin/g++", "/usr/bin/c++"])
    for c in cands:
        p = shutil.which(c) if os.sep not in c else (c if os.path.isfile(c) and os.access(c, os.X_OK) else None)
        if p:
            return p
    return None


def _is_rank0():
    return os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")) == "0"


def get_bank_update_fn():
    """Return ctypes callable `bank_update_chunk` or None if compilation fails."""
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    try:
        h = hashlib.sha256(_CPP_SRC.encode("utf-8")).hexdigest()[:12]
        cache_dir = os.path.join(tempfile.gettempdir(), "dinov2_fast_bank_cache")
        os.makedirs(cache_dir, exist_ok=True)
        so_path = os.path.join(cache_dir, f"fast_bank_{h}.so")
        if not os.path.exists(so_path):
            cxx = _find_cxx()
            if cxx is None:
                if _is_rank0():
                    print("[FastCountedCoverageBank] WARNING: no C++ compiler ($CXX/g++/c++/clang++) found "
                          "on PATH; falling back to slow Python loop. Load gcc (`module load gcc`) or set CXX.",
                          flush=True)
                return None
            pid = os.getpid()
            src_tmp = os.path.join(cache_dir, f"fast_bank_{h}_{pid}.cpp")
            so_tmp = os.path.join(cache_dir, f"fast_bank_{h}_{pid}.so")
            with open(src_tmp, "w", encoding="utf-8") as f:
                f.write(_CPP_SRC)
            # Strict IEEE-754 (-O3 without -ffast-math) preserves exact bit-identity
            cmd = [cxx, "-O3", "-march=native", "-shared", "-fPIC", src_tmp, "-o", so_tmp]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            try:
                os.remove(src_tmp)
            except OSError:
                pass
            if r.returncode != 0:
                if _is_rank0():
                    print(f"[FastCountedCoverageBank] WARNING: C++ compile failed ({cxx}, rc={r.returncode}): "
                          f"{(r.stderr or '').strip()[:300]}; falling back to Python loop.", flush=True)
                return None
            os.replace(so_tmp, so_path)
        lib = ctypes.CDLL(so_path)
        fn = lib.bank_update_chunk
        c_i64 = ctypes.c_int64
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        fn.argtypes = [
            c_i64, c_i64, c_i64, c_i64, c_i64, c_i64, c_i64,
            ctypes.c_double, ctypes.c_float,
            c_i64_p, c_i64_p,
            c_f32_p, c_f32_p, c_i64_p,
            c_f32_p, c_i32_p,
            c_f32_p, c_f32_p, c_f32_p, c_i64_p, c_f32_p,
            c_f32_p,
            c_f32_p, c_i64_p, c_u8_p,
            c_f32_p, c_f32_p,
            c_i32_p, c_i64_p, c_f32_p, c_i64_p,
            c_i64_p, c_i64_p, c_i64_p,
            c_f64_p, c_i64_p,
            c_i64_p, c_i64_p,
        ]
        fn.restype = c_i64
        _LIB = fn
        if _is_rank0():
            print(f"[FastCountedCoverageBank] C++ fast path active ({so_path})", flush=True)
    except Exception as e:
        if _is_rank0():
            print(f"[FastCountedCoverageBank] WARNING: C++ fast path load error ({e}); falling back to Python loop.",
                  flush=True)
        _LIB = None
    return _LIB
