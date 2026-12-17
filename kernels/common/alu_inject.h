#ifndef PANTHEON_ALU_INJECT_H
#define PANTHEON_ALU_INJECT_H

#include "common.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

// --alu_spec: a software model of a defective arithmetic unit, for evaluating
// whether the compute workloads can see one.
//
// Production studies of defective GPUs report that the wrong results come
// mostly from arithmetic units, are tied to one part of the chip, and appear
// only for some input values. This header models exactly that and nothing
// more: an operation of the chosen kind (FP32 FMA, FP64 FMA, or a matrix
// multiply-accumulate) that executes on the chosen streaming multiprocessor,
// in a chosen lane, with an operand whose binary exponent lies in a chosen
// range, returns its result with some bits flipped.
//
// Unlike --inject_spec, the fault is not tied to the pass being checked. It
// applies to every launch, including the pass a workload uses as its own
// reference, because a real defect would. Nothing is done to the hardware.
//
// Spec: comma-separated key=value pairs.
//   op=fp32|fp64|mma   the unit (required)
//   sm=N               the streaming multiprocessor (required)
//   lanes=0xM          lanes of a warp that are affected (default all 32)
//   exp=LO:HI          trigger: the operand's unbiased binary exponent is in
//                      LO..HI, i.e. 2^LO <= |x| < 2^(HI+1). Zero and
//                      subnormals count as -127 (fp32) / -1023 (fp64).
//                      Default: every normal number.
//   mask=0xM           result bits flipped (default: the top mantissa bit)
//   gt=PATH            append the ground-truth line to PATH
//
// For mma the trigger value is the accumulator element after the multiply.

enum { PANTHEON_ALU_NONE = 0, PANTHEON_ALU_FP32 = 1, PANTHEON_ALU_FP64 = 2, PANTHEON_ALU_MMA = 3 };

struct PantheonAlu {
    int op;
    int sm;
    unsigned int lanes;
    int lo, hi;
    unsigned long long mask;
};

__device__ __forceinline__ unsigned int pantheon_smid() {
#if defined(__CUDA_ARCH__)
    unsigned int r;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
    return r;
#else
    return 0;
#endif
}

__device__ __forceinline__ bool pantheon_alu_on_unit(const PantheonAlu& s, int op) {
    if (s.op != op) return false;
    if ((int)pantheon_smid() != s.sm) return false;
    return ((s.lanes >> (threadIdx.x & 31u)) & 1u) != 0u;
}

__device__ __forceinline__ float pantheon_alu_f32(const PantheonAlu& s, float operand, float result, unsigned int* hits) {
    unsigned int b = pantheon_bit_cast<unsigned int>(operand);
    int e = (int)((b >> 23) & 0xffu) - 127;
    if (e < s.lo || e > s.hi) return result;
    ++*hits;
    return pantheon_bit_cast<float>(pantheon_bit_cast<unsigned int>(result) ^ (unsigned int)s.mask);
}

__device__ __forceinline__ double pantheon_alu_f64(const PantheonAlu& s, double operand, double result, unsigned int* hits) {
    unsigned long long b = pantheon_bit_cast<unsigned long long>(operand);
    int e = (int)((b >> 52) & 0x7ffull) - 1023;
    if (e < s.lo || e > s.hi) return result;
    ++*hits;
    return pantheon_bit_cast<double>(pantheon_bit_cast<unsigned long long>(result) ^ s.mask);
}

// Per-thread record of the verified pass: SM in the top byte, fault hits below.
__device__ __forceinline__ unsigned int pantheon_alu_record(unsigned int hits) {
    return (pantheon_smid() << 24) | (hits > 0xffffffu ? 0xffffffu : hits);
}

// Value sweep (on by default, --no_value_sweep turns it off): after the timed
// loop, one extra verified launch in which thread groups run the same chaotic
// map scaled by 2^k. Scaling
// by a power of two is exact, so every group's result is 2^k times the
// unscaled one, bit for bit, and one reference still checks every thread;
// but the operands now cover many binades instead of one. Warp 0 has k = 0.
#define PANTHEON_SWEEP_LO (-32)
#define PANTHEON_SWEEP_SPAN 49
__device__ __host__ __forceinline__ int pantheon_sweep_exp(unsigned long long tid) {
    return (int)(((tid >> 5) + (unsigned long long)(-PANTHEON_SWEEP_LO)) % PANTHEON_SWEEP_SPAN) + PANTHEON_SWEEP_LO;
}

// ---------------------------------------------------------------- host side

struct PantheonAluHost {
    PantheonAlu spec;
    bool enabled;
    std::string op_name;
    std::string gt_path;
};

inline bool pantheon_alu_parse(const char* text, PantheonAluHost* out) {
    PantheonAluHost h;
    memset(&h.spec, 0, sizeof(h.spec));
    h.spec.lanes = 0xffffffffu;
    h.spec.sm = -1;
    h.enabled = false;
    bool have_mask = false, have_exp = false;
    std::string s(text ? text : "");
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t end = s.find(',', pos);
        std::string item = s.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
        pos = end == std::string::npos ? s.size() + 1 : end + 1;
        if (item.empty()) continue;
        size_t eq = item.find('=');
        if (eq == std::string::npos) { std::cerr << "[PANTHEON] --alu_spec: '" << item << "' is not key=value." << std::endl; return false; }
        std::string key = item.substr(0, eq), value = item.substr(eq + 1);
        char* stop = nullptr;
        if (key == "op") {
            if (value == "fp32") h.spec.op = PANTHEON_ALU_FP32;
            else if (value == "fp64") h.spec.op = PANTHEON_ALU_FP64;
            else if (value == "mma") h.spec.op = PANTHEON_ALU_MMA;
            else { std::cerr << "[PANTHEON] --alu_spec: unknown op '" << value << "' (fp32, fp64, mma)." << std::endl; return false; }
            h.op_name = value;
        } else if (key == "sm") {
            h.spec.sm = (int)strtol(value.c_str(), &stop, 0);
        } else if (key == "lanes") {
            h.spec.lanes = (unsigned int)strtoul(value.c_str(), &stop, 0);
        } else if (key == "exp") {
            size_t colon = value.find(':');
            if (colon == std::string::npos) { std::cerr << "[PANTHEON] --alu_spec: exp is LO:HI." << std::endl; return false; }
            std::string a = value.substr(0, colon), b = value.substr(colon + 1);
            char* s1 = nullptr;
            h.spec.lo = (int)strtol(a.c_str(), &s1, 10);
            if (s1 && *s1) { std::cerr << "[PANTHEON] --alu_spec: bad exp." << std::endl; return false; }
            h.spec.hi = (int)strtol(b.c_str(), &stop, 10);
            have_exp = true;
        } else if (key == "mask") {
            h.spec.mask = strtoull(value.c_str(), &stop, 0); have_mask = true;
        } else if (key == "gt") {
            h.gt_path = value;
        } else {
            std::cerr << "[PANTHEON] --alu_spec: unknown key '" << key << "'." << std::endl;
            return false;
        }
        if (stop && *stop != '\0') { std::cerr << "[PANTHEON] --alu_spec: bad value in '" << item << "'." << std::endl; return false; }
    }
    if (h.spec.op == PANTHEON_ALU_NONE) { std::cerr << "[PANTHEON] --alu_spec needs op=." << std::endl; return false; }
    if (h.spec.sm < 0) { std::cerr << "[PANTHEON] --alu_spec needs sm=." << std::endl; return false; }
    if (!have_exp) {
        h.spec.lo = h.spec.op == PANTHEON_ALU_FP64 ? -1022 : -126;
        h.spec.hi = h.spec.op == PANTHEON_ALU_FP64 ? 1023 : 127;
    }
    if (!have_mask) h.spec.mask = h.spec.op == PANTHEON_ALU_FP64 ? (1ull << 51) : (1ull << 22);
    if (h.spec.mask == 0) { std::cerr << "[PANTHEON] --alu_spec: mask must not be 0." << std::endl; return false; }
    h.enabled = true;
    *out = h;
    return true;
}

inline bool pantheon_alu_from_argv(int argc, char* argv[], PantheonAluHost* out) {
    memset(&out->spec, 0, sizeof(out->spec));
    out->enabled = false;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--alu_spec") {
            if (!pantheon_alu_parse(argv[i + 1], out)) return false;
            std::cout << "[PANTHEON] Warning: arithmetic-unit fault model is ACTIVE (--alu_spec, software model)!" << std::endl;
            return true;
        }
    }
    return true;
}

inline bool pantheon_has_flag(int argc, char* argv[], const char* flag) {
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == flag) return true;
    return false;
}

// A self-check that is on by default: --no_<name> turns it off, and --<name>
// is still accepted (it changes nothing). Used for the checks that a
// deterministic arithmetic-unit defect would otherwise slip past: the
// cross-SM reference, the full accumulator check and the value sweep.
inline bool pantheon_check_on(int argc, char* argv[], const char* name) {
    const std::string off = std::string("--no_") + name;
    for (int i = 1; i < argc; ++i) if (off == argv[i]) return false;
    return true;
}

// Ground truth for one verified pass. `rec` is the pass that was checked;
// `ref`, when the workload checks against a second pass on the same GPU, is
// that reference pass. Both are indexed by the thread's logical id.
inline void pantheon_alu_write(const PantheonAluHost& h, const char* workload, int sweep, int cross,
                               const std::vector<unsigned int>& rec, const std::vector<unsigned int>* ref) {
    if (!h.enabled) return;
    size_t n = rec.size(), aff = 0, aff_ref = 0, both = 0, same_sm = 0, hits_differ = 0;
    std::string tids;
    int shown = 0;
    for (size_t i = 0; i < n; ++i) {
        unsigned int hb = rec[i] & 0xffffffu;
        if (hb) {
            ++aff;
            if (shown < 64) { tids += (shown ? "," : "") + std::to_string(i); ++shown; }
        }
        if (ref && i < ref->size()) {
            unsigned int ha = (*ref)[i] & 0xffffffu;
            if (ha) ++aff_ref;
            if (ha && hb) ++both;
            if (ha != hb) ++hits_differ;
            if (((*ref)[i] >> 24) == (rec[i] >> 24)) ++same_sm;
        }
    }
    char line[1024];
    int len = snprintf(line, sizeof(line),
        "[ALU] workload=%s op=%s sm=%d lanes=0x%08x exp=%d:%d mask=0x%llx sweep=%d cross_sm=%d threads=%zu affected=%zu tid0=%d",
        workload, h.op_name.c_str(), h.spec.sm, h.spec.lanes, h.spec.lo, h.spec.hi, h.spec.mask, sweep, cross,
        n, aff, n ? ((rec[0] & 0xffffffu) ? 1 : 0) : 0);
    if (ref && len > 0 && len < (int)sizeof(line))
        len += snprintf(line + len, sizeof(line) - len, " ref_affected=%zu both=%zu hits_differ=%zu same_sm=%zu",
                        aff_ref, both, hits_differ, same_sm);
    std::string full = std::string(line) + " tids=" + (tids.empty() ? "-" : tids);
    std::cout << full << std::endl;
    if (!h.gt_path.empty()) {
        if (FILE* f = fopen(h.gt_path.c_str(), "a")) { fprintf(f, "%s\n", full.c_str()); fclose(f); }
        else std::cerr << "[PANTHEON] Warning: could not append to " << h.gt_path << std::endl;
    }
}

#endif // PANTHEON_ALU_INJECT_H
