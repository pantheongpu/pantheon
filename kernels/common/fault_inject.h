#ifndef PANTHEON_FAULT_INJECT_H
#define PANTHEON_FAULT_INJECT_H

#include "common.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <string>
#include <unistd.h>

// --inject_spec: a software fault model for evaluating detection and
// localisation.
//
// --inject_error flips one fixed value at one fixed index, which proves the
// compare path is alive and nothing more: every injected fault is the same.
// This header models a small set of memory fault classes at a chosen element,
// 32-bit word and bit mask, so a run has a recorded ground truth that the
// reported location, bit and class can be scored against.
//
// The model sits in the workload's own read path: the value a verify or march
// read returns is passed through pantheon_inject_load(), which answers "what
// would this read return if the cell were faulty". Nothing is done to the
// hardware. A result obtained with it says the detector and the localiser
// work on that fault model; it says nothing about whether real defects look
// like the model.
//
// Spec: comma-separated key=value pairs.
//   class=flip|stuck0|stuck1|couple|retention   (required)
//   index=N        element (16-byte uint4) index; taken modulo the buffer size
//   comp=0..3      which 32-bit word of the element (default 0)
//   bit=B | mask=0xM   one bit, or any mask, within that word
//   count=K,period=P   K elements P apart are affected (a data lane or a
//                      periodic address pattern); default one element
//   aggr=+1|-1     couple: the neighbour whose value the victim bits take
//   after=T        retention: the bits read as 0 once T seconds have passed
//                  since the data was written
//   prob=p         the fault is present in this run with probability p
//                  (default 1): a transient, across repeated runs
//   seed=S         makes the prob draw repeatable for a given run number
//   log=PATH       append one ground-truth line per run to PATH

enum {
    PANTHEON_INJ_NONE = 0,
    PANTHEON_INJ_FLIP = 1,
    PANTHEON_INJ_STUCK0 = 2,
    PANTHEON_INJ_STUCK1 = 3,
    PANTHEON_INJ_COUPLE = 4,
    PANTHEON_INJ_RETENTION = 5,
};

struct PantheonInject {
    int cls;
    int active;                  // decided on the host: prob draw, retention time
    int comp;
    int aggressor;
    unsigned int mask;
    unsigned int count;
    unsigned long long index;
    unsigned long long period;
};

__device__ __host__ __forceinline__ bool pantheon_inject_hits(
    const PantheonInject& s, unsigned long long i
) {
    if (s.cls == PANTHEON_INJ_NONE || !s.active || i < s.index) return false;
    unsigned long long d = i - s.index;
    if (s.count <= 1) return d == 0;
    return (d % s.period == 0) && (d / s.period < s.count);
}

__device__ __host__ __forceinline__ unsigned int pantheon_inject_word(
    const PantheonInject& s, unsigned int stored, unsigned int neighbour
) {
    switch (s.cls) {
        case PANTHEON_INJ_FLIP:      return stored ^ s.mask;
        case PANTHEON_INJ_STUCK0:    return stored & ~s.mask;
        case PANTHEON_INJ_RETENTION: return stored & ~s.mask;
        case PANTHEON_INJ_STUCK1:    return stored | s.mask;
        // The victim bits read as the aggressor's: no error while both hold
        // the same value, which is why a uniform fill cannot see it.
        case PANTHEON_INJ_COUPLE:    return stored ^ (s.mask & (stored ^ neighbour));
        default:                     return stored;
    }
}

__device__ __forceinline__ unsigned int pantheon_inject_get(const uint4& v, int comp) {
    return comp == 0 ? v.x : comp == 1 ? v.y : comp == 2 ? v.z : v.w;
}

// What a read of element i returns. `v` is what memory really holds.
__device__ __forceinline__ uint4 pantheon_inject_load(
    const PantheonInject& s, const uint4* data, size_t n, unsigned long long i, uint4 v
) {
    if (!pantheon_inject_hits(s, i)) return v;
    unsigned int neighbour = pantheon_inject_get(v, s.comp);
    if (s.cls == PANTHEON_INJ_COUPLE) {
        long long j = (long long)i + s.aggressor;
        if (j >= 0 && (unsigned long long)j < n) {
            uint4 other = data[j];
            neighbour = pantheon_inject_get(other, s.comp);
        }
    }
    unsigned int w = pantheon_inject_word(s, pantheon_inject_get(v, s.comp), neighbour);
    if (s.comp == 0) v.x = w; else if (s.comp == 1) v.y = w; else if (s.comp == 2) v.z = w; else v.w = w;
    return v;
}

// A scalar result (a compute workload's sink): only flip and stuck apply.
__device__ __forceinline__ unsigned int pantheon_inject_scalar(
    const PantheonInject& s, unsigned long long i, unsigned int v
) {
    if (!pantheon_inject_hits(s, i)) return v;
    return pantheon_inject_word(s, v, v);
}

// ---------------------------------------------------------------- host side

inline PantheonInject pantheon_inject_none() {
    PantheonInject s;
    memset(&s, 0, sizeof(s));
    s.aggressor = 1;
    s.count = 1;
    s.period = 1;
    return s;
}

struct PantheonInjectHost {
    PantheonInject spec;
    bool enabled;
    double prob;
    double after_s;
    unsigned long long seed;
    bool seeded;
    std::string cls_name;
    std::string log_path;
    std::string workload;
    std::chrono::steady_clock::time_point written;
};

inline const char* pantheon_inject_class_name(int cls) {
    switch (cls) {
        case PANTHEON_INJ_FLIP: return "flip";
        case PANTHEON_INJ_STUCK0: return "stuck0";
        case PANTHEON_INJ_STUCK1: return "stuck1";
        case PANTHEON_INJ_COUPLE: return "couple";
        case PANTHEON_INJ_RETENTION: return "retention";
        default: return "none";
    }
}

// Returns false, with a message on stderr, for anything it does not
// understand. A typo that silently injected nothing would read as a missed
// detection, which is the worst error an evaluation can make.
inline bool pantheon_inject_parse(const char* text, PantheonInjectHost* out) {
    PantheonInjectHost h;
    h.spec = pantheon_inject_none();
    h.enabled = false;
    h.prob = 1.0;
    h.after_s = 0.0;
    h.seed = 0;
    h.seeded = false;
    h.written = std::chrono::steady_clock::now();
    bool have_mask = false;
    std::string s(text ? text : "");
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t end = s.find(',', pos);
        std::string item = s.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
        pos = end == std::string::npos ? s.size() + 1 : end + 1;
        if (item.empty()) continue;
        size_t eq = item.find('=');
        if (eq == std::string::npos) {
            std::cerr << "[PANTHEON] --inject_spec: '" << item << "' is not key=value." << std::endl;
            return false;
        }
        std::string key = item.substr(0, eq), value = item.substr(eq + 1);
        char* stop = nullptr;
        if (key == "class") {
            if (value == "flip") h.spec.cls = PANTHEON_INJ_FLIP;
            else if (value == "stuck0") h.spec.cls = PANTHEON_INJ_STUCK0;
            else if (value == "stuck1") h.spec.cls = PANTHEON_INJ_STUCK1;
            else if (value == "couple") h.spec.cls = PANTHEON_INJ_COUPLE;
            else if (value == "retention") h.spec.cls = PANTHEON_INJ_RETENTION;
            else {
                std::cerr << "[PANTHEON] --inject_spec: unknown class '" << value
                          << "' (flip, stuck0, stuck1, couple, retention)." << std::endl;
                return false;
            }
            h.cls_name = value;
        } else if (key == "index") {
            h.spec.index = strtoull(value.c_str(), &stop, 0);
        } else if (key == "comp") {
            h.spec.comp = (int)strtol(value.c_str(), &stop, 0);
            if (h.spec.comp < 0 || h.spec.comp > 3) { std::cerr << "[PANTHEON] --inject_spec: comp is 0..3." << std::endl; return false; }
        } else if (key == "bit") {
            long b = strtol(value.c_str(), &stop, 0);
            if (b < 0 || b > 31) { std::cerr << "[PANTHEON] --inject_spec: bit is 0..31." << std::endl; return false; }
            h.spec.mask |= 1u << (unsigned)b; have_mask = true;
        } else if (key == "mask") {
            h.spec.mask |= (unsigned int)strtoul(value.c_str(), &stop, 0); have_mask = true;
        } else if (key == "count") {
            h.spec.count = (unsigned int)strtoul(value.c_str(), &stop, 0);
        } else if (key == "period") {
            h.spec.period = strtoull(value.c_str(), &stop, 0);
        } else if (key == "aggr") {
            h.spec.aggressor = (int)strtol(value.c_str(), &stop, 0);
        } else if (key == "after") {
            h.after_s = strtod(value.c_str(), &stop);
        } else if (key == "prob") {
            h.prob = strtod(value.c_str(), &stop);
        } else if (key == "seed") {
            h.seed = strtoull(value.c_str(), &stop, 0); h.seeded = true;
        } else if (key == "log") {
            h.log_path = value;
        } else {
            std::cerr << "[PANTHEON] --inject_spec: unknown key '" << key << "'." << std::endl;
            return false;
        }
        if (stop && *stop != '\0') {
            std::cerr << "[PANTHEON] --inject_spec: bad value in '" << item << "'." << std::endl;
            return false;
        }
    }
    if (h.spec.cls == PANTHEON_INJ_NONE) { std::cerr << "[PANTHEON] --inject_spec needs class=." << std::endl; return false; }
    if (!have_mask || h.spec.mask == 0) { std::cerr << "[PANTHEON] --inject_spec needs bit= or mask=." << std::endl; return false; }
    if (h.spec.count < 1) h.spec.count = 1;
    if (h.spec.period < 1) h.spec.period = 1;
    if (h.spec.aggressor == 0) { std::cerr << "[PANTHEON] --inject_spec: aggr must not be 0." << std::endl; return false; }
    if (!(h.prob >= 0.0 && h.prob <= 1.0)) { std::cerr << "[PANTHEON] --inject_spec: prob is 0..1." << std::endl; return false; }
    h.enabled = true;
    *out = h;
    return true;
}

inline unsigned long long pantheon_inject_mix(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Fix the placement to the buffer and draw whether the fault is present in
// this run. Call once, after the buffer size is known and the data written.
inline void pantheon_inject_begin(PantheonInjectHost& h, const char* workload, size_t num_elements) {
    h.workload = workload ? workload : "";
    h.written = std::chrono::steady_clock::now();
    if (!h.enabled) return;
    if (num_elements > 0) h.spec.index %= num_elements;
    unsigned long long nonce;
    if (h.seeded) {
        // Repeatable: the n-th run with this seed (counted by the lines
        // already in the log, when one is kept) always draws the same value.
        unsigned long long run_number = 0;
        if (!h.log_path.empty()) {
            if (FILE* in = fopen(h.log_path.c_str(), "r")) {
                int c; while ((c = fgetc(in)) != EOF) if (c == '\n') ++run_number;
                fclose(in);
            }
        }
        nonce = pantheon_inject_mix(h.seed ^ pantheon_inject_mix(run_number));
    } else {
        struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
        nonce = pantheon_inject_mix((unsigned long long)ts.tv_nsec ^ ((unsigned long long)ts.tv_sec << 20) ^ ((unsigned long long)getpid() << 40));
    }
    double draw = (double)(nonce >> 11) / 9007199254740992.0;
    h.spec.active = (h.prob >= 1.0 || draw < h.prob) ? 1 : 0;
    std::cout << "[PANTHEON] Warning: SDC Fault Injection is ACTIVE (--inject_spec, software fault model)!" << std::endl;
}

// The spec a read path should use now. A retention fault only exists once the
// data has been held long enough.
inline PantheonInject pantheon_inject_now(PantheonInjectHost& h) {
    PantheonInject s = h.spec;
    if (!h.enabled) return pantheon_inject_none();
    if (s.cls == PANTHEON_INJ_RETENTION) {
        double held = std::chrono::duration<double>(std::chrono::steady_clock::now() - h.written).count();
        if (held < h.after_s) s.active = 0;
    }
    return s;
}

// One ground-truth line per run, on stdout and, when asked, appended to a log.
inline void pantheon_inject_report(PantheonInjectHost& h, const PantheonInject& used, unsigned int errors) {
    if (!h.enabled) return;
    double held = std::chrono::duration<double>(std::chrono::steady_clock::now() - h.written).count();
    char line[512];
    snprintf(line, sizeof(line),
             "[INJECT] workload=%s class=%s index=%llu comp=%d mask=0x%08x count=%u period=%llu aggr=%d"
             " prob=%.4f after=%.2f held=%.2f active=%d errors=%u",
             h.workload.c_str(), h.cls_name.c_str(), used.index, used.comp, used.mask, used.count,
             used.period, used.aggressor, h.prob, h.after_s, held, used.active, errors);
    std::cout << line << std::endl;
    if (!h.log_path.empty()) {
        if (FILE* out = fopen(h.log_path.c_str(), "a")) {
            fprintf(out, "%s\n", line);
            fclose(out);
        } else {
            std::cerr << "[PANTHEON] Warning: could not append to " << h.log_path << std::endl;
        }
    }
}

// Shared argv handling, so every workload accepts the flag the same way.
// Returns false when the spec is present and invalid.
inline bool pantheon_inject_from_argv(int argc, char* argv[], PantheonInjectHost* out) {
    out->spec = pantheon_inject_none();
    out->enabled = false;
    out->prob = 1.0;
    out->after_s = 0.0;
    out->seed = 0;
    out->seeded = false;
    out->written = std::chrono::steady_clock::now();
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--inject_spec") return pantheon_inject_parse(argv[i + 1], out);
    }
    return true;
}

#endif // PANTHEON_FAULT_INJECT_H
