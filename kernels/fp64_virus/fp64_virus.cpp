#include "../common/common.h"
#include "../common/toggle_chaos.h"
#include "../common/alu_inject.h"

// Independent FP64 FMA chains per thread. FP64 FMA latency is no shorter
// than FP32, so a single chain leaves the double-precision pipe idle most
// of the time.
#define FP64_ILP 8
#include <vector>
#include <chrono>
#include <string>
#include <iostream>

// --- FP64 (DOUBLE PRECISION) CHOKEHOLD ---
// Exposes the physical FP64 ALU limits of the GPU.
// Consumer cards will severely bottleneck here compared to Datacenter accelerators.
__global__ 
void fp64_virus_kernel(int iters, double* sink, int inject_error, PantheonAlu alu, unsigned int* alu_rec, int sweep) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    bool alu_unit = pantheon_alu_on_unit(alu, PANTHEON_ALU_FP64);
    unsigned int alu_hits = 0;
    int sweep_k = sweep ? pantheon_sweep_exp(tid) : 0;
    double sweep_s = ldexp(1.0, sweep_k), sweep_inv = ldexp(1.0, -sweep_k);
    
    // Register-locked 64-bit floats
    double x[FP64_ILP];
    #pragma unroll
    for (int k = 0; k < FP64_ILP; ++k) x[k] = PANTHEON_CHAOS_SEED_D(k) * sweep_s;

    // No clamp: the map is closed, so there is nothing to rescue, and a reset
    // path is a path that can heal a real fault before verification sees it.
    // The previous clamp did exactly that to the injected fault below.
    for(int i = 0; i < iters; ++i) {
        #pragma unroll 8
        for(int j = 0; j < 8; ++j) {
            // Fused Multiply-Add (Double Precision)
            #pragma unroll
            for (int k = 0; k < FP64_ILP; ++k) {
                double alu_in = x[k];
                if (sweep) x[k] = fma(alu_in, alu_in * sweep_inv, PANTHEON_CHAOS_CONST_D(k) * sweep_s);
                else {
            #if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
                x[k] = __builtin_fma(x[k], x[k], PANTHEON_CHAOS_CONST_D(k));
            #else
                x[k] = fma(x[k], x[k], PANTHEON_CHAOS_CONST_D(k));
            #endif
                }
                if (alu_unit) x[k] = pantheon_alu_f64(alu, alu_in, x[k], &alu_hits);
            }
        }

        // --- DYNAMIC FAULT INJECTION ---
        if (inject_error && tid == 1337 && i == 500) {
            // Intentionally corrupt the 64-bit FMA chain
            x[0] += 100.0; 
        }
    }

    // Sink accumulator to prevent Dead Code Elimination (DCE)
    double acc = 0.0;
    #pragma unroll
    for (int k = 0; k < FP64_ILP; ++k) acc += x[k];
    sink[tid] = acc;
    if (alu_rec) alu_rec[tid] = pantheon_alu_record(alu_hits);
}

// --- VERIFICATION KERNEL (64-Bit Integer Comparison) ---
__global__ void verify_fp64_kernel(double* data, size_t n, unsigned long long expected_bits, unsigned int* err_count, int sweep) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        if (sweep) expected_bits = pantheon_bit_cast<unsigned long long>(ldexp(pantheon_bit_cast<double>(expected_bits), pantheon_sweep_exp(tid)));
        // Compare 64 bits directly using standard C++ pointer casting
        unsigned long long actual_bits = pantheon_bit_cast<unsigned long long>(data[tid]);

        if (actual_bits != expected_bits) {
            unsigned long long xor_bits = expected_bits ^ actual_bits;
            double actual_f = pantheon_bit_cast<double>(actual_bits);
            double expected_f = pantheon_bit_cast<double>(expected_bits);

            printf("[SDC FAULT][FP64_VIRUS] ALU Error! TID: %llu | Exp: %f (0x%016llx) | Act: %f (0x%016llx) | XOR: 0x%016llx\n",
                   (unsigned long long)tid, expected_f, expected_bits, actual_f, actual_bits, xor_bits);
            
            // Report the error back to the host
            atomicAdd(err_count, 1);
        }
    }
}

// Keep --inject_error deterministic when kernel_loops never reaches the
// in-kernel injection iteration (i == 500); corrupting one sink lane
// exercises the exact comparison used by the verification pass.
__global__ void inject_fp64_sink_error(double* sink, size_t count) {
    if (count > 0 && blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long bits = pantheon_bit_cast<unsigned long long>(sink[0]);
        sink[0] = pantheon_bit_cast<double>(bits ^ 1ull);
    }
}

int main(int argc, char* argv[]) {
    if (argc < 4) return 1;
    int gpu_id = atoi(argv[1]);
    int duration = atoi(argv[2]);

    // --- PANTHEON CONFIG KNOBS ---
    int block_size = 256;      
    int grid_size = 0;         // 0 = auto-calculate
    int kernel_loops = 10000;  // Maps directly to FP64 FMA 'iters'
    int warmup_iters = 5;      
    int sync_mode = 2;         // 0=Spin, 1=Yield, 2=Block
    int init_pattern = 0;      // 0=Zeroes, 1=Ones

    bool verify_mode = false;
    int inject_error = 0;

    // Parse arguments
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--verify") verify_mode = true;
        if (std::string(argv[i]) == "--inject_error") inject_error = 1;
        if (std::string(argv[i]) == "--block_size" && i+1 < argc) block_size = atoi(argv[++i]);
        if (std::string(argv[i]) == "--grid_size" && i+1 < argc) grid_size = atoi(argv[++i]);
        if (std::string(argv[i]) == "--kernel_loops" && i+1 < argc) kernel_loops = atoi(argv[++i]);
        if (std::string(argv[i]) == "--warmup_iters" && i+1 < argc) warmup_iters = atoi(argv[++i]);
        if (std::string(argv[i]) == "--sync_mode" && i+1 < argc) sync_mode = atoi(argv[++i]);
        if (std::string(argv[i]) == "--init_pattern" && i+1 < argc) {
            if (!pantheon_parse_init_pattern(argv[++i], &init_pattern)) {
                std::cerr << "[PANTHEON] Unknown --init_pattern '" << argv[i] << "'." << std::endl;
                pantheon_print_init_patterns(std::cerr);
                return 1;
            }
        }
    }

    normalize_kernel_launch_config(block_size, grid_size, kernel_loops, warmup_iters, sync_mode);
    PantheonAluHost alu;
    if (!pantheon_alu_from_argv(argc, argv, &alu)) return 2;
    int sweep = pantheon_check_on(argc, argv, "value_sweep") ? 1 : 0;
    if (sweep) std::cout << "[PANTHEON] Value sweep check: after the timed loop, one launch with thread groups scaled by 2^" << PANTHEON_SWEEP_LO << " .. 2^" << (PANTHEON_SWEEP_LO + PANTHEON_SWEEP_SPAN - 1) << std::endl;

    // --- 1. SET SYNC MODE ---
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__) || defined(__HIP_PLATFORM_HCC__)
    unsigned int sync_flag = hipDeviceScheduleBlockingSync;
    if (sync_mode == 0) sync_flag = hipDeviceScheduleSpin;
    else if (sync_mode == 1) sync_flag = hipDeviceScheduleYield;
    hipSetDeviceFlags(sync_flag);
#elif defined(__CUDACC__)
    unsigned int sync_flag = cudaDeviceScheduleBlockingSync;
    if (sync_mode == 0) sync_flag = cudaDeviceScheduleSpin;
    else if (sync_mode == 1) sync_flag = cudaDeviceScheduleYield;
    cudaSetDeviceFlags(sync_flag);
#else
    // MOCK PLATFORM: CPU execution doesn't require hardware scheduling flags
#endif

    CHECK(hipSetDevice(gpu_id));
    hipDeviceProp_t prop; 
    CHECK(hipGetDeviceProperties(&prop, gpu_id));

    // --- 2. EXPLICIT OCCUPANCY ---
    int num_blocks = grid_size;
    bool auto_grid = false;
    if (num_blocks == 0) {
        int max_blocks_per_sm = prop.maxThreadsPerMultiProcessor / block_size;
        if (max_blocks_per_sm < 1) max_blocks_per_sm = 16; // Fallback
        num_blocks = prop.multiProcessorCount * max_blocks_per_sm;
        auto_grid = true;
    }

    size_t total_threads = (size_t)num_blocks * block_size;
    double* d_sink; 
    CHECK(hipMalloc(&d_sink, total_threads * sizeof(double)));
    unsigned int* d_alu_rec = nullptr;
    if (alu.enabled) CHECK(hipMalloc(&d_alu_rec, total_threads * sizeof(unsigned int)));

    // --- 3. SET MEMORY INIT PATTERN ---
    if (init_pattern == 1) {
        CHECK(hipMemset(d_sink, 0xFF, total_threads * sizeof(double))); 
    } else {
        CHECK(hipMemset(d_sink, 0x00, total_threads * sizeof(double))); 
    }

    // --- PRINT ARGUMENTS ---
    std::cout << "[PANTHEON] GPU " << gpu_id << ": Running FP64 VIRUS (Double Precision Chokehold)..." << std::endl;
    std::cout << "  -> Duration (s):  " << duration << std::endl;
    std::cout << "  -> Block Size:    " << block_size << std::endl;
    std::cout << "  -> Grid Size:     " << num_blocks << (auto_grid ? " (Auto-calculated)" : " (Explicit)") << std::endl;
    std::cout << "  -> Kernel Loops:  " << kernel_loops << std::endl;
    std::cout << "  -> Warmup Iters:  " << warmup_iters << std::endl;
    std::cout << "  -> Sync Mode:     " << sync_mode << std::endl;
    std::cout << "  -> Init Pattern:  " << init_pattern << std::endl;
    std::cout << "  -> Verify Mode:   " << (verify_mode ? "ON" : "OFF") << std::endl;
    if (inject_error) std::cout << "[PANTHEON] Warning: SDC Fault Injection is ACTIVE!" << std::endl;

    // --- 4. WARMUP PHASE ---
    if (warmup_iters > 0) {
        std::cout << "[PANTHEON] Running " << warmup_iters << " warmup iterations..." << std::endl;
        for(int i = 0; i < warmup_iters; i++) {
            LAUNCH_KERNEL(fp64_virus_kernel, num_blocks, block_size, kernel_loops, d_sink, inject_error, alu.spec, d_alu_rec, 0);
        }
        CHECK(hipDeviceSynchronize());
    }

    std::cout << "[PANTHEON] Starting active telemetry phase..." << std::endl;
    auto start_time = std::chrono::high_resolution_clock::now();
    size_t ops_performed = 0;
    
    // --- 5. ACTIVE LOOP ---
    while(true) {
        LAUNCH_KERNEL(fp64_virus_kernel, num_blocks, block_size, kernel_loops, d_sink, inject_error, alu.spec, d_alu_rec, 0);
        CHECK(hipDeviceSynchronize());
        
        // 4 instructions * 2 (FMA is 2 ops) = 8 ops per inner loop. 
        // We unroll 32 times, so 8 * 32 = 256 operations per outer loop iteration.
        ops_performed += total_threads * kernel_loops * 8 * FP64_ILP * 2;
        
        auto now = std::chrono::high_resolution_clock::now();
        if (std::chrono::duration_cast<std::chrono::seconds>(now - start_time).count() >= duration) break;
    }
    
    double seconds = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start_time).count();
    std::cout << "Throughput: " << (ops_performed / 1e12) / seconds << " TFLOPS" << std::endl;
    
    // --- 6. VERIFICATION PASS ---
    if (verify_mode) {
        std::cout << "[PANTHEON] Running 64-Bit Arithmetic Verification Pass..." << std::endl;
        
        // Allocate error counter
        unsigned int* d_err_count;
        CHECK(hipMalloc(&d_err_count, sizeof(unsigned int)));
        CHECK(hipMemset(d_err_count, 0, sizeof(unsigned int)));

        double expected_val_f;
        // We assume thread 0 (index 0) is clean to use as our "Golden" reference value
        CHECK(hipMemcpy(&expected_val_f, d_sink, sizeof(double), hipMemcpyDeviceToHost));
        
        // Use 64-bit integer cast for the expected verification state to bypass NaN != NaN limits
        unsigned long long expected_val_bits = pantheon_bit_cast<unsigned long long>(expected_val_f);

        // The in-kernel injection point (i == 500) is unreachable when
        // kernel_loops is small; corrupt lane 0 after capturing the expected
        // value so the same comparison still trips deterministically.
        if (inject_error && kernel_loops <= 500) {
            LAUNCH_KERNEL(inject_fp64_sink_error, 1, 1, d_sink, total_threads);
            CHECK(hipDeviceSynchronize());
        }
        
        int verify_blocks = (total_threads + 255) / 256;
        LAUNCH_KERNEL(verify_fp64_kernel, verify_blocks, 256, d_sink, total_threads, expected_val_bits, d_err_count, 0);
        CHECK(hipDeviceSynchronize());

        // Check for errors
        unsigned int h_err_count = 0;
        CHECK(hipMemcpy(&h_err_count, d_err_count, sizeof(unsigned int), hipMemcpyDeviceToHost));
        if (sweep) {
            // Value sweep: one more launch with each warp's operands scaled by
            // 2^k (exact, so thread 0 still checks every thread). The timed loop
            // above keeps the released operands, so throughput and power are
            // those of the released workload; this launch adds the operand range.
            LAUNCH_KERNEL(fp64_virus_kernel, num_blocks, block_size, kernel_loops, d_sink, inject_error, alu.spec, d_alu_rec, 1);
            CHECK(hipDeviceSynchronize());
            CHECK(hipMemcpy(&expected_val_f, d_sink, sizeof(double), hipMemcpyDeviceToHost));
            expected_val_bits = pantheon_bit_cast<unsigned long long>(expected_val_f);
            CHECK(hipMemset(d_err_count, 0, sizeof(unsigned int)));
            LAUNCH_KERNEL(verify_fp64_kernel, verify_blocks, 256, d_sink, total_threads, expected_val_bits, d_err_count, 1);
            CHECK(hipDeviceSynchronize());
            unsigned int sweep_errs = 0;
            CHECK(hipMemcpy(&sweep_errs, d_err_count, sizeof(unsigned int), hipMemcpyDeviceToHost));
            std::cout << "[PANTHEON] Value sweep check: " << sweep_errs << " errors" << std::endl;
            h_err_count += sweep_errs;
        }
        CHECK(hipFree(d_err_count));
        if (alu.enabled) { std::vector<unsigned int> alu_r(total_threads); CHECK(hipMemcpy(alu_r.data(), d_alu_rec, total_threads * sizeof(unsigned int), hipMemcpyDeviceToHost)); pantheon_alu_write(alu, "fp64_virus", sweep, 0, alu_r, nullptr); }

        // Say so on success too. Silence is indistinguishable from a
        // verification that never ran, which is how a self-test that
        // could never fail went unnoticed in memory_pc_pingpong.
        std::cout << "Verification: " << (h_err_count ? "FAIL" : "PASS")
                  << " (" << h_err_count << " errors)" << std::endl;
        if (h_err_count > 0) {
            // CRITICAL: Exit with a non-zero code so Python knows the hardware failed
            return 1;
        }
    }
    
    CHECK(hipFree(d_sink));
    return 0;
}
