//! The processor check of the Windows loader. Linux has `/proc/cpuinfo` for this.

use std::arch::naked_asm;

/// Returns the features of this processor that the kernels need, as the bits where CPUID reports
/// them: BMI1 3, AVX2 5, BMI2 8, FMA 12 and F16C 29. AVX2, FMA and F16C count only if the operating
/// system also saves the AVX registers.
///
/// The crate is compiled for Haswell, so the compiler may use AVX2 or BMI instructions in any
/// ordinary function, and `is_x86_feature_detected!` is always true. This function is therefore
/// pure assembly, with instructions that every x86-64 processor has. It takes no arguments and
/// changes only registers that both the Windows and the System V calling conventions let it change.
#[unsafe(naked)]
#[no_mangle]
pub extern "C" fn jaxgsa_cpu_features() -> u32 {
    naked_asm!(
        "mov r8, rbx", // CPUID overwrites rbx, which belongs to the caller
        "xor r10d, r10d",
        "xor eax, eax",
        "xor ecx, ecx",
        "cpuid",
        "cmp eax, 7", // the highest leaf
        "jb 3f",
        "mov eax, 1",
        "xor ecx, ecx",
        "cpuid",
        "mov r9d, ecx",
        "mov eax, 7",
        "xor ecx, ecx",
        "cpuid",
        "mov r10d, ebx",
        "and r10d, {bmi}",
        // XGETBV exists only with OSXSAVE (bit 27). Bit 28 is AVX.
        "mov eax, r9d",
        "and eax, 0x18000000",
        "cmp eax, 0x18000000",
        "jne 3f",
        "mov r11d, ebx",
        "xor ecx, ecx",
        "xgetbv",
        "and eax, 6", // the SSE and AVX registers
        "cmp eax, 6",
        "jne 3f",
        "and r11d, {avx2}",
        "or r10d, r11d",
        "and r9d, {fma_f16c}",
        "or r10d, r9d",
        "3:",
        "mov eax, r10d",
        "mov rbx, r8",
        "ret",
        bmi = const (1 << 3) | (1 << 8),
        avx2 = const 1 << 5,
        fma_f16c = const (1 << 12) | (1 << 29),
    )
}
