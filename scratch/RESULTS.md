# A100 Full-size FP16 PTX GEMM 最新结果

当前实验为 FP16 A[64,256] × B[256,512]，FP32 累加并转 FP16 C[64,512]，目标 sm_80。

- [完整实验目录及 README](runs/ptx_gemm_fp16_m64_n512_k256_sm80/20261219T041902Z_c201b465_p_cr_zi0/README.md)
- [验收摘要](runs/ptx_gemm_fp16_m64_n512_k256_sm80/20261219T041902Z_c201b465_p_cr_zi0/summary.json)
- [原始 PTX](runs/ptx_gemm_fp16_m64_n512_k256_sm80/20261219T041902Z_c201b465_p_cr_zi0/export/kernel.ptx)
- [Lean 主证明](runs/ptx_gemm_fp16_m64_n512_k256_sm80/20261219T041902Z_c201b465_p_cr_zi0/export/Main.lean)
- [中间表示](runs/ptx_gemm_fp16_m64_n512_k256_sm80/20261219T041902Z_c201b465_p_cr_zi0/export/translation.json)
- [GPU 实测结果](runs/ptx_gemm_fp16_m64_n512_k256_sm80/20261219T041902Z_c201b465_p_cr_zi0/gpu/results.json)
- [四项 Lean 负例](runs/ptx_gemm_fp16_m64_n512_k256_sm80/20261219T041902Z_c201b465_p_cr_zi0/controls/results.json)

当前分支仅归档服务器最新一次 Full-size PTX GEMM 的结果。
