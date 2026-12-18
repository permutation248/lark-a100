// gpu.py 从 task.json 生成 TASK_* 编译参数，并用 -I 指向该示例的原始源码目录。
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <kernel.cu>

#define CUDA_CHECK(call) do {                                                   \
    const cudaError_t err = (call);                                            \
    if (err != cudaSuccess) {                                                  \
        std::fprintf(stderr, "%s 失败，%s\n", #call, cudaGetErrorString(err)); \
        return 1;                                                              \
    }                                                                          \
} while (0)

int main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(stderr, "用法：host inputs.f32 outputs.f32\n");
        return 2;
    }
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count != 1) {
        std::fprintf(stderr, "需要通过 CUDA_VISIBLE_DEVICES 单独指定空闲的 A100\n");
        return 1;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (!std::strstr(prop.name, "A100") || prop.major != 8 || prop.minor != 0) {
        std::fprintf(stderr, "设备不匹配：%s sm_%d%d\n", prop.name, prop.major, prop.minor);
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(0));
    std::ifstream input(argv[1], std::ios::binary);
    std::ofstream output(argv[2], std::ios::binary);
    if (!input || !output) {
        std::fprintf(stderr, "无法打开输入或输出文件\n");
        return 1;
    }

    // 每组按 task.json 输入缓冲区的顺序紧密排列，输出单独占一段内存。
    static_assert(TASK_INPUTS == 1 || TASK_INPUTS == 2);
    static_assert(TASK_ELEMS == TASK_GRID * TASK_BLOCK);
    float src[TASK_INPUTS * TASK_ELEMS], dst[TASK_ELEMS];
    float *d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, sizeof(src) + sizeof(dst)));
    float *out = d + TASK_INPUTS * TASK_ELEMS;
    int launches = 0;
    while (input.read(reinterpret_cast<char *>(src), sizeof(src))) {
        CUDA_CHECK(cudaMemcpy(d, src, sizeof(src), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(out, 0xff, sizeof(dst)));  // 未写入的位置会保留 NaN
#if TASK_INPUTS == 1
        TASK_ENTRY<<<TASK_GRID, TASK_BLOCK>>>(d, out);
#else
        TASK_ENTRY<<<TASK_GRID, TASK_BLOCK>>>(d, d + TASK_ELEMS, out);
#endif
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(dst, out, sizeof(dst), cudaMemcpyDeviceToHost));
        output.write(reinterpret_cast<const char *>(dst), sizeof(dst));
        ++launches;
    }
    CUDA_CHECK(cudaFree(d));
    output.close();
    if (!input.eof() || input.gcount() != 0 || !output || launches == 0) {
        std::fprintf(stderr, "输入为空、数据不完整或输出写入失败\n");
        return 1;
    }
    std::printf("{\"name\":\"%s\",\"sm\":%d,\"launches\":%d}\n",
                prop.name, prop.major * 10 + prop.minor, launches);
    return 0;
}
