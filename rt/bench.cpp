// How fast the RT cores answer Workspace:Raycast-like questions: a scene of boxes (as Roblox
// parts), points on their faces, cosine-weighted occlusion rays from each.
#include <windows.h>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <vector>
struct float3 { float x, y, z; };
#include <cuda.h>
#include <nvrtc.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#define CU(x) if (CUresult r_ = (x)) { printf("%s: CUDA %d\n", #x, r_); exit(1); }
#define OX(x) if (OptixResult r_ = (x)) { printf("%s: OptiX %d %s\n", #x, r_, logText); exit(1); }
#define NV(name) auto name##_ = (decltype(&name))GetProcAddress(lib, #name)
char logText[4096];
size_t logSize = sizeof logText;

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Params { OptixTraversableHandle handle; CUdeviceptr origins, normals, out; unsigned samples; float distance; };
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record { char header[OPTIX_SBT_RECORD_HEADER_SIZE]; };

CUdeviceptr put(const void* data, size_t size) {
    CUdeviceptr p; CU(cuMemAlloc(&p, size)); if (data) CU(cuMemcpyHtoD(p, data, size)); return p;
}

int main(int argc, char** argv) {
    int boxes = argc > 1 ? atoi(argv[1]) : 10000, points = argc > 2 ? atoi(argv[2]) : 1 << 20, samples = argc > 3 ? atoi(argv[3]) : 64;
    setvbuf(stdout, 0, _IONBF, 0); double t0 = now();
    CU(cuInit(0)); CUdevice dev; CU(cuDeviceGet(&dev, 0)); CUcontext cu; CU(cuDevicePrimaryCtxRetain(&cu, dev)); CU(cuCtxSetCurrent(cu));
    OX(optixInit());
    OptixDeviceContext ctx; OptixDeviceContextOptions co = {}; OX(optixDeviceContextCreate(cu, &co, &ctx));
    unsigned rtcores = 0; optixDeviceContextGetProperty(ctx, OPTIX_DEVICE_PROPERTY_RTCORE_VERSION, &rtcores, sizeof rtcores);
    printf("OptiX up %.0f ms, RT core version %u\n", (now() - t0) * 1e3, rtcores);

    // Device program.
    t0 = now();
    std::ifstream f("device.cu"); std::stringstream ss; ss << f.rdbuf(); std::string src = ss.str();
    const char* bin = "../.cuda-venv/Lib/site-packages/nvidia/cu13/bin/x86_64";
    char full[MAX_PATH]; GetFullPathNameA(bin, MAX_PATH, full, 0); SetDllDirectoryA(full);
    LoadLibraryA("nvrtc-builtins64_135.dll"); HMODULE lib = LoadLibraryA("nvrtc64_130_0.dll"); printf("nvrtc %p %lu\n", lib, GetLastError());
    NV(nvrtcCreateProgram); NV(nvrtcCompileProgram); NV(nvrtcGetProgramLogSize); NV(nvrtcGetProgramLog); NV(nvrtcGetOptiXIRSize); NV(nvrtcGetOptiXIR);
    nvrtcProgram prog; nvrtcCreateProgram_(&prog, src.c_str(), "device.cu", 0, 0, 0);
    const char* opts[] = {"--gpu-architecture=compute_86", "-std=c++17", "--optix-ir", "-I../references/optix-dev/include", "-I../.cuda-venv/Lib/site-packages/nvidia/cu13/include"};
    nvrtcResult rr = nvrtcCompileProgram_(prog, 5, opts);
    if (rr) { size_t n; nvrtcGetProgramLogSize_(prog, &n); std::string l(n, 0); nvrtcGetProgramLog_(prog, l.data()); puts(l.c_str()); return 1; }
    size_t irSize; nvrtcGetOptiXIRSize_(prog, &irSize); std::vector<char> ir(irSize); nvrtcGetOptiXIR_(prog, ir.data());
    OptixModuleCompileOptions mo = {}; OptixPipelineCompileOptions po = {};
    po.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS; po.numPayloadValues = 0; po.numAttributeValues = 2;
    po.pipelineLaunchParamsVariableName = "params"; po.pipelineLaunchParamsSizeInBytes = sizeof(Params); po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    OptixModule mod; OX(optixModuleCreate(ctx, &mo, &po, ir.data(), irSize, logText, &logSize, &mod));
    OptixProgramGroupOptions go = {}; OptixProgramGroupDesc gd[3] = {}; OptixProgramGroup pg[3];
    gd[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN; gd[0].raygen = {mod, "__raygen__ao"};
    gd[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS; gd[1].miss = {mod, "__miss__ao"};
    gd[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    logSize = sizeof logText; OX(optixProgramGroupCreate(ctx, gd, 3, &go, logText, &logSize, pg));
    OptixPipelineLinkOptions lo = {}; lo.maxTraceDepth = 1; OptixPipeline pipe;
    logSize = sizeof logText; OX(optixPipelineCreate(ctx, &po, &lo, pg, 3, logText, &logSize, &pipe));
    Record rec[3]; for (int i = 0; i < 3; i++) optixSbtRecordPackHeader(pg[i], &rec[i]);
    CUdeviceptr r = put(rec, sizeof rec);
    OptixShaderBindingTable sbt = {}; sbt.raygenRecord = r; sbt.missRecordBase = r + sizeof(Record); sbt.missRecordStrideInBytes = sizeof(Record); sbt.missRecordCount = 1;
    sbt.hitgroupRecordBase = r + 2 * sizeof(Record); sbt.hitgroupRecordStrideInBytes = sizeof(Record); sbt.hitgroupRecordCount = 1;
    printf("program compiled %.0f ms\n", (now() - t0) * 1e3);

    // Scene: boxes of 1..9 studs, turned about Y, over 512 x 64 x 512 studs.
    std::mt19937 rng(1); std::uniform_real_distribution<float> U(0, 1);
    std::vector<float3> v; std::vector<float3> o(points), n(points);
    struct Box { float3 c, h; float co, si; }; std::vector<Box> bs;
    for (int i = 0; i < boxes; i++) { float a = U(rng) * 6.2831853f; bs.push_back({{U(rng) * 512, U(rng) * 64, U(rng) * 512}, {U(rng) * 4 + .5f, U(rng) * 4 + .5f, U(rng) * 4 + .5f}, cosf(a), sinf(a)}); }
    auto world = [](const Box& b, float x, float y, float z, bool at) { return float3{x * b.co + z * b.si + (at ? b.c.x : 0), y + (at ? b.c.y : 0), -x * b.si + z * b.co + (at ? b.c.z : 0)}; };
    for (auto& b : bs) for (int axis = 0; axis < 3; axis++) for (int s = -1; s <= 1; s += 2) {
        float3 q[4]; for (int k = 0; k < 4; k++) { float e[3]; e[axis] = (float)s; e[(axis + 1) % 3] = (k & 1) ? 1.f : -1.f; e[(axis + 2) % 3] = (k & 2) ? 1.f : -1.f; q[k] = world(b, e[0] * b.h.x, e[1] * b.h.y, e[2] * b.h.z, true); }
        for (int k : {0, 1, 2, 1, 3, 2}) v.push_back(q[k]);
    }
    for (int i = 0; i < points; i++) { auto& b = bs[rng() % boxes]; int axis = rng() % 3; float s = (rng() & 1) ? 1.f : -1.f; float e[3] = {U(rng) * 2 - 1, U(rng) * 2 - 1, U(rng) * 2 - 1}, m[3] = {}; e[axis] = s; m[axis] = s;
        o[i] = world(b, e[0] * b.h.x, e[1] * b.h.y, e[2] * b.h.z, true); n[i] = world(b, m[0], m[1], m[2], false); }
    t0 = now();
    CUdeviceptr vb = put(v.data(), v.size() * 12);
    OptixBuildInput bi = {}; unsigned flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT; bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    bi.triangleArray.vertexBuffers = &vb; bi.triangleArray.numVertices = (unsigned)v.size(); bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3; bi.triangleArray.flags = &flags; bi.triangleArray.numSbtRecords = 1;
    OptixAccelBuildOptions ao = {}; ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE; ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sz; OX(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &sz));
    CUdeviceptr tmp = put(0, sz.tempSizeInBytes), acc = put(0, sz.outputSizeInBytes); OptixTraversableHandle h;
    OX(optixAccelBuild(ctx, 0, &ao, &bi, 1, tmp, sz.tempSizeInBytes, acc, sz.outputSizeInBytes, &h, 0, 0)); CU(cuCtxSynchronize());
    printf("scene %d boxes %zu triangles, built %.1f ms (%.1f MB)\n", boxes, v.size() / 3, (now() - t0) * 1e3, sz.outputSizeInBytes / 1e6);

    for (int round = 0; round < 4; round++) {
        t0 = now();
        static CUdeviceptr po_ = 0, pn, pr; std::vector<float> out(points);
        if (!po_) { po_ = put(0, points * 12ull); pn = put(0, points * 12ull); pr = put(0, points * 4ull); }
        CU(cuMemcpyHtoD(po_, o.data(), points * 12ull)); CU(cuMemcpyHtoD(pn, n.data(), points * 12ull));
        Params p = {h, po_, pn, pr, (unsigned)samples, 24.f}; static CUdeviceptr pp = put(0, sizeof p); CU(cuMemcpyHtoD(pp, &p, sizeof p));
        double t1 = now();
        OX(optixLaunch(pipe, 0, pp, sizeof p, &sbt, points, 1, 1)); CU(cuCtxSynchronize());
        double t2 = now();
        CU(cuMemcpyDtoH(out.data(), pr, points * 4ull));
        double sum = 0; for (float x : out) sum += x;
        printf("%d points x %d rays: trace %.1f ms = %.0f Mrays/s, with transfers %.1f ms, mean open %.4f\n", points, samples, (t2 - t1) * 1e3, (double)points * samples / (t2 - t1) / 1e6, (now() - t0) * 1e3, sum / points);
    }
}
