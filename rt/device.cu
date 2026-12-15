#include <optix.h>

struct Params {
    OptixTraversableHandle handle;
    const float3* origins;
    const float3* normals;
    float* out;
    unsigned int samples;
    float distance;
};
extern "C" { __constant__ Params params; }

static __forceinline__ __device__ unsigned int next(unsigned int& s) {
    s = s * 747796405u + 2891336453u;
    unsigned int w = ((s >> ((s >> 28) + 4)) ^ s) * 277803737u;
    return (w >> 22) ^ w;
}
static __forceinline__ __device__ float uniform(unsigned int& s) { return next(s) * 2.3283064365386963e-10f; }

extern "C" __global__ void __raygen__ao() {
    const unsigned int i = optixGetLaunchIndex().x;
    const float3 n = params.normals[i], p = params.origins[i];
    const float3 o = {p.x + n.x * 0.04f, p.y + n.y * 0.04f, p.z + n.z * 0.04f};
    const float s = n.z >= 0 ? 1.f : -1.f, a = -1.f / (s + n.z), b = n.x * n.y * a;
    const float3 t = {1.f + s * n.x * n.x * a, s * b, -s * n.x}, u = {b, s + n.y * n.y * a, -n.y};
    unsigned int seed = i * 9781u + 1u, open = 0;
    for (unsigned int k = 0; k < params.samples; k++) {
        const float r2 = uniform(seed), phi = 6.2831853f * uniform(seed);
        const float r = sqrtf(r2), x = r * cosf(phi), y = r * sinf(phi), z = sqrtf(1.f - r2);
        const float3 d = {t.x * x + u.x * y + n.x * z, t.y * x + u.y * y + n.y * z, t.z * x + u.z * y + n.z * z};
        optixTraverse(params.handle, o, d, 0.f, params.distance, 0.f, OptixVisibilityMask(255),
            OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0);
        open += optixHitObjectIsMiss();
    }
    params.out[i] = float(open) / params.samples;
}
extern "C" __global__ void __miss__ao() {}
