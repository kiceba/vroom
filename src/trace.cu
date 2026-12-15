// Answers a buffer of rays: the RT cores find the nearest triangle (or any, for shadows).
#include <optix.h>

struct Params {
    OptixTraversableHandle scene;
    const float4* rays;
    float4* hits;
    unsigned int flags;
};
extern "C" { __constant__ Params params; }

extern "C" __global__ void __raygen__trace() {
    const unsigned int i = optixGetLaunchIndex().x;
    const float4 a = params.rays[i * 2], b = params.rays[i * 2 + 1];
    optixTraverse(params.scene, make_float3(a.x, a.y, a.z), make_float3(b.x, b.y, b.z), a.w, b.w, 0.f,
        OptixVisibilityMask(255), params.flags, 0, 1, 0);
    float4 hit = make_float4(-1.f, 0.f, 0.f, 0.f);
    if (optixHitObjectIsHit()) {
        hit.x = optixHitObjectGetRayTmax();
        hit.y = __uint_as_float(optixHitObjectGetPrimitiveIndex());
        hit.z = __uint_as_float(optixHitObjectGetAttribute_0());
        hit.w = __uint_as_float(optixHitObjectGetAttribute_1());
    }
    params.hits[i] = hit;
}

extern "C" __global__ void __miss__trace() {}
