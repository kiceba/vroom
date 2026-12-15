// The OptiX calls luaugpu needs, behind a plain C interface (see trace.rs). OptiX itself comes
// with the NVIDIA driver and is opened at run time.

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#define OPTIX_DONT_INCLUDE_CUDA
typedef unsigned long long CUdeviceptr;
typedef struct CUctx_st* CUcontext;
typedef struct CUstream_st* CUstream;
typedef struct CUarray_st* CUarray;
typedef struct CUmipmappedArray_st* CUmipmappedArray;
typedef struct CUmod_st* CUmodule;

#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

struct Params {
    OptixTraversableHandle scene;
    CUdeviceptr rays, hits;
    unsigned int flags;
};

static OptixDeviceContext context;
static OptixPipeline pipeline;

#define TRY(call) \
    if (OptixResult result = (call)) return result;

extern "C" int lg_optix_params_size() { return sizeof(Params); }
extern "C" int lg_optix_record_size() { return OPTIX_SBT_RECORD_HEADER_SIZE; }

// records: room for three shader records, which the caller puts on the device.
extern "C" int lg_optix_open(void* cuda, const char* code, size_t size, char* log, size_t logSize, char* records) {
    TRY(optixInit());
    OptixDeviceContextOptions contextOptions = {};
    TRY(optixDeviceContextCreate((CUcontext)cuda, &contextOptions, &context));
    OptixModuleCompileOptions moduleOptions = {};
    OptixPipelineCompileOptions options = {};
    options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    options.numAttributeValues = 2;
    options.pipelineLaunchParamsVariableName = "params";
    options.pipelineLaunchParamsSizeInBytes = sizeof(Params);
    options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    OptixModule module;
    size_t room = logSize;
    TRY(optixModuleCreate(context, &moduleOptions, &options, code, size, log, &room, &module));
    OptixProgramGroupDesc groups[3] = {};
    groups[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    groups[0].raygen = {module, "__raygen__trace"};
    groups[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    groups[1].miss = {module, "__miss__trace"};
    groups[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    OptixProgramGroupOptions groupOptions = {};
    OptixProgramGroup made[3];
    room = logSize;
    TRY(optixProgramGroupCreate(context, groups, 3, &groupOptions, log, &room, made));
    OptixPipelineLinkOptions link = {};
    link.maxTraceDepth = 1;
    room = logSize;
    TRY(optixPipelineCreate(context, &options, &link, made, 3, log, &room, &pipeline));
    for (int i = 0; i < 3; i++) TRY(optixSbtRecordPackHeader(made[i], records + i * OPTIX_SBT_RECORD_HEADER_SIZE));
    return 0;
}

static const unsigned int geometryFlags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;

static OptixBuildInput triangles(const CUdeviceptr* vertices, unsigned int vertexCount, CUdeviceptr indices, unsigned int triangleCount) {
    OptixBuildInput input = {};
    input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    input.triangleArray.vertexBuffers = vertices;
    input.triangleArray.numVertices = vertexCount;
    input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    input.triangleArray.flags = &geometryFlags;
    input.triangleArray.numSbtRecords = 1;
    if (indices) {
        input.triangleArray.indexBuffer = indices;
        input.triangleArray.numIndexTriplets = triangleCount;
        input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    }
    return input;
}

static OptixAccelBuildOptions buildOptions() {
    OptixAccelBuildOptions options = {};
    options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    options.operation = OPTIX_BUILD_OPERATION_BUILD;
    return options;
}

extern "C" int lg_optix_sizes(CUdeviceptr vertices, unsigned int vertexCount, CUdeviceptr indices, unsigned int triangleCount,
    size_t* scratch, size_t* output) {
    OptixBuildInput input = triangles(&vertices, vertexCount, indices, triangleCount);
    OptixAccelBuildOptions options = buildOptions();
    OptixAccelBufferSizes sizes;
    TRY(optixAccelComputeMemoryUsage(context, &options, &input, 1, &sizes));
    *scratch = sizes.tempSizeInBytes;
    *output = sizes.outputSizeInBytes;
    return 0;
}

extern "C" int lg_optix_build(CUdeviceptr vertices, unsigned int vertexCount, CUdeviceptr indices, unsigned int triangleCount,
    CUdeviceptr scratch, size_t scratchSize, CUdeviceptr output, size_t outputSize, unsigned long long* scene) {
    OptixBuildInput input = triangles(&vertices, vertexCount, indices, triangleCount);
    OptixAccelBuildOptions options = buildOptions();
    return optixAccelBuild(context, 0, &options, &input, 1, scratch, scratchSize, output, outputSize, scene, nullptr, 0);
}

// params: a Params on the device. records: the shader records on the device.
extern "C" int lg_optix_launch(CUdeviceptr params, CUdeviceptr records, unsigned int count) {
    OptixShaderBindingTable table = {};
    table.raygenRecord = records;
    table.missRecordBase = records + OPTIX_SBT_RECORD_HEADER_SIZE;
    table.missRecordStrideInBytes = OPTIX_SBT_RECORD_HEADER_SIZE;
    table.missRecordCount = 1;
    table.hitgroupRecordBase = records + 2 * OPTIX_SBT_RECORD_HEADER_SIZE;
    table.hitgroupRecordStrideInBytes = OPTIX_SBT_RECORD_HEADER_SIZE;
    table.hitgroupRecordCount = 1;
    return optixLaunch(pipeline, 0, params, sizeof(Params), &table, count, 1, 1);
}

// A denoiser for pictures of this size: the memory it needs.
extern "C" int lg_optix_denoiser(unsigned int width, unsigned int height, int albedo, int normal, void** denoiser, size_t* stateSize,
    size_t* scratchSize) {
    OptixDenoiserOptions options = {};
    options.guideAlbedo = albedo;
    options.guideNormal = normal;
    options.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;
    OptixDenoiser made;
    TRY(optixDenoiserCreate(context, OPTIX_DENOISER_MODEL_KIND_AOV, &options, &made));
    *denoiser = made;
    OptixDenoiserSizes sizes = {};
    TRY(optixDenoiserComputeMemoryResources(made, width, height, &sizes));
    *stateSize = sizes.stateSizeInBytes;
    *scratchSize = sizes.withoutOverlapScratchSizeInBytes;
    return 0;
}

extern "C" int lg_optix_denoiser_setup(void* denoiser, unsigned int width, unsigned int height, CUdeviceptr state, size_t stateSize,
    CUdeviceptr scratch, size_t scratchSize) {
    return optixDenoiserSetup((OptixDenoiser)denoiser, 0, width, height, state, stateSize, scratch, scratchSize);
}

extern "C" int lg_optix_denoiser_free(void* denoiser) { return optixDenoiserDestroy((OptixDenoiser)denoiser); }

static OptixImage2D picture(CUdeviceptr data, unsigned int width, unsigned int height) {
    return {data, width, height, width * 12, 12, OPTIX_PIXEL_FORMAT_FLOAT3};
}

// Pictures are f32 r, g, b; albedo and normal may be 0.
extern "C" int lg_optix_denoise(void* denoiser, unsigned int width, unsigned int height, CUdeviceptr state, size_t stateSize,
    CUdeviceptr scratch, size_t scratchSize, CUdeviceptr input, CUdeviceptr output, CUdeviceptr albedo, CUdeviceptr normal) {
    OptixDenoiserParams params = {};
    OptixDenoiserGuideLayer guide = {};
    if (albedo) guide.albedo = picture(albedo, width, height);
    if (normal) guide.normal = picture(normal, width, height);
    OptixDenoiserLayer layer = {};
    layer.input = picture(input, width, height);
    layer.output = picture(output, width, height);
    return optixDenoiserInvoke((OptixDenoiser)denoiser, 0, &params, state, stateSize, &guide, &layer, 1, 0, 0, scratch, scratchSize);
}
