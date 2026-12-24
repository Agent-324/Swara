// Fuse the 40 alternating row/column log-normalizations in Shruti's 4x4 mixer.
#include <math.h>
#include "onnxruntime_c_api.h"

static const char *ORT_API_CALL name(const OrtCustomOp *op) { return "Mix4"; }
static const char *ORT_API_CALL provider(const OrtCustomOp *op) { return "CPUExecutionProvider"; }
static size_t ORT_API_CALL one(const OrtCustomOp *op) { return 1; }
static ONNXTensorElementDataType ORT_API_CALL type(const OrtCustomOp *op, size_t i) {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}
static OrtCustomOpInputOutputCharacteristic ORT_API_CALL required(const OrtCustomOp *op, size_t i) {
    return INPUT_OUTPUT_REQUIRED;
}
static OrtMemType ORT_API_CALL memory(const OrtCustomOp *op, size_t i) { return OrtMemTypeDefault; }
static OrtStatus *ORT_API_CALL create(const OrtCustomOp *op, const OrtApi *api,
                                      const OrtKernelInfo *info, void **out) {
    *out = (void *)api;
    return NULL;
}
static void ORT_API_CALL destroy(void *p) {}

#define TRY(expr) do { OrtStatus *err = (expr); if (err) return err; } while (0)
static OrtStatus *ORT_API_CALL compute(void *p, OrtKernelContext *ctx) {
    const OrtApi *api = p;
    const OrtValue *in;
    OrtValue *out;
    OrtTensorTypeAndShapeInfo *shape;
    int64_t dims[4];
    size_t rank, count;
    TRY(api->KernelContext_GetInput(ctx, 0, &in));
    TRY(api->GetTensorTypeAndShape(in, &shape));
    OrtStatus *error = api->GetDimensionsCount(shape, &rank);
    if (!error && (rank < 2 || rank > 4))
        error = api->CreateStatus(ORT_INVALID_ARGUMENT, "Unexpected mixer rank");
    if (!error) error = api->GetDimensions(shape, dims, rank);
    if (!error) error = api->GetTensorShapeElementCount(shape, &count);
    api->ReleaseTensorTypeAndShapeInfo(shape);
    if (error) return error;
    if (dims[rank-2] != 4 || dims[rank-1] != 4)
        return api->CreateStatus(ORT_INVALID_ARGUMENT, "Expected a 4x4 matrix");
    TRY(api->KernelContext_GetOutput(ctx, 0, dims, rank, &out));
    const float *src;
    float *dest;
    TRY(api->GetTensorData(in, (const void **)&src));
    TRY(api->GetTensorMutableData(out, (void **)&dest));
    for (size_t base = 0; base < count; base += 16) {
        float a[16];
        memcpy(a, src + base, sizeof a);
        for (int step = 0; step < 40; ++step) {
            int stride = step % 2 ? 4 : 1;
            for (int j = 0; j < 4; ++j) {
                float *v = a + j * (step % 2 ? 1 : 4);
                float m = v[0];
                for (int k = 1; k < 4; ++k) if (v[k*stride] > m) m = v[k*stride];
                float sum = 0;
                for (int k = 0; k < 4; ++k) sum += expf(v[k*stride]-m);
                float norm = m + logf(sum);
                for (int k = 0; k < 4; ++k) v[k*stride] -= norm;
            }
        }
        for (int k = 0; k < 16; ++k) dest[base+k] = expf(a[k]);
    }
    return NULL;
}

static OrtCustomOp op = {
    .version=ORT_API_VERSION, .GetName=name, .GetExecutionProviderType=provider,
    .GetInputType=type, .GetOutputType=type, .GetInputTypeCount=one, .GetOutputTypeCount=one,
    .KernelDestroy=destroy, .GetInputCharacteristic=required, .GetOutputCharacteristic=required,
    .GetInputMemoryType=memory, .CreateKernelV2=create, .KernelComputeV2=compute
};

// One process-lifetime domain per loaded library.
__declspec(dllexport) OrtStatus *ORT_API_CALL RegisterCustomOps(
        OrtSessionOptions *options, const OrtApiBase *base) {
    const OrtApi *api = base->GetApi(ORT_API_VERSION);
    static OrtCustomOpDomain *domain;
    if (!domain) {
        OrtCustomOpDomain *created;
        TRY(api->CreateCustomOpDomain("swara", &created));
        TRY(api->CustomOpDomain_Add(created, &op));
        domain = created;
    }
    return api->AddCustomOpDomain(options, domain);
}
