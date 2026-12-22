#include "jpeg.hpp"
#include <nvjpeg.h>

static void check(nvjpegStatus_t s) { if (s != NVJPEG_STATUS_SUCCESS) throw std::runtime_error("nvJPEG status " + std::to_string((int) s)); }

struct JpegEncoder::State {
    nvjpegHandle_t h = nullptr;
    nvjpegEncoderState_t state = nullptr;
    nvjpegEncoderParams_t params = nullptr;
    State() { check(nvjpegCreateSimple(&h)); check(nvjpegEncoderStateCreate(h, &state, nullptr)); check(nvjpegEncoderParamsCreate(h, &params, nullptr)); }
    ~State() { nvjpegEncoderParamsDestroy(params); nvjpegEncoderStateDestroy(state); nvjpegDestroy(h); }
};

JpegEncoder::JpegEncoder() : starting_(std::async(std::launch::async, [] { return std::make_unique<State>(); })) {}
JpegEncoder::~JpegEncoder() = default;

std::vector<uint8_t> JpegEncoder::encode(const uint8_t * rgb, int width, int height, int quality) {
    if (!state_) state_ = starting_.get();
    State & e = *state_;
    check(nvjpegEncoderParamsSetQuality(e.params, quality, nullptr));
    check(nvjpegEncoderParamsSetSamplingFactors(e.params, NVJPEG_CSS_444, nullptr));
    check(nvjpegEncoderParamsSetOptimizedHuffman(e.params, 1, nullptr));
    nvjpegImage_t image {};
    image.channel[0] = const_cast<unsigned char *>(rgb);
    image.pitch[0] = (size_t) width * 3;
    check(nvjpegEncodeImage(e.h, e.state, e.params, &image, NVJPEG_INPUT_RGBI, width, height, nullptr));
    size_t n = 0;
    check(nvjpegEncodeRetrieveBitstream(e.h, e.state, nullptr, &n, nullptr));
    std::vector<uint8_t> out(n);
    check(nvjpegEncodeRetrieveBitstream(e.h, e.state, out.data(), &n, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    out.resize(n);
    return out;
}
