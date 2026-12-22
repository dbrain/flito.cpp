#include "mesh_decoder.hpp"

DeviceArray<float> mesh_queries(const Weights & file, const Component & w, ggml_backend_t backend,
                                const std::vector<float> & latents, const std::vector<Voxel> & voxels, Attn attn) {
    Graph g(backend, w, attn);
    ggml_tensor * x = voxel_queries(g, file, "mesh", latents, voxels);
    g.build({ x });
    g.run();
    ggml_backend_synchronize(backend);
    return g.take(x);
}
