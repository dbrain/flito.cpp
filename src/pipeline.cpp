#include "pipeline.hpp"
#include "generator.hpp"
#include "glb.hpp"
#include "matte.hpp"
#include "rig.hpp"
#include <future>

std::vector<std::vector<uint8_t>> image_to_glb(const Models & models, VramMeter & meter, const Image & source, const PipelineOptions & o, PipelineReport * report) {
    const Weights & file = *models.shape;
    if (o.rig && !models.rig) throw std::runtime_error("no rig model loaded");
    if (!o.animations.empty() && (!o.rig || !models.motion)) throw std::runtime_error("animations need a rig and a motion model");
    const bool matted = o.cut_again || is_opaque(source);
    if (matted && !models.matte) throw std::runtime_error("the background is still there and no matting model is loaded");
    const auto t0 = std::chrono::steady_clock::now();
    double peak = 0;
    auto stage = [&](const char * name, auto run) {
        { Stage s(meter, name); run(); trim_gpu_pool(); peak = std::max(peak, meter.peak_gib()); }
    };
    // While one network computes, the next one's weights are uploaded, where that does not raise the peak.
    keep_gpu_pool();
    std::future<std::vector<float>> noise = std::async(std::launch::async, make_noise, o.seed);
    Image cut;
    if (matted) stage("matte", [&] { cut = source; cut_out(*models.matte, cut); });
    const Image & image = matted ? cut : source;
    Loaded enc = load_encoder(file), occupancy, mesh_weights, splat_weights;
    std::vector<float> x;
    DeviceArray<float> tokens;
    Photo photo;
    std::vector<Voxel> splat_voxels, mesh_voxels;
    SplatColors splats;
    Mesh mesh;
    FillReport fill;
    std::vector<LowPoly> low;
    TextureReport tex;
    std::vector<std::vector<uint8_t>> glb;

    stage("photo", [&] { x = prepare_rgba(image); if (o.texture.photo) photo = prepare_photo(image); });
    stage("encode", [&] { tokens = fast_encode(file, x, std::move(enc)); });
    stage("generate", [&] { x = fast_generate(file, std::move(tokens), noise.get(), o.steps); });
    for (float & v : x) v = v * file.f32("flito.latent_std") + file.f32("flito.latent_mean");
    auto voxels = [&](const char * prefix, Loaded & next, auto load_next) {
        const std::vector<float> s = fast_structure(file, prefix, x, nullptr, [&] { if (!occupancy) occupancy = load_occupancy(file); });
        std::vector<Voxel> v = occupied(fast_occupancy(file, s, std::move(occupancy), [&] { next = load_next(file); }).data());
        if (v.empty()) throw std::runtime_error("the generated object is empty");
        return v;
    };
    stage("mesh voxels", [&] { mesh_voxels = voxels("mvox", mesh_weights, load_mesh); });
    stage("mesh", [&] {
        const Features feats = fast_mesh_features(file, x, mesh_voxels, std::move(mesh_weights));
        trim_gpu_pool(); // the two halves use arrays of other sizes
        mesh = flexicubes(feats, mesh_voxels, o.fill ? &fill : nullptr);
    });
    // The CPU makes the low-poly mesh while the GPU decodes the splats.
    int flakes = 0;
    std::future<std::vector<LowPoly>> cpu = std::async(std::launch::async, [&] {
        const auto t = std::chrono::steady_clock::now();
        flakes = drop_flakes(mesh);
        if (getenv("FLITO_PROFILE")) printf("    low poly: flakes %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        std::vector<LowPoly> l { make_low_poly(mesh, o.faces, o.texture.atlas) };
        for (int faces : o.lods) l.push_back(make_low_poly(mesh, faces, o.texture.atlas));
        return l;
    });
    stage("splat voxels", [&] { splat_voxels = voxels("vox", splat_weights, load_splats); });
    stage("splats", [&] { splats = fast_splat_colors(file, x, splat_voxels, std::move(splat_weights)); });
    stage("wait low poly", [&] { low = cpu.get(); });
    std::vector<Textures> textures;
    stage("textures", [&] {
        for (const LowPoly & l : low) textures.push_back(bake_textures(mesh, l, splats, photo, o.texture, report && textures.empty() ? &tex : nullptr));
    });
    splats = {};
    Rigged rig;
    if (o.rig) stage("rig", [&] { rig = rig_models(*models.rig, low, o.rig_seed); });
    std::vector<Animation> moves;
    if (!o.animations.empty()) stage("motion", [&] { moves = animate(*models.motion, rig.skeleton, o.animations, o.motion); });
    for (size_t i = 0; i < low.size(); i++) glb.push_back(model_glb(low[i], textures[i], o.rig ? &rig.skeleton : nullptr, o.rig ? &rig.skins[i] : nullptr, moves));
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!o.untextured.empty()) write_glb(o.untextured, mesh);
    if (report) {
        const LowPoly & l = low[0];
        std::vector<int> faces;
        for (const LowPoly & i : low) faces.push_back((int) i.faces.size());
        char b[1024];
        snprintf(b, sizeof b, "  mesh %zu faces, %d flakes dropped, %zu open edges, thin shell %.1f%% -> %.1f%%\n"
            "  low poly %zu faces, %zu vertices (%zu with seams), %d charts filling %.0f%%, %zu open edges before the unwrap\n"
            "  photo: silhouettes overlap %.3f at distance %.2f scale %.3f, covers %.0f%% of the surface; splat colour error %.1f -> %.1f of 255\n",
            mesh.faces.size(), flakes, open_edges(mesh), fill.thin_before * 100, fill.thin_after * 100,
            l.faces.size(), l.vertices, l.position.size(), l.charts, l.atlas_used * 100, l.open_edges,
            tex.overlap, tex.distance, tex.scale, tex.photo_share * 100, tex.color_error_before, tex.color_error);
        *report = { b, seconds, peak, std::move(faces), (int) rig.skeleton.joints.size(), matted, std::move(cut) };
    }
    return glb;
}
