#include "pipeline.hpp"
#include "clips.hpp"
#include "crawl.hpp"
#include "facing.hpp"
#include "generator.hpp"
#include "glb.hpp"
#include "matte.hpp"
#include "rig.hpp"
#include <cstring>
#include <future>
#include <map>
#include <tuple>

namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Stages { // each gives back the GPU memory it used
    VramMeter & meter;
    double peak = 0;
    template <class F> void operator()(const char * name, F run) {
        Stage s(meter, name);
        run();
        trim_gpu_pool();
        peak = std::max(peak, meter.peak_gib());
    }
};
void check_moves(const Models & models, const PipelineOptions & o, bool has_bones) {
    if (o.rig && !models.rig) throw std::runtime_error("no rig model loaded");
    if (!o.animations.empty() && !o.rig && !has_bones) throw std::runtime_error("animations need a rig");
    if (!o.animations.empty() && !models.motion) throw std::runtime_error("no motion model loaded");
}
Mesh weld(const Mesh & m) { // vertices at the same place become one
    std::map<std::array<float, 3>, int32_t> seen;
    Mesh r;
    std::vector<int32_t> to;
    for (const auto & v : m.vertices) {
        const auto [i, is_new] = seen.try_emplace(v, (int32_t) r.vertices.size());
        if (is_new) r.vertices.push_back(v);
        to.push_back(i->second);
    }
    for (const auto & f : m.faces) if (to[f[0]] != to[f[1]] && to[f[1]] != to[f[2]] && to[f[2]] != to[f[0]]) r.faces.push_back({ to[f[0]], to[f[1]], to[f[2]] });
    return r;
}
struct Rigged {
    Rig rig;
    Anatomy anatomy;
    std::optional<float> facing;
    std::optional<Tube> body; // of a snake or a worm; replaces the network's skeleton
    int tries = 0;
    float best = 0;
    bool as_tube(const Mesh & model, const PipelineOptions & o) {
        body = tube(model);
        if (!body) return false;
        for (int round = 0; round < 2; round++) { // the head is the root
            anatomy = study(body->skeleton, o.parts, model.vertices, facing ? &*facing : nullptr);
            if (anatomy.crawls.empty()) { body.reset(); return false; }
            if (!anatomy.crawls.front()) break;
            body->turn_round();
        }
        rig.skeleton = body->skeleton;
        return true;
    }
    void make(const Weights & file, const Mesh & model, const PipelineOptions & o) {
        if (o.limbless && as_tube(model, o)) { tries = 1; return; }
        for (; tries < o.RIG_TRIES; tries++) {
            Rig r = make_rig(file, model, o.rig_seed + 7919 * tries);
            Anatomy a = study(r.skeleton, o.parts, model.vertices, facing ? &*facing : nullptr);
            // Without a list of parts, what looks like a person has to have both sides alike, and what looks like nothing gets a few more chances
            const bool alone = o.parts.empty() && o.humanoid && !o.as_pictured;
            const float alike = alone ? likeness(r.skeleton, a.labels, model.vertices) : 0;
            const bool known = std::any_of(a.labels.begin(), a.labels.end(), [](const std::string & l) { return l != "Bone"; });
            auto robed = [&] { // how good it is once it has legs
                Skeleton s = r.skeleton;
                std::vector<std::string> labels, names;
                std::vector<Skin> none;
                return give_legs(s, labels, names, { &model.vertices }, none) ? 0.95f * likeness(s, labels, model.vertices) : 0;
            };
            float lo[3] { 1e30f, 1e30f, 1e30f }, hi[3] { -1e30f, -1e30f, -1e30f };
            for (const auto & p : model.vertices) for (int k = 0; k < 3; k++) { lo[k] = std::min(lo[k], p[k]); hi[k] = std::max(hi[k], p[k]); }
            const bool lies = std::max(hi[0] - lo[0], hi[1] - lo[1]) > hi[2] - lo[2]; // longer than tall
            const float score = !alone ? a.found + a.score : known ? alike + (a.crawls.empty() || lies ? 0.01f : 0) : robed();
            const bool animal = known && !alike && lies; // its legs were found
            const bool same = tries && std::fabs(score - best) < 0.04f && score > 0.55f; // it will not get better
            if (!tries || score > best) { rig = std::move(r); anatomy = std::move(a); best = score; }
            if (alone && !anatomy.crawls.empty() && lies) { tries++; break; }
            if (alone ? tries + 1 >= (best > 0.02f ? 4 : 3) || best > 0.75f || same || animal : anatomy.good) { tries++; break; }
        }
        if (!anatomy.crawls.empty()) { const Anatomy before = anatomy; if (!as_tube(model, o)) anatomy = before; }
    }
    std::vector<Skin> skins(const std::vector<const Mesh *> & models) const {
        if (body) return body->skins(models);
        std::vector<std::string> labels = anatomy.labels;
        for (size_t j = 0; j < labels.size(); j++) if (anatomy.sheet[j] && labels[j] != "Bone") labels[j] = "Wing"; // its surface is no loose part, however far
        return make_skins(rig, labels, models);
    }
};
std::vector<Animation> clips(const Models & models, const Skeleton & skeleton, const Anatomy & a, const std::vector<std::array<float, 3>> & surface, const PipelineOptions & o, const float * facing) {
    if (!a.crawls.empty()) {
        const std::optional<Turn> lay = lay_flat(surface);
        float floor = 1e30f;
        for (const auto & p : surface) floor = std::min(floor, p[2]);
        if (!lay) return crawl(skeleton, a.crawls, a.heading, surface, o.animations, { { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } } }, floor);
        std::vector<std::array<float, 3>> flat;
        for (const auto & p : surface) flat.push_back(*lay * p);
        const Skeleton lying = turned(skeleton, *lay);
        const Anatomy b = study(lying, o.parts, flat, facing); // which end is the head shows better now
        return crawl(lying, b.crawls.empty() ? a.crawls : b.crawls, b.crawls.empty() ? a.heading : b.heading, flat, o.animations, *lay, floor);
    }
    if (o.animations.empty()) return {};
    std::vector<Animation> r = animate(*models.motion, skeleton, a.labels, a.heading, o.animations, o.motion);
    const std::vector<HandTurn> hands = hand_turns(skeleton, a.labels, a.heading, surface);
    for (size_t i = 0; i < r.size(); i++) { turn_hands(r[i], hands); finish(r[i], skeleton, o.animations[i].ends); }
    return r;
}
Turn round(float heading) { // so that what looks there looks along +x
    const float c = std::cos(heading), s = std::sin(heading);
    return { { { c, s, 0 }, { -s, c, 0 }, { 0, 0, 1 } } };
}
Turn operator*(const Turn & a, const Turn & b) {
    Turn r {};
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) r[i][j] += a[i][k] * b[k][j];
    return r;
}
void become(Anatomy & a, const Humanoid & h) {
    a.labels = h.labels; a.names = h.names; a.heading = 0;
    a.moving.clear(); a.sheet.assign(h.labels.size(), 0);
}
std::vector<ClipReport> about(const std::vector<Animation> & moves, const PipelineOptions & o) {
    std::vector<ClipReport> r;
    for (const Animation & a : moves) {
        bool loops = a.partial;
        for (const Prompt & p : o.animations) if (p.name == a.name) loops = p.ends == Ends::Loop;
        r.push_back({ a.name, (a.frames - 1) / a.fps, loops, a.still });
    }
    return r;
}
} // namespace

std::vector<Gltf> image_to_model(const Models & models, VramMeter & meter, const Image & source, const PipelineOptions & o, PipelineReport * report) {
    if (!models.shape) throw std::runtime_error("no shape model loaded");
    const Weights & file = *models.shape;
    check_moves(models, o, false);
    const bool matted = o.cut_again || is_opaque(source);
    if (matted && !models.matte && !o.drawing) throw std::runtime_error("the background is still there and no matting model is loaded");
    const auto t0 = Clock::now();
    Stages stage { meter };
    // While one network computes, the next one's weights are uploaded, where that does not raise the peak.
    keep_gpu_pool();
    std::future<std::vector<float>> noise = std::async(std::launch::async, make_noise, o.seed);
    Image cut;
    if (matted) stage("matte", [&] { cut = source; if (o.drawing) cut_drawing(cut); else cut_out(*models.matte, cut); });
    const Image & image = matted ? cut : source;
    Loaded enc = load_encoder(file), occupancy, mesh_weights, splat_weights;
    std::vector<float> x;
    DeviceArray<float> tokens;
    Photo photo;
    std::vector<Voxel> splat_voxels, mesh_voxels;
    SplatColors splats;
    Mesh mesh;
    FillReport fill;
    TextureReport tex;

    stage("photo", [&] { x = prepare_rgba(image); if (o.textured && o.texture.photo) photo = prepare_photo(image); });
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
    // From here on the CPU works beside the GPU: it simplifies while the splats are decoded, unwraps while the skeleton is
    // made, and spreads the skinning weights while the motion is. Only the textures need all of the shape.
    int flakes = 0;
    std::optional<float> facing;
    std::shared_future<std::vector<Mesh>> simple = std::async(std::launch::async, [&] {
        flakes = drop_flakes(mesh);
        std::vector<Mesh> r { simplify(mesh, o.faces) };
        if (o.facing) facing = mirror_heading(r[0].vertices, *o.facing);
        for (int faces : o.lods) r.push_back(simplify(mesh, faces));
        return r;
    }).share();
    std::future<std::vector<LowPoly>> unwrapping = std::async(std::launch::async, [&] {
        std::vector<LowPoly> r;
        for (const Mesh & m : simple.get()) r.push_back(o.textured ? unwrap(m, o.texture.atlas) : unwrapped(m));
        return r;
    });
    if (o.textured) {
        stage("splat voxels", [&] { splat_voxels = voxels("vox", splat_weights, load_splats); });
        stage("splats", [&] { splats = fast_splat_colors(file, x, splat_voxels, std::move(splat_weights)); });
    }
    stage("wait simplify", [&] { simple.wait(); });
    Rigged made;
    made.facing = facing;
    std::future<std::vector<Skin>> skinning;
    if (o.rig) {
        stage("rig", [&] { made.make(*models.rig, simple.get()[0], o); });
        skinning = std::async(std::launch::async, [&] {
            std::vector<const Mesh *> all;
            for (const Mesh & m : simple.get()) all.push_back(&m);
            return made.skins(all);
        });
    }
    // The shape and its textures stay as the picture shows them; what is packed at the end may be turned
    Skeleton skeleton = made.rig.skeleton;
    Anatomy anatomy = made.anatomy; // the skinning beside this still reads the other
    std::vector<std::array<float, 3>> seen = simple.get()[0].vertices;
    const Front front = o.as_pictured ? Front::X : Front::Z;
    std::optional<Turn> lay;
    auto turn = [&](const Turn & t) {
        for (auto & p : seen) p = t * p;
        if (o.rig) { skeleton = turned(skeleton, t); anatomy = study(skeleton, o.parts, seen, facing ? &*facing : nullptr); }
        lay = lay ? t * *lay : t;
    };
    if (o.limbless || !anatomy.crawls.empty()) if (const auto flat = lay_flat(seen)) turn(*flat);
    std::vector<Skin> skins;
    std::optional<Humanoid> person;
    if (o.rig && o.humanoid && !o.as_pictured && anatomy.crawls.empty()) stage("humanoid", [&] {
        skins = skinning.get();
        const auto before = std::make_tuple(skeleton, anatomy, skins);
        if (!likeness(skeleton, anatomy.labels)) {
            std::vector<const std::vector<std::array<float, 3>> *> surfaces;
            for (const Mesh & m : simple.get()) surfaces.push_back(&m.vertices);
            give_legs(skeleton, anatomy.labels, anatomy.names, surfaces, skins);
        }
        person = humanoid(skeleton, anatomy.labels, anatomy.names, anatomy.heading, { seen, simple.get()[0].faces }, skins[0]);
        if (!person) { std::tie(skeleton, anatomy, skins) = before; return; }
        for (size_t i = 0; i < seen.size(); i++) seen[i] = person->moved(skins[0].joints[i], skins[0].weights[i], seen[i]);
        skeleton = person->skeleton;
        become(anatomy, *person);
        facing = 0;
    });
    if (const float heading = o.rig ? anatomy.heading : facing.value_or(0); !o.as_pictured && !person && std::fabs(heading) > 0.02f) { facing = 0; turn(round(heading)); }
    std::vector<Grip> grips;
    if (o.held) grips = { handle({ seen, simple.get()[0].faces }, facing.value_or(0)) };
    else if (o.rig && anatomy.crawls.empty()) grips = hand_grips(find_hands(skeleton, anatomy.labels, anatomy.heading, seen));
    std::vector<Animation> moves;
    std::string not_animated;
    if (!o.animations.empty()) stage("motion", [&] {
        try { moves = clips(models, skeleton, anatomy, seen, o, facing ? &*facing : nullptr); }
        catch (const CannotAnimate & e) { not_animated = e.what(); } // the model is still worth having
    });
    std::vector<LowPoly> low;
    stage("wait unwrap", [&] { low = unwrapping.get(); });
    std::vector<Textures> textures(low.size());
    if (o.textured) stage("textures", [&] {
        for (size_t i = 0; i < low.size(); i++) textures[i] = bake_textures(mesh, low[i], splats, photo, o.texture, report && !i ? &tex : nullptr);
    });
    std::vector<Gltf> r;
    stage("pack", [&] {
        if (o.rig && skins.empty()) skins = skinning.get();
        for (size_t i = 0; i < low.size(); i++) {
            if (lay) {
                for (auto & p : low[i].position) p = *lay * p;
                for (auto & v : low[i].normal) v = *lay * v;
                for (auto & t : low[i].tangent) { const std::array<float, 3> v = *lay * std::array<float, 3> { t[0], t[1], t[2] }; t = { v[0], v[1], v[2], t[3] }; }
            }
            Skin s; // the unwrap has split vertices along its seams
            if (o.rig) for (int32_t v : low[i].of) { s.joints.push_back(skins[i].joints[v]); s.weights.push_back(skins[i].weights[v]); }
            if (person) for (size_t v = 0; v < low[i].position.size(); v++) {
                auto go = [&](const std::array<float, 3> & p, bool direction) { return person->moved(s.joints[v], s.weights[v], p, direction); };
                low[i].position[v] = go(low[i].position[v], false);
                low[i].normal[v] = go(low[i].normal[v], true);
                if (low[i].tangent.empty()) continue;
                auto & t = low[i].tangent[v];
                const std::array<float, 3> a = go({ t[0], t[1], t[2] }, true);
                t = { a[0], a[1], a[2], t[3] };
            }
            r.push_back(model_gltf(low[i], textures[i], front));
            if (o.held) add_grip(r[i], front, grips[0]);
            if (!o.rig) continue;
            add_skeleton(r[i], front, skeleton, anatomy.names, person ? person->moved(s) : s, person ? person->axes : std::vector<Humanoid::Axes>());
            for (const Grip & g : grips) add_grip(r[i], front, g);
            if (!moves.empty()) add_animations(r[i], front, moves);
        }
    });
    const double seconds = since(t0);
    if (!o.untextured.empty()) write_glb(o.untextured, mesh);
    if (report) {
        const LowPoly & l = low[0];
        std::vector<int> faces;
        for (const LowPoly & i : low) faces.push_back((int) i.faces.size());
        char b[1024];
        int n = snprintf(b, sizeof b, "  mesh %zu faces, %d flakes dropped, %zu open edges, thin shell %.1f%% -> %.1f%%\n  low poly %zu faces, %zu vertices, %zu open edges\n",
            mesh.faces.size(), flakes, open_edges(mesh), fill.thin_before * 100, fill.thin_after * 100, l.faces.size(), l.vertices, l.open_edges);
        if (o.textured) snprintf(b + n, sizeof b - n, "  unwrap: %zu vertices with seams, %d charts filling %.0f%%\n"
            "  photo: silhouettes overlap %.3f at distance %.2f scale %.3f, covers %.0f%% of the surface; splat colour error %.1f -> %.1f of 255\n",
            l.position.size(), l.charts, l.atlas_used * 100, tex.overlap, tex.distance, tex.scale, tex.photo_share * 100, tex.color_error_before, tex.color_error);
        if (!not_animated.empty()) n = (int) strlen(b), snprintf(b + n, sizeof b - n, "  no animations: %s\n", not_animated.c_str());
        *report = { b, seconds, stage.peak, std::move(faces), skeleton, anatomy, o.rig ? anatomy.heading : facing.value_or(0), made.tries, matted, std::move(cut), not_animated, about(moves, o), grips, person.has_value(), person ? person->added : std::vector<std::string>(), person && person->arms_kept };
    }
    return r;
}

void move_model(const Models & models, VramMeter & meter, Gltf & model, Front front, const PipelineOptions & o, PipelineReport * report) {
    constexpr size_t MOST = 60000; // faces that the rig looks at; more are simplified and get the weights of what is nearest
    check_moves(models, o, has_skeleton(model));
    if (o.rig && has_skeleton(model)) throw std::runtime_error("the model already has a skeleton");
    const auto t0 = Clock::now();
    Stages stage { meter };
    keep_gpu_pool();
    Mesh all, seen;
    Rigged made;
    if (o.limbless) made.facing = o.facing;
    std::future<std::vector<Skin>> skinning;
    Skeleton skeleton;
    Skin skin;
    std::optional<Humanoid> person;
    if (o.rig) {
        stage("read", [&] {
            all = surface(model, front);
            seen = all.faces.size() > MOST ? simplify(weld(all), 21000) : all;
        });
        stage("rig", [&] { made.make(*models.rig, seen, o); });
        skeleton = made.rig.skeleton;
        skinning = std::async(std::launch::async, [&] { return made.skins({ &all }); });
        if (o.humanoid && made.anatomy.crawls.empty()) stage("humanoid", [&] {
            std::vector<Skin> one = skinning.get();
            const auto before = std::make_tuple(skeleton, made.anatomy, one[0]);
            if (!likeness(skeleton, made.anatomy.labels)) give_legs(skeleton, made.anatomy.labels, made.anatomy.names, { &all.vertices }, one);
            skin = std::move(one[0]);
            person = humanoid(skeleton, made.anatomy.labels, made.anatomy.names, made.anatomy.heading, all, skin);
            if (person && !move_vertices(model, front, [&](size_t v, const std::array<float, 3> & p, bool direction) { return person->moved(skin.joints[v], skin.weights[v], p, direction); })) person.reset();
            if (!person) { std::tie(skeleton, made.anatomy, skin) = before; return; }
            skin = person->moved(skin);
            skeleton = person->skeleton;
            become(made.anatomy, *person);
        });
    } else {
        skeleton = read_skeleton(model, front);
        made.anatomy = study(skeleton, o.parts, surface(model, front).vertices, made.facing ? &*made.facing : nullptr);
    }
    std::vector<Animation> moves;
    if (!o.animations.empty()) stage("motion", [&] { moves = clips(models, skeleton, made.anatomy, surface(model, front).vertices, o, made.facing ? &*made.facing : nullptr); });
    std::vector<Hand> hands;
    if (made.anatomy.crawls.empty()) hands = find_hands(skeleton, made.anatomy.labels, made.anatomy.heading, surface(model, front).vertices);
    if (o.hold_poses) for (Animation & a : hold_poses(skeleton, made.anatomy.labels, made.anatomy.heading, hands)) moves.push_back(std::move(a));
    stage("pack", [&] {
        if (o.rig) add_skeleton(model, front, skeleton, made.anatomy.names, skin.joints.empty() ? skinning.get()[0] : skin, person ? person->axes : std::vector<Humanoid::Axes>());
        for (const Grip & g : hand_grips(hands)) add_grip(model, front, g);
        if (!moves.empty()) add_animations(model, front, moves);
    });
    if (report) { *report = {}; report->seconds = since(t0); report->peak_gib = stage.peak; report->skeleton = skeleton; report->anatomy = made.anatomy; report->heading = made.anatomy.heading; report->humanoid = person.has_value(); if (person) { report->added = person->added; report->arms_kept = person->arms_kept; } report->rig_tries = made.tries; report->clips = about(moves, o); report->faces = { o.rig ? (int) all.faces.size() : 0 }; }
}
