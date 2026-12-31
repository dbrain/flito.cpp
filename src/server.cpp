// flito-server: image or text -> model over HTTP, one job at a time on each card. As jobs:
//   GET  /v1/health
//   POST /v1/image-to-rig[?wait=1]   multipart: "request" (JSON, optional) + "image", or the image as the body -> job
//        The model also follows the contract in game_asset.hpp, whose manifest is the job's metadata.game_asset.
//   GET  /v1/jobs/ID, /v1/jobs/ID/result, /v1/jobs/ID/lod/1, /v1/jobs/ID/lod/2
//   GET  /v1/jobs/ID/cutout          the image without its background, if the job removed it
//   GET  /v1/metrics
// Headers any of the POSTs that make a job may have: X-Priority (0 to 100, else 50; higher goes first, then older. A job that has begun is
//   never interrupted) and X-Summon-Id (goes into the log). A job whose client hangs up before it has begun is dropped.
// and also
//   POST /v1/generate                same input -> the .glb itself
//   POST /v1/draw                    a request with a "prompt" -> the picture, a .png
//   POST /v1/matte                   same input -> the image without its background, a .png
//   POST /v1/rig                     multipart: "request" (JSON, optional) + "model", or a .glb as the body -> that model with a skeleton
//   POST /v1/animate                 same input, "animations" required -> that model with those clips; gets a skeleton first if it has none
//   POST /v1/load, /v1/unload        weights in RAM and the GPU, now
//   GET  /v1/gpu/status              {"loaded", "gpu", "busy", "keeping", "kept_mib"}, for a scheduler that shares the card. With several
//                                    cards it is about the first, or the one in ?gpu=UUID; "cards" has the same for each
//   POST /v1/gpu/trim                gives up weights kept by --keep: {"keep": "none", "text" or "draw"} or {"free_mib": N}, and does
//                                    without them for "seconds" (30). A job goes on, streaming. Answers once the memory is free.
//                                    {"keep_mib": N}: keeps at most that much for "seconds"; a later one replaces it, so it can also lift it.
//                                    "gpu": only on that card, else on all. Answers as /v1/gpu/status does
//   POST /unload                     gives the GPU back but keeps the weights in RAM; a running job is finished first
// Instead of an image, all that make a model take "prompt": the picture is drawn first and can be had from /v1/jobs/ID/picture.
//   Requests without a file may be plain JSON. With it go: pose (see posed_prompt in draw.hpp; "any"), picture_seed (seed).
// Request fields: seed, steps, faces, atlas, texture_mode ("generated" = no photo), normal_map, fill, generate_lods,
//   gpu (the UUID of the card to use; any of the server's if left out. A job's "gpu" and metadata.gpu say which one it was),
//   rig (true: a skeleton and skinning weights), rig_seed, skeleton ("mixamo": a body on two legs gets Mixamo's bones and a T-pose,
//     see humanoid.hpp; "plain": it stays as pictured, with names such as "Left Forearm". Ignored by /v1/image-to-rig, which is always plain),
//   parts ([{"name": "wing", "motion": "flap", "count": 2}]: what it moves with; motion is spin, swing, flap, bob or none. The
//     skeleton is chosen for having them, its bones are named after them and metadata.parts says how many were found),
//   facing ("viewer", "right" or "left": where the front of the thing in the image points; "right" if pose is "vehicle", "left" if "limbless". Its exact direction
//     is measured on the model. Without it a vehicle seen from the side counts that side as its front),
//   limbless (true: a snake or a worm. It is laid on the ground, gets a chain of bones and computed clips: anything that travels, an
//     attack, or else resting. The default if pose is "limbless"; otherwise the skeleton mostly tells),
//   held (true: something to hold, such as a sword. In one piece, without a skeleton, with a node "Grip"; see grip.hpp),
//   animations ({"walk": "a person walks forward"} or {"bow": {"prompt": "...", "ends": "rest"}}: clips of two seconds, by name;
//     ends is free, as the network made it, rest, out of the rest pose and back to it for a clip played once, or loop; they turn rig on;
//     a skeleton that cannot be animated, such as a truck's, still returns the model, with metadata.animations_skipped).
//   texture (false: only the shape, no colours or unwrap),
//   remove_background (true: matting even if the image has transparency),
//   matting ("rmbg" or "ben3", whichever --matte files were passed; the first one is the default. "drawing" is for a drawing on paper,
//     whatever the files: it keeps what the outlines enclose and makes thin lines sturdier).
// An image without transparency has its background removed first; naming a matting model does that to any image. What needs a
// network that was not passed is refused. Only the networks a job uses are loaded.
// /v1/matte also knows: sensitivity (0 to 1; less drops what the network is unsure about), mask_offset (pixels, grows or shrinks
//   the mask), mask_blur (pixels), invert, refine (false: leave the background's colour in soft edges), bg_mode ("alpha", or "color"
//   for an opaque image on bg_color, "#rrggbb"), mask_only (true: the mask itself, in grey). The answer's X-Matting and X-Seconds
//   headers say which network did it and how long it took.
// /v1/rig and /v1/animate know: rig_seed, seed, parts, animations, front ("x", "z", "-x" or "-z": where the model looks; the
//   default is right for models made here and z, as glTF has it, for others).
// They also know: hold_poses (true: clips "Hold Right" and "Hold Left", which only move that arm, to lay over other clips),
//   clips_only (true: the answer has the skeleton and the new clips and no surface; its nodes are those of the model). The answer's
//   X-Clips header lists the clips: name, seconds, loops, and still, if one hardly moves even after more tries.
// With ?wait=0 those that answer with a file answer with a job right away instead, as /v1/image-to-rig does.
// GET / is a web page for all of this, if --ui DIR was passed.
// The GPU is given back completely after --gpu-idle seconds without work, the RAM after --ram-idle; with --keep never, unless they are set.
// Several cards: --gpu UUID[,keep=text][,min-free=1.0][,spare=1.5][,gpu-idle=30] for each; what it leaves out is as --keep, --min-free etc.
//   say. They share one queue and one copy of the weights in RAM. The most urgent job goes to the fastest card that is idle and has
//   --min-free GiB of VRAM; while none has, it stays in the queue, for up to --wait-for-gpu seconds. Without --gpu there is one
//   card, the first in CUDA_VISIBLE_DEVICES.
#include "draw.hpp"
#include "game_asset.hpp"
#include "matte.hpp"
#include "pipeline.hpp"
#include "httplib.h"
#include "json.hpp"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <set>

using nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace {

struct BadRequest : std::runtime_error { using std::runtime_error::runtime_error; };

double unix_time() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

struct Job {
    std::string id, status = "queued", error;
    enum class Kind { Image, Matte, Model, Draw } kind = Kind::Image;
    std::string image; // encoded, dropped when done
    Gltf given;        // for Kind::Model
    Front front = Front::X;
    bool game_asset = false; // follow game_asset.hpp
    json manifest;
    PipelineOptions options;
    std::string matting; // which network, "" for none
    MatteOptions matte;  // for Kind::Matte
    std::vector<uint8_t> png;
    std::string prompt; // drawn instead of an image; complete
    DrawOptions drawing;
    std::vector<uint8_t> picture;
    json echo;         // request fields as understood
    double created = unix_time(), updated = created, started = 0, completed = 0;
    std::vector<std::vector<uint8_t>> glb;
    bool clips_only = false;
    PipelineReport report;
    int priority = 50;  // X-Priority: 0 to 100, higher goes first
    std::string summon; // X-Summon-Id, for the log
    std::string gpu;    // the card it must run on, "" for any; the one it runs on once it has begun
    double queued() const { return (started ? started : completed ? completed : unix_time()) - created; } // seconds
    bool finished() const { return status == "completed" || status == "failed"; }
};
using JobPtr = std::shared_ptr<Job>;

json clips_json(const Job & j) {
    json r = json::array();
    for (const ClipReport & c : j.report.clips) r.push_back({ {"name", c.name}, {"seconds", c.seconds}, {"loops", c.loops}, {"still", c.still} });
    return r;
}

struct Card { // and the worker that computes on it
    int index;       // CUDA's number for it
    std::string gpu; // as in CUDA_VISIBLE_DEVICES
    VramMeter meter;
    double speed = meter.speed(), min_free_gib = 1.0, spare_gib = 1.5;
    keep::Stage keeping = keep::NONE;
    int gpu_idle = 30;
    std::unique_ptr<Drawer> drawer;
    std::atomic<bool> on_gpu { false };
    // guarded by the service's m_
    bool busy = false, idle = false;         // computes a job; waits for something to do
    JobPtr waiting;                          // the job it would begin if it had the room,
    Clock::time_point since {}, last = Clock::now(); // from when on; end of its last work
    std::thread worker;
    Card(int i, const std::string & id) : index(i), gpu(id), meter(id) {}
};

class Service {
public:
    std::string model, rig, motion, draw;
    std::deque<Card> cards; // not empty
    std::vector<std::pair<std::string, std::string>> mattes; // name, file
    int ram_idle = 900, wait_for_gpu = 60, steps = 4;
    static constexpr size_t QUEUE = 64, KEEP = 32; // finished jobs stay fetchable until this many newer ones

    std::vector<std::string> matte_names() const { std::vector<std::string> n; for (auto & m : mattes) n.push_back(m.first); n.push_back("drawing"); return n; }
    void start() {
        for (Card & c : cards) keep::configure(c.index, c.keeping, c.spare_gib, [&c] { return c.meter.free_gib(); });
        for (Card & c : cards) c.worker = std::thread([this, &c] { work(c); });
    }
    void stop() {
        { std::lock_guard<std::mutex> l(m_); stop_ = true; }
        wake_.notify_all();
        changed_.notify_all();
        for (Card & c : cards) if (c.worker.joinable()) c.worker.join();
        try { release_ram(); } catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); }
    }
    Card * card(const std::string & gpu) { for (Card & c : cards) if (c.gpu == gpu) return &c; return nullptr; }
    std::string gpus() const { std::string s; for (const Card & c : cards) s += (s.empty() ? "" : " or ") + c.gpu; return s; }

    JobPtr submit(JobPtr j) { // null when the queue is full of jobs that matter as much
        std::lock_guard<std::mutex> l(m_);
        if (stop_) return nullptr;
        if (queue_.size() >= QUEUE) {
            auto least = queue_.begin(); // the newest of the lowest priority
            for (auto i = queue_.begin(); i != queue_.end(); ++i) if ((*i)->priority <= (*least)->priority) least = i;
            if ((*least)->priority >= j->priority) return nullptr;
            drop(least, "queue_full");
        }
        static std::mt19937_64 rng { std::random_device {}() };
        char id[33];
        snprintf(id, sizeof id, "%016llx%016llx", (unsigned long long) rng(), (unsigned long long) rng());
        j->id = id;
        jobs_[j->id] = j;
        order_.push_back(j->id);
        for (size_t i = 0; order_.size() > KEEP && i < order_.size();) {
            if (jobs_[order_[i]]->finished()) { jobs_.erase(order_[i]); order_.erase(order_.begin() + i); } else i++;
        }
        queue_.push_back(j);
        accepted_++;
        wake_.notify_all();
        return j;
    }
    // Until the job is done. One that has not begun is dropped when its client hangs up.
    void wait(const JobPtr & j, const httplib::Request & q) {
        std::unique_lock<std::mutex> l(m_);
        while (!changed_.wait_for(l, std::chrono::milliseconds(500), [&] { return j->finished() || stop_; })) {
            const auto i = std::find(queue_.begin(), queue_.end(), j);
            if (i != queue_.end() && q.is_connection_closed()) drop(i, "client_gone");
        }
    }
    JobPtr find(const std::string & id) { std::lock_guard<std::mutex> l(m_); auto i = jobs_.find(id); return i == jobs_.end() ? nullptr : i->second; }

    // Asks the worker to load or give things back and waits until it has. Returns the error, if any.
    enum class Want { Load, FreeGpu, FreeAll };
    std::string control(Want want) {
        std::unique_lock<std::mutex> l(m_);
        const long ticket = ++asked_;
        want_ = want;
        wake_.notify_all();
        changed_.wait(l, [&] { return done_ >= ticket || stop_; });
        return control_error_;
    }

    json gpu_status(const Card * one = nullptr) {
        auto about = [&](const Card & c) {
            const char * keeping = keep::name(keep::stage(c.index)); // these may wait for the GPU, so not with m_ held
            const size_t kept = keep::bytes(c.index);
            std::lock_guard<std::mutex> l(m_);
            const bool wanted = std::any_of(queue_.begin(), queue_.end(), [&](const JobPtr & j) { return may(c, *j); });
            return json { {"loaded", c.on_gpu.load()}, {"gpu", c.gpu}, {"busy", c.busy || wanted}, {"keeping", keeping}, {"kept_mib", kept >> 20} };
        };
        if (one || cards.size() == 1) return about(one ? *one : cards[0]);
        json all = json::array();
        for (const Card & c : cards) all.push_back(about(c));
        json r = all[0];
        r["cards"] = all;
        return r;
    }
    json describe(const JobPtr & j) {
        std::lock_guard<std::mutex> l(m_);
        json r = j->echo;
        r["gpu"] = j->gpu.empty() ? json() : json(j->gpu);
        r["priority"] = j->priority; r["queue_seconds"] = j->queued();
        if (!j->summon.empty()) r["summon_id"] = j->summon;
        r["id"] = j->id; r["status"] = j->status; r["created_at"] = j->created; r["updated_at"] = j->updated;
        if (j->started) r["started_at"] = j->started;
        if (!j->error.empty()) r["error"] = j->error;
        if (j->status == "completed") {
            const std::string base = "/v1/jobs/" + j->id;
            r["completed_at"] = j->completed;
            r["worker_wall_seconds"] = j->report.seconds;
            if (!j->picture.empty()) r["picture_url"] = base + "/picture";
            if (j->kind == Job::Kind::Matte || j->kind == Job::Kind::Draw) return r;
            r["output_bytes"] = j->glb[0].size();
            r["result_url"] = base + "/result";
            if (!j->png.empty()) r["cutout_url"] = base + "/cutout";
            r["lod_result_urls"] = json::array();
            for (size_t i = 1; i < j->glb.size(); i++) r["lod_result_urls"].push_back(base + "/lod/" + std::to_string(i));
            r["metadata"] = { {"generator", "flito.cpp"}, {"seconds", j->report.seconds}, {"faces", j->report.faces[0]}, {"steps", j->options.steps},
                              {"rigged", j->options.rig}, {"background_removed", j->report.matted}, {"gpu", j->gpu} };
            if (j->options.rig) r["metadata"]["joints"] = j->report.skeleton.joints.size(), r["metadata"]["skeleton"] = { {"names", j->report.humanoid ? "mixamo" : "plain"}, {"added", j->report.added} };
            if (!j->options.parts.empty()) r["metadata"]["parts"] = { {"wanted", j->report.anatomy.wanted}, {"found", j->report.anatomy.found}, {"rig_tries", j->report.rig_tries} };
            if (j->report.peak_gib > 0) r["metadata"]["peak_vram_gib"] = j->report.peak_gib;
            if (!j->report.not_animated.empty()) r["metadata"]["animations_skipped"] = j->report.not_animated;
            if (!j->report.clips.empty()) r["metadata"]["clips"] = clips_json(*j);
            if (!j->manifest.is_null()) r["metadata"]["game_asset"] = j->manifest;
            if (j->glb.size() > 1) r["metadata"]["lod_faces"] = std::vector<int>(j->report.faces.begin() + 1, j->report.faces.end());
        }
        return r;
    }
    json health() {
        std::lock_guard<std::mutex> l(m_);
        json gpus = json::array();
        bool busy = false, on_gpu = false;
        size_t waiting = 0; // taken by a card, but for the room
        for (const Card & c : cards) gpus.push_back(c.gpu), busy |= c.busy, on_gpu |= c.on_gpu;
        for (const JobPtr & j : queue_) waiting += j->status == "waiting_for_gpu";
        return { {"status", "ok"}, {"gpu_uuid", cards[0].gpu}, {"gpus", gpus}, {"queue_depth", queue_.size() - waiting}, {"busy", busy || waiting},
                 {"loaded", in_ram_}, {"on_gpu", on_gpu}, {"runtime", { {"engine", "flito.cpp"}, {"model", model}, {"steps", steps}, {"matting", matte_names()}, {"rig", !rig.empty()}, {"animations", !motion.empty()}, {"draw", !draw.empty()} }} };
    }
    json metrics() {
        std::lock_guard<std::mutex> l(m_);
        return { {"accepted", accepted_}, {"completed", completed_}, {"failed", failed_}, {"worker_wall_seconds_total", wall_}, {"queue_depth", queue_.size()} };
    }

private:
    void drop(std::deque<JobPtr>::iterator i, const char * why) { // with m_ held
        const JobPtr j = *i;
        queue_.erase(i);
        j->image.clear(); j->image.shrink_to_fit();
        j->given = {};
        j->status = "failed"; j->error = why;
        j->updated = j->completed = unix_time();
        failed_++;
        printf("  job %s: dropped, %s; %s\n", j->id.c_str(), why, about(*j).c_str());
        changed_.notify_all();
    }
    static std::string about(const Job & j) {
        char s[64];
        snprintf(s, sizeof s, "queued %.2f s, priority %d", j.queued(), j.priority);
        return s + (j.summon.empty() ? "" : ", summon " + j.summon);
    }
    void set(const JobPtr & j, const char * status) {
        std::lock_guard<std::mutex> l(m_);
        j->status = status;
        j->updated = unix_time();
        changed_.notify_all();
    }
    std::vector<Weights *> all() {
        std::vector<Weights *> v;
        for (Weights * w : { file_.get(), rig_file_.get(), motion_file_.get(), draw_file_.get() }) if (w) v.push_back(w);
        for (auto & m : matte_files_) v.push_back(m.second.get());
        return v;
    }
    // Reads the file and page-locks it, where that is still to do. The cards share both.
    const Weights * use(std::unique_ptr<Weights> & w, const std::string & path, bool pin = true) {
        std::lock_guard<std::mutex> f(files_);
        if (!w) {
            const auto t = Clock::now();
            auto read = std::make_unique<Weights>(path);
            // If one card adds up in halves, the others take its order of the weights too
            if (path == model) read->arrange(std::none_of(cards.begin(), cards.end(), [](const Card & c) { return gpu_likes_half_sums(c.index); }));
            w = std::move(read);
            printf("%s read in %.1f s\n", path.c_str(), std::chrono::duration<double>(Clock::now() - t).count());
        }
        if (pin && !w->pinned()) w->pin();
        std::lock_guard<std::mutex> l(m_);
        in_ram_ = true;
        return w.get();
    }
    std::unique_ptr<Weights> & matte_file(const std::string & name) { std::lock_guard<std::mutex> f(files_); return matte_files_[name]; }
    const Weights * use_matte(const std::string & name, bool pin = true) {
        for (auto & m : mattes) if (m.first == name) return use(matte_file(name), m.second, pin);
        return nullptr;
    }
    void enter(Card & c) { CUDA_CHECK(cudaSetDevice(c.index)); c.on_gpu = true; } // makes the CUDA context if there is none
    void read_all(bool pin) {
        use(file_, model, pin);
        for (auto & m : mattes) use_matte(m.first, pin);
        if (!rig.empty()) use(rig_file_, rig, pin);
        if (!motion.empty()) use(motion_file_, motion, pin);
        if (!draw.empty()) use(draw_file_, draw, pin);
    }
    void load_all() { // while no card works, as the next two
        bool pinned = false;
        for (Card & c : cards) {
            if (cards.size() > 1 && !room(c)) { printf("GPU %s: no room to load anything now\n", c.gpu.c_str()); continue; }
            if (pinned && c.keeping == keep::NONE) continue;
            enter(c);
            read_all(true);
            pinned = true;
            if (draw_file_) keep::load(*draw_file_); // the stages that stay longest first
            for (Weights * w : all()) keep::load(*w);
        }
        if (!pinned) read_all(false);
    }
    bool pins(const Card & c) { // some of the weights are page-locked by way of this card, for all cards
        std::lock_guard<std::mutex> f(files_);
        for (Weights * w : all()) if (w->pinned_by() == c.index) return true;
        return false;
    }
    void release_gpu(Card & c) { // the CUDA context too. If it pins(), no other card may be working
        keep::release(c.index, keep::NONE);
        if (!c.on_gpu) return;
        CUDA_CHECK(cudaSetDevice(c.index));
        {
            std::lock_guard<std::mutex> f(files_);
            for (Weights * w : all()) if (w->pinned_by() == c.index) w->unpin();
        }
        CUDA_CHECK(cudaDeviceReset());
        printf(cards.size() > 1 ? "GPU released: %s\n" : "GPU released\n", c.gpu.c_str());
        c.on_gpu = false;
    }
    void release_ram() {
        for (Card & c : cards) release_gpu(c);
        if (!in_ram_) return;
        for (Card & c : cards) c.drawer.reset();
        {
            std::lock_guard<std::mutex> f(files_);
            file_.reset(); matte_files_.clear(); rig_file_.reset(); motion_file_.reset(); draw_file_.reset();
        }
        printf("weights released\n");
        std::lock_guard<std::mutex> l(m_);
        in_ram_ = false;
    }
    // Enough VRAM for a job? What is ours already counts, where NVML can tell
    bool room(const Card & c) const {
        try {
            const double ours = c.on_gpu ? c.meter.now_gib() : 0;
            if (c.on_gpu && (cards.size() == 1 || ours == 0)) return true;
            return c.meter.free_gib() + ours >= c.min_free_gib;
        } catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return false; }
    }
    static bool may(const Card & c, const Job & j) { return j.gpu.empty() || j.gpu == c.gpu; }
    // The job that this card should begin now, off the queue: the oldest of the most urgent it may do. Null if there is none, if a
    // faster card is about to take it, or if there is no room; when no card has had any for too long, the job fails. With m_ held
    JobPtr take(Card & c) {
        if (alone_ || asked_ > done_) return nullptr;
        auto first = queue_.end();
        for (auto i = queue_.begin(); i != queue_.end(); ++i) if (may(c, **i) && (first == queue_.end() || (*i)->priority > (*first)->priority)) first = i;
        const JobPtr j = first == queue_.end() ? nullptr : *first;
        if (c.waiting && c.waiting != j) {
            if (c.waiting->status == "waiting_for_gpu") c.waiting->status = "queued"; // something more urgent came
            c.waiting = nullptr;
        }
        if (!j) return nullptr;
        if (!room(c)) {
            const auto now = Clock::now();
            if (!c.waiting) c.waiting = j, c.since = now;
            bool all = true, late = true;
            for (const Card & o : cards) if (may(o, *j)) all &= o.waiting == j, late &= o.waiting == j && now - o.since > std::chrono::seconds(wait_for_gpu);
            if (late) {
                for (Card & o : cards) if (o.waiting == j) o.waiting = nullptr;
                drop(first, ("gpu_busy_timeout: less than " + std::to_string(c.min_free_gib) + " GiB of VRAM free").c_str());
            } else if (const char * status = all ? "waiting_for_gpu" : "queued"; j->status != status) j->status = status, j->updated = unix_time();
            return nullptr;
        }
        c.waiting = nullptr;
        for (const Card & o : cards) if (o.idle && o.speed > c.speed && may(o, *j) && room(o)) return nullptr;
        queue_.erase(first);
        c.busy = true;
        j->started = unix_time();
        j->gpu = c.gpu;
        if (cards.size() > 1) wake_.notify_all(); // the next job may be for a card that left this one
        return j;
    }
    bool others_idle(const Card & c) const { return !alone_ && std::all_of(cards.begin(), cards.end(), [&](const Card & o) { return &o == &c || o.idle; }); }
    template <class F> void alone(const Card & c, F run) { // if no other card works, and keeps them from it
        { std::lock_guard<std::mutex> l(m_); if (!others_idle(c)) return; alone_ = true; }
        auto end = [&] { std::lock_guard<std::mutex> l(m_); alone_ = false; wake_.notify_all(); };
        try { run(); } catch (...) { end(); throw; }
        end();
    }
    void run(Card & c, const JobPtr & j) {
        set(j, "running");
        enter(c);
        keep::make_room(c.index);
        VramMeter & meter = c.meter;
        const bool moving = !j->options.animations.empty();
        PipelineReport r;
        json manifest;
        std::vector<uint8_t> png, picture;
        std::vector<std::vector<uint8_t>> glb;
        Image drawn;
        double drawing_seconds = 0;
        if (!j->prompt.empty()) {
            const Weights * w = use(draw_file_, draw);
            if (!c.drawer) c.drawer = std::make_unique<Drawer>(*w);
            const auto t = Clock::now();
            drawn = c.drawer->draw(meter, j->prompt, j->drawing);
            drawing_seconds = std::chrono::duration<double>(Clock::now() - t).count();
            picture = encode_png(drawn, 3);
        }
        if (j->kind == Job::Kind::Draw) {
        } else if (j->kind == Job::Kind::Model) {
            move_model({ nullptr, nullptr, j->options.rig ? use(rig_file_, rig) : nullptr, moving ? use(motion_file_, motion) : nullptr }, meter, j->given, j->front, j->options, &r);
            std::vector<std::string> made;
            for (const ClipReport & clip : r.clips) made.push_back(clip.name);
            glb.push_back(glb_bytes(j->clips_only ? clips_only(j->given, made) : j->given));
        } else {
            Image image = j->prompt.empty() ? decode_image(j->image.data(), j->image.size()) : std::move(drawn);
            const bool cut = j->kind == Job::Kind::Matte || j->options.cut_again || is_opaque(image);
            const Weights * matte = cut && !j->options.drawing ? use_matte(j->matting) : nullptr;
            if (j->kind == Job::Kind::Matte) {
                const auto t = Clock::now();
                keep_gpu_pool();
                if (matte) cut_out(*matte, image, j->matte); else cut_drawing(image, j->matte);
                trim_gpu_pool();
                using Result = MatteOptions::Result;
                png = encode_png(image, j->matte.result == Result::Cutout ? 4 : j->matte.result == Result::Color ? 3 : 1);
                r.seconds = std::chrono::duration<double>(Clock::now() - t).count();
            } else {
                const Models used { use(file_, model), matte, j->options.rig ? use(rig_file_, rig) : nullptr, moving ? use(motion_file_, motion) : nullptr };
                std::vector<Gltf> made = image_to_model(used, meter, image, j->options, &r);
                if (j->game_asset) manifest = make_game_assets(made, j->options.rig ? &r.anatomy : nullptr, r.heading, r.grips);
                for (Gltf & g : made) glb.push_back(glb_bytes(g));
                if (r.matted) png = encode_png(r.cutout);
                r.cutout = {};
            }
        }
        r.seconds += drawing_seconds;
        printf("%s  job %s: %.2f s on %s; %s\n", r.text.c_str(), j->id.c_str(), r.seconds, c.gpu.c_str(), about(*j).c_str());
        std::lock_guard<std::mutex> l(m_);
        j->manifest = std::move(manifest);
        j->given = {};
        j->png = std::move(png);
        j->picture = std::move(picture);
        j->glb = std::move(glb);
        j->report = std::move(r);
    }
    void work(Card & c) {
        while (true) {
            JobPtr j;
            long ticket = 0;
            Want want = Want::Load;
            Clock::duration idle {}, all_idle {};
            {
                std::unique_lock<std::mutex> l(m_);
                c.idle = true;
                wake_.wait_for(l, std::chrono::milliseconds(queue_.empty() ? 1000 : 500), [&] { return stop_ || (j = take(c)) || (asked_ > done_ && others_idle(c)); });
                if (stop_) break;
                if (alone_) continue; // another worker sees to all cards
                c.idle = false;
                if (!j && asked_ > done_) {
                    if (!others_idle(c)) continue;
                    ticket = asked_; want = want_; alone_ = true;
                }
                idle = all_idle = Clock::now() - c.last;
                for (const Card & o : cards) all_idle = o.busy ? Clock::duration {} : std::min(all_idle, Clock::now() - o.last);
            }
            std::string error;
            try {
                if (ticket) { if (want == Want::Load) load_all(); else if (want == Want::FreeGpu) for (Card & o : cards) release_gpu(o); else release_ram(); }
                else if (j) run(c, j);
                else if (ram_idle > 0 && all_idle > std::chrono::seconds(ram_idle)) alone(c, [&] { release_ram(); });
                else if (c.gpu_idle > 0 && idle > std::chrono::seconds(c.gpu_idle)) { if (pins(c)) alone(c, [&] { release_gpu(c); }); else release_gpu(c); }
                else keep::make_room(c.index);
            } catch (const std::exception & e) {
                fprintf(stderr, "error: %s\n", e.what());
                error = e.what();
            }
            finish(c, ticket, j, error);
        }
    }
    void finish(Card & c, long ticket, const JobPtr & j, const std::string & error) {
        std::lock_guard<std::mutex> l(m_);
        if (ticket) {
            done_ = ticket; control_error_ = error; alone_ = false;
            for (Card & o : cards) o.last = Clock::now();
            wake_.notify_all();
        }
        if (j) {
            c.busy = false;
            c.last = Clock::now();
            j->image.clear(); j->image.shrink_to_fit();
            j->error = error;
            j->status = error.empty() ? "completed" : "failed";
            j->updated = j->completed = unix_time();
            (error.empty() ? completed_ : failed_)++;
            if (error.empty()) wall_ += j->report.seconds;
        }
        changed_.notify_all();
    }

    std::mutex files_; // for the weights, not held while they are used; before m_
    std::map<std::string, std::unique_ptr<Weights>> matte_files_;
    std::unique_ptr<Weights> file_, rig_file_, motion_file_, draw_file_;
    std::mutex m_;
    std::condition_variable wake_, changed_;
    std::deque<JobPtr> queue_;
    std::map<std::string, JobPtr> jobs_;
    std::deque<std::string> order_;
    std::string control_error_;
    long asked_ = 0, done_ = 0, accepted_ = 0, completed_ = 0, failed_ = 0;
    double wall_ = 0;
    bool stop_ = false, in_ram_ = false;
    bool alone_ = false; // one worker sees to all cards, no job may begin
    Want want_ = Want::Load;
};

template <class T> T field(const json & r, const char * name, T otherwise) {
    const auto i = r.find(name);
    if (i == r.end() || i->is_null()) return otherwise;
    try { return i->get<T>(); } catch (const json::exception &) { throw BadRequest(std::string(name) + " has the wrong type"); }
}
int within(int v, int lo, int hi, const char * name) {
    if (v < lo || v > hi) throw BadRequest(std::string(name) + " must be " + std::to_string(lo) + " to " + std::to_string(hi));
    return v;
}

// X-Priority, or 50 if it is not a whole number from 0 to 100
int priority_of(const httplib::Request & q) {
    const std::string v = q.get_header_value("X-Priority");
    if (v.empty() || v.size() > 3 || v.find_first_not_of("0123456789") != std::string::npos) return 50;
    const int n = std::stoi(v);
    return n <= 100 ? n : 50;
}
// X-Summon-Id, as far as it is fit for a log
std::string summon_of(const httplib::Request & q) {
    std::string v = q.get_header_value("X-Summon-Id").substr(0, 64);
    v.erase(std::remove_if(v.begin(), v.end(), [](unsigned char c) { return !isalnum(c) && c != '-' && c != '_' && c != '.' && c != ':'; }), v.end());
    return v;
}

JobPtr parse(Service & s, const httplib::Request & q, Job::Kind kind) {
    auto j = std::make_shared<Job>();
    j->kind = kind;
    j->priority = priority_of(q);
    j->summon = summon_of(q);
    const char * name = kind == Job::Kind::Model ? "model" : "image";
    json r = json::object();
    if (q.get_header_value("Content-Type").rfind("application/json", 0) == 0) r = json::parse(q.body, nullptr, false);
    else if (q.is_multipart_form_data()) {
        if (q.form.has_file(name)) j->image = q.form.get_file(name).content;
        else if (q.form.has_field(name)) j->image = q.form.get_field(name);
        std::string text = q.form.has_field("request") ? q.form.get_field("request") : q.form.has_file("request") ? q.form.get_file("request").content : "";
        if (!text.empty()) r = json::parse(text, nullptr, false);
    } else j->image = q.body;
    if (!r.is_object()) throw BadRequest("`request` must be a JSON object");
    std::string prompt = field<std::string>(r, "prompt", ""), pose = field<std::string>(r, "pose", "any");
    if (kind == Job::Kind::Model || kind == Job::Kind::Matte || !j->image.empty()) prompt.clear();
    if (kind == Job::Kind::Draw && prompt.empty()) throw BadRequest("a prompt is required");
    if (j->image.empty() && prompt.empty()) throw BadRequest(std::string("empty_") + name);
    if (!prompt.empty()) {
        if (s.draw.empty()) throw BadRequest("this server was started without --draw");
        if (prompt.size() > 4000) throw BadRequest("the prompt is longer than 4000 bytes");
        if (!is_pose(pose)) throw BadRequest("pose must be any, person, animal, limbless, object, vehicle, building, or none");
        j->prompt = posed_prompt(prompt, pose);
        j->drawing.seed = field<uint64_t>(r, "picture_seed", field<uint64_t>(r, "seed", j->drawing.seed));
    }
    j->gpu = field<std::string>(r, "gpu", s.cards.size() == 1 ? s.cards[0].gpu : "");
    const std::string mode = field<std::string>(r, "texture_mode", "project_front");
    if (!(j->gpu.empty() && s.cards.size() > 1) && !s.card(j->gpu)) throw BadRequest("gpu must be " + s.gpus());
    if (mode != "generated" && mode != "project_front" && mode != "two_sided_mirror") throw BadRequest("texture_mode must be generated, project_front, or two_sided_mirror");
    PipelineOptions & o = j->options;
    o.seed = field<uint64_t>(r, "seed", o.seed);
    o.steps = within(field(r, "steps", s.steps), 1, 16, "steps");
    o.faces = within(field(r, "faces", o.faces), 500, 200000, "faces");
    o.fill = field(r, "fill", o.fill);
    o.textured = field(r, "texture", o.textured);
    o.texture.atlas = within(field(r, "atlas", o.texture.atlas), 256, 4096, "atlas");
    o.texture.normals = field(r, "normal_map", o.texture.normals);
    o.texture.photo = mode != "generated"; // the model makes a real back, so there is nothing to mirror
    j->matting = field<std::string>(r, "matting", "");
    o.cut_again = !j->matting.empty() || field(r, "remove_background", false) || !prompt.empty();
    if (j->matting.empty() && !s.mattes.empty()) j->matting = s.mattes[0].first;
    const auto names = s.matte_names();
    o.drawing = j->matting == "drawing";
    if (o.cut_again && s.mattes.empty() && !o.drawing && kind != Job::Kind::Draw) throw BadRequest("this server was started without --matte");
    if (!field<std::string>(r, "matting", "").empty() && std::find(names.begin(), names.end(), j->matting) == names.end()) throw BadRequest("this server has no matting model called " + j->matting);
    o.limbless = field(r, "limbless", !prompt.empty() && pose == "limbless");
    o.rig = field(r, "rig", false);
    o.rig_seed = field<uint64_t>(r, "rig_seed", o.seed);
    const std::string skeleton = field<std::string>(r, "skeleton", "mixamo");
    if (skeleton != "mixamo" && skeleton != "plain") throw BadRequest("skeleton must be mixamo or plain");
    o.humanoid = skeleton == "mixamo";
    o.motion.seed = o.seed;
    const json moves = field(r, "animations", json::object());
    if (!moves.is_object() || moves.size() > 16) throw BadRequest("animations must be an object of up to 16 prompts by name");
    for (const auto & [name, asked] : moves.items()) {
        const std::string text = asked.is_object() ? field<std::string>(asked, "prompt", "") : asked.is_string() ? asked.get<std::string>() : "",
                          ends = asked.is_object() ? field<std::string>(asked, "ends", "free") : "free";
        if (name.empty() || name.size() > 64 || text.empty() || text.size() > 300) throw BadRequest("animations: names of 1 to 64 and prompts of 1 to 300 characters");
        if (ends != "free" && ends != "rest" && ends != "loop") throw BadRequest("animations: ends must be free, rest or loop");
        o.animations.push_back({ name, text, ends == "rest" ? Ends::Rest : ends == "loop" ? Ends::Loop : Ends::Free });
        o.rig = true;
    }
    o.held = field(r, "held", false);
    if (o.held && !moves.empty()) throw BadRequest("something held is in one piece and has no animations");
    if (o.held) o.rig = false;
    o.hold_poses = kind == Job::Kind::Model && field(r, "hold_poses", false);
    j->clips_only = kind == Job::Kind::Model && field(r, "clips_only", false);
    const json parts = field(r, "parts", json::array());
    if (!parts.is_array() || parts.size() > 32) throw BadRequest("parts must be a list of up to 32");
    for (const json & p : parts) {
        if (!p.is_object()) throw BadRequest("parts: each is an object with name, motion and count");
        const Part part { field<std::string>(p, "name", ""), field<std::string>(p, "motion", "none"), field(p, "count", 1) };
        static const std::set<std::string> MOTIONS { "spin", "swing", "flap", "bob", "none" };
        if (part.name.empty() || part.name.size() > 160) throw BadRequest("parts: names have 1 to 160 bytes");
        if (!MOTIONS.count(part.motion)) throw BadRequest("parts: motion must be spin, swing, flap, bob or none");
        within(part.count, 0, 1000, "parts: count");
        o.parts.push_back(part);
    }
    const std::string facing = field<std::string>(r, "facing", prompt.empty() ? "" : pose == "vehicle" ? "right" : pose == "limbless" ? "left" : "");
    if (!facing.empty()) {
        static const std::map<std::string, float> WAYS { { "viewer", 0.0f }, { "right", (float) M_PI / 2 }, { "left", -(float) M_PI / 2 } };
        if (!WAYS.count(facing)) throw BadRequest("facing must be viewer, right or left");
        o.facing = WAYS.at(facing);
    }
    if (kind == Job::Kind::Matte) {
        if (j->matting.empty()) throw BadRequest("this server was started without --matte");
        MatteOptions & m = j->matte;
        m.invert = field(r, "invert", m.invert);
        m.refine = field(r, "refine", m.refine);
        m.sensitivity = field(r, "sensitivity", m.sensitivity);
        if (!(m.sensitivity >= 0 && m.sensitivity <= 1)) throw BadRequest("sensitivity must be 0 to 1");
        m.offset = within(field(r, "mask_offset", 0), -256, 256, "mask_offset");
        m.blur = within(field(r, "mask_blur", 0), 0, 256, "mask_blur");
        const std::string back = field<std::string>(r, "bg_mode", "alpha"), color = field<std::string>(r, "bg_color", "#000000");
        if (back != "alpha" && back != "color") throw BadRequest("bg_mode must be alpha or color");
        if (color.size() != 7 || color[0] != '#' || color.find_first_not_of("0123456789abcdefABCDEF", 1) != std::string::npos) throw BadRequest("bg_color must be #rrggbb");
        for (int c = 0; c < 3; c++) m.color[c] = (unsigned char) std::stoi(color.substr(1 + c * 2, 2), nullptr, 16);
        m.result = field(r, "mask_only", false) ? MatteOptions::Result::Mask : back == "color" ? MatteOptions::Result::Color : MatteOptions::Result::Cutout;
    }
    if (!j->image.empty() && kind != Job::Kind::Model) try { check_image(j->image.data(), j->image.size()); } catch (const std::exception & e) { throw BadRequest(e.what()); }
    if (kind == Job::Kind::Model) {
        const std::string front = field<std::string>(r, "front", "");
        try {
            j->given = read_glb(j->image.data(), j->image.size());
            j->front = front.empty() ? front_of(j->given) : front_named(front);
            o.rig = !has_skeleton(j->given);
            if (o.rig) surface(j->given, j->front); else if (moves.empty() && !o.hold_poses) throw BadRequest("the model already has a skeleton and no animations were asked for");
            else read_skeleton(j->given, j->front);
        } catch (const std::exception & e) { throw BadRequest(e.what()); }
        j->image.clear();
    }
    if (o.rig && s.rig.empty()) throw BadRequest("this server was started without --rig");
    if (!moves.empty() && s.motion.empty()) throw BadRequest("this server was started without --motion");
    const bool lods = field(r, "generate_lods", false);
    if (lods) o.lods = { o.faces / 2, o.faces / 4 };
    j->echo = { {"seed", o.seed}, {"steps", o.steps}, {"faces", o.faces}, {"atlas", o.texture.atlas}, {"texture_mode", mode},
                {"normal_map", o.texture.normals}, {"fill", o.fill}, {"texture", o.textured}, {"generate_lods", lods}, {"rig", o.rig}, {"rig_seed", o.rig_seed}, {"facing", facing}, {"parts", parts}, {"animations", moves}, {"matting", j->matting} };
    if (!prompt.empty()) { j->echo["prompt"] = prompt; j->echo["pose"] = pose; j->echo["picture_seed"] = j->drawing.seed; }
    return j;
}

// A card as --gpu names it: ID[,keep=text][,min-free=1.0][,spare=1.5][,gpu-idle=30]
struct CardOptions {
    std::string id;
    std::optional<keep::Stage> keeping;
    std::optional<double> min_free, spare;
    std::optional<int> gpu_idle;
};
CardOptions card_options(const std::string & text) {
    CardOptions o;
    std::stringstream in(text);
    std::getline(in, o.id, ',');
    if (o.id.empty()) throw std::runtime_error("--gpu needs a number or UUID from nvidia-smi -L");
    for (std::string part; std::getline(in, part, ',');) {
        const size_t e = part.find('=');
        const std::string name = part.substr(0, e), value = e == std::string::npos ? "" : part.substr(e + 1);
        if (value.empty()) throw std::runtime_error("--gpu: " + part + " needs a value");
        if (name == "keep") o.keeping = keep::parse(value);
        else if (name == "min-free") o.min_free = std::stod(value);
        else if (name == "spare") o.spare = std::stod(value);
        else if (name == "gpu-idle") o.gpu_idle = std::stoi(value);
        else throw std::runtime_error("--gpu knows keep, min-free, spare and gpu-idle, not " + name);
    }
    return o;
}

httplib::Server * g_http = nullptr;

} // namespace

int main(int argc, char ** argv) try {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    Service s;
    std::string host = "127.0.0.1", ui;
    int port = 8098;
    bool preload = false;
    std::vector<CardOptions> given;
    keep::Stage keeping = keep::NONE;
    double min_free = 1.0, spare = 1.5;
    std::optional<int> gpu_idle, ram_idle;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&] { if (++i >= argc) throw std::runtime_error(a + " needs a value"); return std::string(argv[i]); };
        if (a == "--model") s.model = next();
        else if (a == "--models") {
            const std::string dir = next() + "/";
            auto there = [&](const char * f) { return std::ifstream(dir + f) ? dir + f : std::string(); };
            s.model = there("flito-4step-f16.gguf"); s.rig = there("rig-f16.gguf"); s.motion = there("motion-f16.gguf"); s.draw = there("moss-2step-q4-text-q4.gguf");
            if (s.draw.empty()) s.draw = there("moss-2step-q4.gguf"); // until December 2026: a Q3 text encoder
            for (const char * f : { "ben3-f16.gguf", "rmbg-f16.gguf" }) if (const std::string m = there(f); !m.empty()) s.mattes.push_back({ matte_name(Weights(m)), m });
            if (s.rig.empty()) s.motion.clear();
            if (s.model.empty()) throw std::runtime_error("no flito-4step-f16.gguf in " + dir + ": tools/get_models.py fetches the models");
        }
        else if (a == "--matte") { const std::string f = next(); s.mattes.push_back({ matte_name(Weights(f)), f }); }
        else if (a == "--rig") s.rig = next();
        else if (a == "--motion") s.motion = next();
        else if (a == "--draw") s.draw = next();
        else if (a == "--host") host = next();
        else if (a == "--ui") ui = next();
        else if (a == "--port") port = std::stoi(next());
        else if (a == "--steps") s.steps = std::stoi(next());
        else if (a == "--gpu-idle") gpu_idle = std::stoi(next());
        else if (a == "--ram-idle") ram_idle = std::stoi(next());
        else if (a == "--min-free") min_free = std::stod(next());
        else if (a == "--wait-for-gpu") s.wait_for_gpu = std::stoi(next());
        else if (a == "--gpu") given.push_back(card_options(next()));
        else if (a == "--preload") preload = true;
        else if (a == "--keep") keeping = keep::parse(next());
        else if (a == "--spare") spare = std::stod(next());
        else throw std::runtime_error("unknown option " + a + "\nusage: flito-server --models DIR | --model X.gguf [--matte MATTE.gguf]... [--rig RIG.gguf] [--motion MOTION.gguf] [--draw MOSS.gguf]\n  [--host 127.0.0.1] [--port 8098] [--ui DIR] [--steps 4] [--preload]\n"
            "  [--gpu-idle 30] [--ram-idle 900] (seconds, 0 = never, as with --keep) [--min-free 1.0] (GiB) [--wait-for-gpu 60] (seconds)\n  [--keep none|text|draw|all] (weights that stay on the GPU between jobs) [--spare 1.5] (GiB they must leave free)\n"
            "  [--gpu UUID[,keep=text][,min-free=1.0][,spare=1.5][,gpu-idle=30]]... (several cards; the first one in CUDA_VISIBLE_DEVICES if left out)");
    }
    if (s.model.empty()) throw std::runtime_error("--model is required");
    for (const std::string & f : { s.model, s.rig, s.motion, s.draw }) if (!f.empty() && !std::ifstream(f)) throw std::runtime_error("cannot read " + f);
    if (!s.motion.empty() && s.rig.empty()) throw std::runtime_error("--motion needs --rig");
    if (given.size() > (size_t) keep::CARDS) throw std::runtime_error("too many cards");
    if (given.empty()) {
        const char * v = getenv("CUDA_VISIBLE_DEVICES");
        s.cards.emplace_back(0, v ? std::string(v).substr(0, std::string(v).find(',')) : "0");
    } else {
        std::string visible;
        for (const CardOptions & o : given) {
            const std::string id = VramMeter(o.id).uuid();
            if (s.card(id)) throw std::runtime_error("--gpu " + o.id + " is there twice");
            s.cards.emplace_back((int) s.cards.size(), id);
            visible += (visible.empty() ? "" : ",") + id;
        }
        setenv("CUDA_VISIBLE_DEVICES", visible.c_str(), 1); // in this order; read by the first CUDA call
    }
    bool keeps = false;
    for (size_t i = 0; i < s.cards.size(); i++) {
        Card & c = s.cards[i];
        const CardOptions o = given.empty() ? CardOptions {} : given[i];
        c.keeping = o.keeping.value_or(keeping);
        c.min_free_gib = o.min_free.value_or(min_free);
        c.spare_gib = o.spare.value_or(spare);
        const bool k = c.keeping != keep::NONE;
        c.gpu_idle = o.gpu_idle.value_or(gpu_idle.value_or(k ? 0 : c.gpu_idle));
        keeps |= k;
        if (s.cards.size() > 1) c.meter.label = c.gpu.substr(0, 8) + " ";
    }
    s.ram_idle = ram_idle.value_or(keeps ? 0 : s.ram_idle);

    httplib::Server http;
    http.set_payload_max_length(64 << 20);
    http.set_read_timeout(30);
    http.new_task_queue = [] { return new httplib::ThreadPool(96); }; // every client that waits for its job holds a thread
    auto send = [](httplib::Response & p, int status, const json & j) { p.status = status; p.set_content(j.dump(-1, ' ', false, json::error_handler_t::replace), "application/json"); };
    auto model = [](httplib::Response & p, const std::vector<uint8_t> & b, const std::string & name) {
        p.set_header("Content-Disposition", "attachment; filename=\"" + name + ".glb\"");
        p.set_content((const char *) b.data(), b.size(), "model/gltf-binary");
    };
    auto submit = [&](const httplib::Request & q, httplib::Response & p, Job::Kind kind = Job::Kind::Image, bool game_asset = false) -> JobPtr { // answers itself and returns null on failure
        try {
            const JobPtr asked = parse(s, q, kind);
            asked->game_asset = game_asset;
            if (game_asset) asked->options.as_pictured = true, asked->options.humanoid = false; // the contract has its own names and direction
            if (JobPtr j = s.submit(asked)) return j;
            send(p, 503, { {"error", "queue_full"} });
        } catch (const BadRequest & e) { send(p, 400, { {"error", e.what()} }); }
        return nullptr;
    };
    http.Get("/v1/health", [&](const httplib::Request &, httplib::Response & p) { send(p, 200, s.health()); });
    http.Get("/health",    [&](const httplib::Request &, httplib::Response & p) { send(p, 200, s.health()); });
    http.Get("/v1/metrics", [&](const httplib::Request &, httplib::Response & p) { send(p, 200, s.metrics()); });
    http.Post("/v1/image-to-rig", [&](const httplib::Request & q, httplib::Response & p) {
        const JobPtr j = submit(q, p, Job::Kind::Image, true);
        if (!j) return;
        const bool wait = q.get_param_value("wait") == "1";
        if (wait) s.wait(j, q);
        const json d = s.describe(j);
        send(p, !wait ? 202 : d["status"] == "completed" ? 200 : 500, d);
    });
    auto later = [&](const httplib::Request & q, httplib::Response & p, const JobPtr & j) { // answers with the job if the client won't wait for it
        if (q.get_param_value("wait") != "0") return false;
        send(p, 202, s.describe(j));
        return true;
    };
    http.Post("/v1/generate", [&](const httplib::Request & q, httplib::Response & p) {
        const JobPtr j = submit(q, p);
        if (!j || later(q, p, j)) return;
        s.wait(j, q);
        if (j->status == "completed") model(p, j->glb[0], j->id);
        else send(p, 500, s.describe(j));
    });
    http.Post("/v1/matte", [&](const httplib::Request & q, httplib::Response & p) {
        const JobPtr j = submit(q, p, Job::Kind::Matte);
        if (!j) return;
        s.wait(j, q);
        if (j->status != "completed") return send(p, 500, s.describe(j));
        p.set_header("X-Matting", j->matting);
        p.set_header("X-Seconds", std::to_string(j->report.seconds));
        p.set_header("X-Queue-Seconds", std::to_string(j->queued()));
        p.set_content((const char *) j->png.data(), j->png.size(), "image/png");
    });
    http.Post("/v1/draw", [&](const httplib::Request & q, httplib::Response & p) {
        const JobPtr j = submit(q, p, Job::Kind::Draw);
        if (!j || later(q, p, j)) return;
        s.wait(j, q);
        if (j->status != "completed") return send(p, 500, s.describe(j));
        p.set_header("X-Seconds", std::to_string(j->report.seconds));
        p.set_header("X-Queue-Seconds", std::to_string(j->queued()));
        p.set_content((const char *) j->picture.data(), j->picture.size(), "image/png");
    });
    http.Get(R"(/v1/jobs/([0-9a-f]{32})/picture)", [&](const httplib::Request & q, httplib::Response & p) {
        const JobPtr j = s.find(q.matches[1]);
        if (!j || !j->finished() || j->picture.empty()) return send(p, 404, { {"error", "no_picture"} });
        p.set_content((const char *) j->picture.data(), j->picture.size(), "image/png");
    });
    http.Get(R"(/v1/jobs/([0-9a-f]{32})/cutout)", [&](const httplib::Request & q, httplib::Response & p) {
        const JobPtr j = s.find(q.matches[1]);
        if (!j || !j->finished() || j->png.empty()) return send(p, 404, { {"error", "no_cutout"} });
        p.set_content((const char *) j->png.data(), j->png.size(), "image/png");
    });
    for (const bool animate : { false, true })
        http.Post(animate ? "/v1/animate" : "/v1/rig", [&, animate](const httplib::Request & q, httplib::Response & p) {
            const JobPtr j = submit(q, p, Job::Kind::Model, false);
            if (!j || later(q, p, j)) return;
            s.wait(j, q);
            if (j->status != "completed") return send(p, 500, s.describe(j));
            p.set_header("X-Queue-Seconds", std::to_string(j->queued()));
            p.set_header("X-Clips", clips_json(*j).dump(-1, ' ', true, json::error_handler_t::replace));
            model(p, j->glb[0], j->id);
        });
    http.Get(R"(/v1/jobs/([0-9a-f]{32})(?:/(result|lod/[12]))?)", [&](const httplib::Request & q, httplib::Response & p) {
        const JobPtr j = s.find(q.matches[1]);
        if (!j) return send(p, 404, { {"error", "job_not_found"} });
        const json d = s.describe(j);
        const std::string what = q.matches[2];
        if (what.empty()) return send(p, 200, d);
        if (d["status"] != "completed" || j->glb.empty()) return send(p, 409, { {"error", "result_not_ready"} });
        const size_t n = what == "result" ? 0 : what.back() - '0';
        if (n >= j->glb.size()) return send(p, 404, { {"error", "lod_not_available"} });
        model(p, j->glb[n], j->id + (n ? ".lod" + std::to_string(n) : ""));
    });
    for (const bool load : { true, false })
        http.Post(load ? "/v1/load" : "/v1/unload", [&, load](const httplib::Request &, httplib::Response & p) {
            const std::string e = s.control(load ? Service::Want::Load : Service::Want::FreeAll);
            if (e.empty()) send(p, 200, s.health()); else send(p, 500, { {"error", e} });
        });
    auto named = [&](const std::string & gpu) -> Card * { // null for ""
        Card * c = s.card(gpu);
        if (!c && !gpu.empty()) throw BadRequest("gpu must be " + s.gpus());
        return c;
    };
    http.Get("/v1/gpu/status", [&](const httplib::Request & q, httplib::Response & p) {
        try { send(p, 200, s.gpu_status(named(q.get_param_value("gpu")))); }
        catch (const BadRequest & e) { send(p, 400, { {"error", e.what()} }); }
    });
    http.Post("/v1/gpu/trim", [&](const httplib::Request & q, httplib::Response & p) {
        try {
            const json r = q.body.empty() ? json::object() : json::parse(q.body);
            const int seconds = field<int>(r, "seconds", 30);
            Card * const one = named(field<std::string>(r, "gpu", ""));
            const std::string to = r.contains("keep_mib") || r.contains("free_mib") ? "none" : field<std::string>(r, "keep", "none");
            if (to != "none" && to != "text" && to != "draw") throw BadRequest("keep must be none, text or draw");
            for (Card & c : s.cards) {
                if (one && one != &c) continue;
                if (r.contains("keep_mib")) keep::limit(c.index, (size_t) std::max(0, field<int>(r, "keep_mib", 0)) << 20, seconds);
                else if (r.contains("free_mib")) keep::make_room(c.index, field<double>(r, "free_mib", 0) / 1024, seconds);
                else keep::release(c.index, keep::parse(to), seconds);
            }
            send(p, 200, s.gpu_status(one));
        } catch (const BadRequest & e) { send(p, 400, { {"error", e.what()} }); }
        catch (const json::exception &) { send(p, 400, { {"error", "not a JSON object"} }); }
    });
    http.Post("/unload", [&](const httplib::Request &, httplib::Response & p) {
        const std::string e = s.control(Service::Want::FreeGpu);
        if (e.empty()) send(p, 200, s.gpu_status()); else send(p, 500, { {"error", e} });
    });
    http.set_error_handler([&](const httplib::Request &, httplib::Response & p) { if (p.body.empty()) send(p, p.status, { {"error", p.status == 404 ? "not_found" : "bad_request"} }); });

    if (!ui.empty() && !http.set_mount_point("/", ui)) throw std::runtime_error("no directory " + ui);
    g_http = &http;
    signal(SIGTERM, [](int) { g_http->stop(); });
    signal(SIGINT,  [](int) { g_http->stop(); });
    s.start();
    if (preload) { const std::string e = s.control(Service::Want::Load); if (!e.empty()) { s.stop(); throw std::runtime_error(e); } }
    printf("listening on %s:%d, GPU %s\n", host.c_str(), port, s.gpus().c_str());
    const bool ok = http.listen(host, port);
    s.stop();
    if (!ok) throw std::runtime_error("cannot listen on " + host + ":" + std::to_string(port));
    return 0;
} catch (const std::exception & e) { fprintf(stderr, "error: %s\n", e.what()); return 2; }
