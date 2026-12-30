// Host-only tests for the solo command grammar, path boundary and generation lifetime.
#include "lora.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <vector>

namespace lora = basalt::program::serve::runtime_lora;
namespace fs = std::filesystem;

namespace {
struct Session {
    bool enabled = true, refuse = false;
    uint64_t loaded = 0, selected = 0;
    float scale = 1.0f;
    std::string loaded_path;

    bool supports_lora() const { return enabled; }
    bool load_lora(uint64_t id, const std::string& path, std::string& err) {
        if (refuse) { err = "bad\nconfig\r"; return false; }
        loaded_path = path;
        loaded = id;
        return true;
    }
    bool set_lora(uint64_t id, std::string&) {
        if (refuse || (id && id != loaded)) return false;
        selected = id;
        return true;
    }
    bool set_lora_scale(float s, std::string& err) {
        if (refuse) { err = "scale refused"; return false; }
        scale = s;
        return true;
    }
    bool unload_lora(uint64_t id, std::string&) {
        if (selected == id || loaded != id) return false;
        loaded = 0;
        return true;
    }
};

struct Cache {
    std::vector<uint64_t> requests, retired;
    int invalidations = 0;
    void select_cache_generation(uint64_t gen) { requests.push_back(gen); }
    void forget_cache_generation(uint64_t gen) { retired.push_back(gen); }
    void invalidate_lora_cache() { ++invalidations; }
};

struct Scratch {
    fs::path path;
    ~Scratch() { std::error_code ec; fs::remove_all(path, ec); }
};

#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL line %d: %s\n", __LINE__, #cond); return 1; } } while (0)
}  // namespace

int main() {
    uint64_t id = 0;
    for (const char* s : {"", "0", "00", "-1", "+1", "2x", "18446744073709551616"})
        CHECK(!lora::generation(s, id));
    CHECK(lora::generation("18446744073709551615", id) && id == UINT64_MAX);
    const auto temp = fs::temp_directory_path() /
        ("basalt lora " + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    CHECK(fs::create_directory(temp));
    Scratch scratch{temp};
    const auto parent = temp / u8"LoRA \u0416 \u65e5";
    const auto dir = parent / "task.v1";
    fs::create_directories(dir);
    std::string root = lora::utf8(parent), rel = "relative";
    CHECK(!lora::canonical_root(rel) && lora::canonical_root(root));
    Session session;
    Cache cache;
    uint64_t last = 0;
    const auto cmd = [&](const char* s) { return lora::change(s, root, last, session, cache); };
    const auto bind_request = [&](uint64_t gen) {
        std::string error;
        return lora::bind_request(session, cache, gen, error);
    };
    for (const char* s : {"LORA LOAD 1 task.v1", "LORA LOAD 1 ../task.v1", "LORA LOAD 1 a\\b", "LORA LOAD 1 /tmp",
                          "LORA LOAD 0 task.v1", "LORA LOAD 1 task.v1 extra", "LORA UNLOAD 1 task", "LORA ENABLE 1"})
        CHECK(cmd(s).starts_with("LORA ERR "));
    CHECK(session.loaded == 0 && last == 0);
    std::ofstream(dir / "adapter_config.json") << "{}";
    std::ofstream(temp / "outside") << "data";
    std::error_code ec;
    fs::create_symlink(temp / "outside", dir / "adapter_model.safetensors", ec);
    if (!ec) {
        CHECK(cmd("LORA LOAD 1 task.v1").starts_with("LORA ERR "));
        fs::remove(dir / "adapter_model.safetensors");
    }
    std::ofstream(dir / "adapter_model.safetensors") << "data";
    // Both native and generic spelling of the operator's root must find the same child.
    // On drive paths also vary the drive letter, but do not fold the adapter name.
    const auto generic = (parent / "." / "").generic_u8string();
    std::string alternate(generic.begin(), generic.end()), resolved;
    if (alternate.size() > 2 && alternate[1] == ':') {
        char& drive = alternate.front();
        if (drive >= 'A' && drive <= 'Z') drive = static_cast<char>(drive + ('a' - 'A'));
        else if (drive >= 'a' && drive <= 'z') drive = static_cast<char>(drive - ('a' - 'A'));
    }
    CHECK(lora::canonical_root(alternate));
    CHECK(lora::directory(alternate, "task.v1", resolved));
    CHECK(fs::equivalent(fs::path(std::u8string(resolved.begin(), resolved.end())), dir));
    fs::create_directory_symlink(dir, parent / "linked", ec);
    if (!ec) CHECK(cmd("LORA LOAD 1 linked").starts_with("LORA ERR "));
    session.enabled = false;
    CHECK(cmd("LORA LOAD 1 task.v1").starts_with("LORA ERR "));
    session.enabled = true;
    session.refuse = true;
    CHECK(cmd("LORA LOAD 1 task.v1") == "LORA ERR bad config ");
    CHECK(last == 0);
    session.refuse = false;
    CHECK(cmd("LORA LOAD 1 task.v1") == "LORA OK 1");
    CHECK(session.loaded_path == lora::utf8(fs::canonical(dir)) && last == 1);
    CHECK(cache.requests.empty() && cache.retired.empty());
    CHECK(bind_request(0) && bind_request(1) && bind_request(1));
    CHECK(!bind_request(2) && session.selected == 1);   // failed selection leaves the old prefix alone
    session.refuse = true;
    CHECK(cmd("LORA UNLOAD 1").starts_with("LORA ERR "));   // failed detach
    session.refuse = false;
    CHECK(cmd("LORA UNLOAD 2").starts_with("LORA ERR "));   // failed retirement after detach
    CHECK(cache.retired.empty() && (cache.requests == std::vector<uint64_t>{0, 1, 1}));
    CHECK(cmd("LORA UNLOAD 1") == "LORA OK 1");
    CHECK(!session.loaded && !session.selected);
    CHECK(cache.retired == std::vector<uint64_t>{1});
    CHECK(cmd("LORA LOAD 1 task.v1").starts_with("LORA ERR "));
    CHECK(cmd("LORA LOAD 2 task.v1") == "LORA OK 2");
    CHECK(!bind_request(1) && bind_request(2) && bind_request(0));
    CHECK((cache.requests == std::vector<uint64_t>{0, 1, 1, 2, 0}));
    CHECK(cmd("LORA UNLOAD 2") == "LORA OK 2");
    CHECK(cmd("LORA LOAD 18446744073709551615 task.v1") == "LORA OK 18446744073709551615");
    CHECK(bind_request(UINT64_MAX) && cache.requests.back() == UINT64_MAX);
    CHECK(cmd("LORA UNLOAD 18446744073709551615") == "LORA OK 18446744073709551615");
    CHECK((cache.retired == std::vector<uint64_t>{1, 2, UINT64_MAX}));
    CHECK(cmd("LORA LOAD 1 task.v1").starts_with("LORA ERR "));   // never wrap into a retired id
    CHECK(cmd("LORA SCALE 0") == "LORA OK SCALE 0" && session.scale == 0.0f && cache.invalidations == 1);
    CHECK(cmd("LORA SCALE 2.0") == "LORA OK SCALE 2" && session.scale == 2.0f && cache.invalidations == 2);
    CHECK(cmd("LORA SCALE -1") == "LORA OK SCALE -1" && session.scale == -1.0f && cache.invalidations == 3);
    CHECK(cmd("LORA SCALE 1.0") == "LORA OK SCALE 1" && session.scale == 1.0f && cache.invalidations == 4);
    for (const char* s : {"LORA SCALE", "LORA SCALE nan", "LORA SCALE inf", "LORA SCALE 1x", "LORA SCALE 1 2"})
        CHECK(cmd(s).starts_with("LORA ERR "));
    CHECK(cache.invalidations == 4);
    // C45-R2 (0006): Verify LoRA trace resolution & exec-stats gate logic (OFF by default; ON only when configured).
    {
        using basalt::core::LoraBatchTraceSink;
        using basalt::core::LoraTraceConfig;
        using basalt::core::lora_trace_configured;
        using basalt::core::resolve_lora_trace_config;

        const LoraTraceConfig off = resolve_lora_trace_config("", nullptr, nullptr);
        CHECK(!off.enabled && !off.mirror_stdout && off.path.empty() && std::string(off.source) == "off");
        CHECK(!lora_trace_configured("", nullptr, nullptr));
        CHECK(!lora_trace_configured("", "", ""));
        for (const char* v : {"0", "false", "FALSE", "no", "off"}) {
            CHECK(!lora_trace_configured("", nullptr, v));
        }

        const LoraTraceConfig cli = resolve_lora_trace_config("/tmp/cli.jsonl", "/tmp/env.jsonl", "1");
        CHECK(cli.enabled && !cli.mirror_stdout && cli.path == "/tmp/cli.jsonl" &&
              std::string(cli.source) == "--lora-trace-log");
        CHECK(lora_trace_configured("/tmp/cli.jsonl", nullptr, nullptr));

        const LoraTraceConfig env_file = resolve_lora_trace_config("", "/tmp/env.jsonl", "1");
        CHECK(env_file.enabled && !env_file.mirror_stdout && env_file.path == "/tmp/env.jsonl" &&
              std::string(env_file.source) == "BASALT_LORA_BATCH_TRACE_FILE");
        CHECK(lora_trace_configured("", "/tmp/env.jsonl", nullptr));

        for (const char* v : {"1", "true", "TRUE"}) {
            const LoraTraceConfig env_flag = resolve_lora_trace_config("", nullptr, v);
            CHECK(env_flag.enabled && env_flag.mirror_stdout && env_flag.path.empty() &&
                  std::string(env_flag.source) == "BASALT_LORA_BATCH_TRACE");
            CHECK(lora_trace_configured("", nullptr, v));
        }

        LoraBatchTraceSink sink;
        CHECK(!sink.enabled());
        CHECK(sink.open("", false) && !sink.enabled());
        CHECK(sink.open("", true) && sink.enabled());
    }
    std::printf("lora_protocol_test: ok\n");
    return 0;
}
