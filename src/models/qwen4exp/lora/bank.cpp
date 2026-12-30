#include "bank.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <utility>

namespace basalt::models::qwen4exp::lora {

namespace {
bool routed_layer(int layer) {
    const auto& lay = kernels::cpu::expert_layout();
    if (!lay.native || lay.n_expert != RoutedTable::experts || layer < 0 ||
        (size_t) layer >= lay.fmt.size() || (size_t) layer >= lay.bytes.size() || lay.has_per_expert(layer)) return false;
    const auto& f = lay.fmt[(size_t) layer];
    if (f.n_embd != kA3b.embd || f.n_ff != kA3b.ff || f.n_ffk != f.n_ff ||
        f.gu_type != f.up_type || f.gu_type != f.d_type || lay.blob_bytes(layer) != f.bytes) return false;
    constexpr size_t elements = 3ull * kA3b.embd * kA3b.ff;
    return (f.gu_type == GGML_TYPE_NVFP4 && f.tail == kernels::cpu::kNvfp4Tail &&
            f.bytes == elements / 64 * 36 + kernels::cpu::kNvfp4Tail) ||
           (f.gu_type == GGML_TYPE_MXFP8 && f.tail == 0 && f.bytes == elements / 128 * 132);
}

std::shared_ptr<const RoutedTable> build_host_routed_table(const Adapter& adapter,
                                                           std::vector<std::vector<float>>& b_transposed_out) {
    auto table = std::make_shared<RoutedTable>();
    b_transposed_out.clear();
    bool any = false;
    for (const auto& p : adapter.projections) {
        if (p.target != Target::ExpertDown || p.layer < 0 || p.layer >= RoutedTable::layers || p.rank <= 0) {
            continue;
        }
        const std::size_t expect_b = static_cast<std::size_t>(RoutedTable::experts) *
                                     static_cast<std::size_t>(kA3b.embd) *
                                     static_cast<std::size_t>(p.rank);
        if (p.b.size() < expect_b || p.a.empty()) continue;
        b_transposed_out.emplace_back(expect_b);
        auto& bt = b_transposed_out.back();
        transpose_routed_b(p.b.data(), bt.data(), p.rank, RoutedTable::experts);
        table->slots[static_cast<size_t>(p.layer)] = RoutedSlot{p.a.data(), bt.data(), p.scale, p.rank};
        any = true;
    }
    return any ? std::shared_ptr<const RoutedTable>(std::move(table)) : nullptr;
}

std::shared_ptr<const ImmutableAdapterSnapshot> make_base_snapshot() {
    auto snap = std::make_shared<ImmutableAdapterSnapshot>();
    snap->adapter_id = 0;
    snap->adapter_name = "BASE";
    snap->generation_id = 0;
    snap->published_generation_id = 0;
    snap->is_base = true;
    return snap;
}
}  // namespace

void Bank::set_device_snapshot_factory(DeviceSnapshotFactory factory) {
    std::lock_guard<std::mutex> lk(mu_);
    device_factory_ = std::move(factory);
}

bool Bank::init(core::ModelGeometry& g, std::string& err, bool allow_routed, int ordinary_mib) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto reserve = ordinary_bytes(ordinary_mib);
    if (reserve > Device::max_bytes()) {
        err = "LoRA ordinary VRAM reserve exceeds the supported size";
        return false;
    }
    if (!device_.init(g, err, reserve)) return false;
    allow_routed_ = allow_routed;
    base_snapshot_ = make_base_snapshot();
    for (int s = 0; s < kL3MaxBatchSlots; ++s) {
        slot_pins_[static_cast<size_t>(s)] = SlotAdapterPin{s, 0, 0, 0, "BASE", "", "", "", base_snapshot_};
    }
    basalt::log::info("basalt lora", "L3 immutable snapshot bank ready: reserved %zu B of VRAM (including %zu B descriptors and workspace); "
                      "max snapshots=%zu, max slots=%d, host budget=%zu B",
                      device_.capacity_ + Device::overhead(), Device::overhead(), kAdapters, kL3MaxBatchSlots, kHostBytes);
    return true;
}

bool Bank::load(std::uint64_t generation, const std::string& dir, std::string& err) {
    if (generation == 0) {
        err = "LoRA generation 0 is reserved for BASE";
        return false;
    }
    std::uint64_t assigned_gen = 0;
    std::uint32_t assigned_id = 0;
    return load_named(generation, "gen_" + std::to_string(generation), dir, assigned_gen, assigned_id, err);
}

bool Bank::load_named(std::uint64_t requested_generation, const std::string& name, const std::string& dir,
                      std::uint64_t& out_generation, std::uint32_t& out_adapter_id, std::string& err) {
    if (name.empty() || name == "BASE") {
        err = "LoRA adapter name is reserved or empty";
        return false;
    }

    std::size_t current_host_bytes = 0;
    bool allow_routed = false;
    std::size_t device_cap = 0;
    DeviceSnapshotFactory factory_copy;
    std::string expected_base_sha;
    std::uint64_t generation = 0;
    std::uint32_t adapter_id = 0;
    bool new_name_assigned = false;

    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!base_snapshot_) base_snapshot_ = make_base_snapshot();
        const bool is_reload = live_name_to_gen_.count(name) != 0;
        if (!is_reload && live_snapshots_.size() >= kAdapters) {
            err = "LoRA registry is full (maximum " + std::to_string(kAdapters) + " live snapshots)";
            return false;
        }
        if (requested_generation != 0) {
            if (live_snapshots_.contains(requested_generation) || unloaded_gens_.contains(requested_generation) ||
                requested_generation < next_generation_id_) {
                err = "LoRA generation must be strictly monotonic and never reused";
                return false;
            }
            generation = requested_generation;
        } else {
            generation = next_generation_id_;
        }
        auto id_it = name_to_adapter_id_.find(name);
        if (id_it == name_to_adapter_id_.end()) {
            adapter_id = next_adapter_id_;
            new_name_assigned = true;
        } else {
            adapter_id = id_it->second;
        }
        current_host_bytes = host_bytes_;
        allow_routed = allow_routed_;
        device_cap = device_.capacity_;
        factory_copy = device_factory_;
        expected_base_sha = expected_base_sha256_;
    }
    if (expected_base_sha.empty()) {
        if (const char* env_sha = std::getenv("BASALT_BASE_SHA256"); env_sha && *env_sha) {
            expected_base_sha = env_sha;
        } else if (const char* env_exp = std::getenv("BASALT_EXPECTED_BASE_SHA256"); env_exp && *env_exp) {
            expected_base_sha = env_exp;
        }
    }

    // Perform PEFT parsing, provenance verification, and GPU snapshot materialization OUTSIDE mu_
    // so running batch slots never stall AND failed loads leave monotonic counters/state untouched!
    std::size_t ordinary = 0, routed = 0;
    auto snap = std::make_shared<ImmutableAdapterSnapshot>();
    snap->adapter_id = adapter_id;
    snap->adapter_name = name;
    snap->generation_id = generation;
    snap->is_base = false;

    try {
        bool known = false;
        const uint64_t room = platform::ram_budget(&known, false);
        if (known && room <= kImportSlack) {
            err = "LoRA import would cross the system RAM reserve";
            return false;
        }
        const auto host_room = current_host_bytes < kHostBytes ? (kHostBytes - current_host_bytes) : 0;
        const auto limit = std::min<uint64_t>(host_room, known ? room - kImportSlack : kHostBytes);
        if (!load_peft(dir, snap->adapter, err, (std::size_t) limit, expected_base_sha)) return false;
        ordinary = Device::bytes(snap->adapter);
        routed = Device::routed_bytes(snap->adapter);
        if (!factory_copy && ordinary > device_cap) {
            err = "LoRA ordinary factors need " + std::to_string(ordinary) + " bytes; reserved " +
                  std::to_string(device_cap) + " bytes";
            if (ordinary <= Device::max_bytes())
                err += "; restart with --lora-vram-mib " + std::to_string((ordinary + (1u << 20) - 1) >> 20) + " or more";
            else
                err += "; exceeds the maximum of " + std::to_string(Device::max_bytes()) + " bytes";
            return false;
        }
        if (ordinary + routed == 0 || ordinary + routed > limit) {
            err = "LoRA exceeds the total host factor budget";
            return false;
        }
        if (!factory_copy && routed > Device::kRoutedBytes) {
            err = "LoRA routed factors need " + std::to_string(routed) + " bytes; mapped host window holds " +
                  std::to_string(Device::kRoutedBytes);
            return false;
        }
        if (routed && !allow_routed) {
            err = "routed LoRA needs the expert pool; remove --no-pool";
            return false;
        }
        for (const auto& p : snap->adapter.projections) {
            if (p.target == Target::ExpertDown && !routed_layer(p.layer)) {
                err = "routed LoRA needs uniform native NVFP4 or MXFP8 experts on layer " + std::to_string(p.layer);
                return false;
            }
        }
        snap->published_generation_id = snap->adapter.published_generation_id;
        snap->content_sha256 = snap->adapter.content_sha256;
        snap->training_origin = snap->adapter.training_origin;
        snap->effective_gdn_channel_order = snap->adapter.effective_gdn_channel_order;
        snap->host_bytes = ordinary + routed;
        snap->has_ordinary = (ordinary != 0);
        snap->has_routed = (routed != 0);
        snap->host_routed = build_host_routed_table(snap->adapter, snap->host_routed_b_t);
        if (factory_copy) {
            if (!factory_copy(snap->adapter, snap->device_handle, err)) {
                return false;
            }
        }
    } catch (const std::exception& e) {
        err = std::string("cannot load LoRA: ") + e.what();
        return false;
    }

    // Atomically publish immutable snapshot into live directory.
    // On same-name hot-reload (Alpha_v1 -> Alpha_v2), superseded Alpha_v1 leaves live_snapshots_
    // while surviving cleanly via std::shared_ptr<const ImmutableAdapterSnapshot> inside any pinned SlotAdapterPin!
    std::shared_ptr<const ImmutableAdapterSnapshot> superseded;
    {
        std::lock_guard<std::mutex> lk(mu_);
        // Re-check monotonic generation under lock in case of concurrent loads.
        // Do NOT mutate next_generation_id_ or name_to_adapter_id_ until all fallible admission checks pass!
        if (requested_generation != 0) {
            if (live_snapshots_.contains(requested_generation) || unloaded_gens_.contains(requested_generation) ||
                requested_generation < next_generation_id_) {
                err = "LoRA generation must be strictly monotonic and never reused";
                return false;
            }
            generation = requested_generation;
        } else {
            generation = next_generation_id_;
        }
        if (routed && !factory_copy && !routed_count_) {
            bool known = false;
            const uint64_t available = platform::ram_budget(&known, true);
            if (known && available < Device::kRoutedBytes + core::pin_tracking_bytes(Device::kRoutedBytes)) {
                err = "insufficient pinnable RAM for the LoRA expert window above the system reserve";
                return false;
            }
            uint64_t allowance = 0;
            std::string why;
            if (core::host_pin_budget(allowance, why) && allowance < Device::kRoutedBytes) {
                err = "insufficient driver pin budget for the LoRA expert window: " + why;
                return false;
            }
            if (!device_.reserve_routed(err)) return false;
        }
        // All fallible checks passed: commit monotonic counters and publish atomically.
        if (requested_generation != 0) {
            next_generation_id_ = generation + 1;
        } else {
            ++next_generation_id_;
        }
        snap->generation_id = generation;
        auto id_it = name_to_adapter_id_.find(name);
        if (id_it == name_to_adapter_id_.end()) {
            adapter_id = next_adapter_id_++;
            name_to_adapter_id_[name] = adapter_id;
        } else {
            adapter_id = id_it->second;
        }
        snap->adapter_id = adapter_id;
        (void) new_name_assigned;
        auto prev_it = live_name_to_gen_.find(name);
        if (prev_it != live_name_to_gen_.end()) {
            const auto old_gen = prev_it->second;
            auto sit = live_snapshots_.find(old_gen);
            if (sit != live_snapshots_.end()) {
                host_bytes_ -= sit->second->host_bytes;
                if (sit->second->has_routed && routed_count_ > 0) --routed_count_;
                superseded = std::move(sit->second);
                live_snapshots_.erase(sit);
            }
        }
        live_name_to_gen_[name] = generation;
        live_snapshots_.emplace(generation, snap);
        host_bytes_ += snap->host_bytes;
        if (snap->has_routed) ++routed_count_;
    }

    out_generation = generation;
    out_adapter_id = adapter_id;
    basalt::log::info("basalt lora",
                      "published immutable snapshot name=%s adapter_id=%u bank_gen=%llu pub_gen=%llu "
                      "content_sha256=%.16s gdn_order=%s origin=%s: %zu B ordinary, %zu B routed; live_bytes=%zu B",
                      name.c_str(), adapter_id, (unsigned long long) generation,
                      (unsigned long long) snap->published_generation_id,
                      snap->content_sha256.c_str(),
                      snap->effective_gdn_channel_order.c_str(),
                      snap->training_origin.c_str(),
                      ordinary, routed, host_bytes_);
    return true;
}

bool Bank::unload(std::uint64_t generation, std::string& err) {
    return unload_with_policy(generation, core::LoraUnloadPolicy::DrainPinned, err);
}

bool Bank::unload_with_policy(std::uint64_t generation, core::LoraUnloadPolicy policy, std::string& err) {
    if (generation == 0) {
        err = "cannot unload BASE generation 0";
        return false;
    }
    std::shared_ptr<const ImmutableAdapterSnapshot> dropped;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = live_snapshots_.find(generation);
        if (it == live_snapshots_.end()) {
            err = unloaded_gens_.count(generation) ? "ERR adapter_unloaded" : "LoRA generation is not loaded";
            return false;
        }
        // In legacy single-arena solo mode (no H02 VRAM snapshot factory, e.g. lora_bank_test):
        // refuse unloading the actively bound generation or any generation after an incomplete bind.
        if (!device_factory_) {
            if (!selected_ && !device_.ready_) {
                err = "cannot unload LoRA after an incomplete device bind";
                return false;
            }
            if (selected_ && *selected_ == generation) {
                err = "cannot unload active LoRA generation while bound in legacy solo mode";
                return false;
            }
        }
        dropped = std::move(it->second);
        live_snapshots_.erase(it);
        auto nit = live_name_to_gen_.find(dropped->adapter_name);
        if (nit != live_name_to_gen_.end() && nit->second == generation) {
            live_name_to_gen_.erase(nit);
        }
        unloaded_gens_.insert(generation);
        host_bytes_ -= dropped->host_bytes;
        if (dropped->has_routed) {
            if (!device_factory_ && routed_count_ == 1) {
                std::string ignored;
                (void) device_.release_routed(ignored);
            }
            if (routed_count_ > 0) --routed_count_;
        }
        if (policy == core::LoraUnloadPolicy::AbortPinned) {
            // Mark revoked so any in-flight pinned slot fails closed with ERR adapter_unloaded on next step.
            dropped->mark_revoked();
        }
    }
    return true;
}

bool Bank::pin_slot(int slot_id, std::uint64_t generation, const std::string& npc_private_scope_id, std::string& err) {
    if (slot_id < 0 || slot_id >= kL3MaxBatchSlots) {
        err = "ERR invalid_slot_id";
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (!base_snapshot_) base_snapshot_ = make_base_snapshot();
    if (generation == 0) {
        slot_pins_[static_cast<size_t>(slot_id)] =
            SlotAdapterPin{slot_id, 0, 0, 0, "BASE", "", "", npc_private_scope_id, base_snapshot_};
        return true;
    }
    const auto it = live_snapshots_.find(generation);
    if (it == live_snapshots_.end() || !it->second || it->second->is_revoked()) {
        // Explicit fail-closed error: NEVER silently fall back to BASE!
        err = unloaded_gens_.count(generation) ? "ERR adapter_unloaded" : "ERR adapter_not_loaded";
        return false;
    }
    const auto& snap = it->second;
    slot_pins_[static_cast<size_t>(slot_id)] = SlotAdapterPin{
        slot_id,
        snap->adapter_id,
        snap->generation_id,
        snap->published_generation_id,
        snap->adapter_name,
        snap->content_sha256,
        snap->effective_gdn_channel_order,
        npc_private_scope_id,
        snap,
    };
    return true;
}

void Bank::unpin_slot(int slot_id) {
    if (slot_id < 0 || slot_id >= kL3MaxBatchSlots) return;
    std::shared_ptr<const ImmutableAdapterSnapshot> released;
    {
        std::lock_guard<std::mutex> lk(mu_);
        released = std::move(slot_pins_[static_cast<size_t>(slot_id)].snapshot);
        slot_pins_[static_cast<size_t>(slot_id)] =
            SlotAdapterPin{slot_id, 0, 0, 0, "BASE", "", "", "", base_snapshot_};
    }
}

bool Bank::set_slot_phase(int slot_id, const core::LoraPhaseConfig& cfg, std::string& err) {
    if (slot_id < 0 || slot_id >= kL3MaxBatchSlots) {
        err = "ERR invalid_slot_id";
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    slot_pins_[static_cast<size_t>(slot_id)].phase_cfg = cfg;
    return true;
}

void Bank::note_slot_close_think(int slot_id, int64_t close_pos) {
    if (slot_id < 0 || slot_id >= kL3MaxBatchSlots) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto& cfg = slot_pins_[static_cast<size_t>(slot_id)].phase_cfg;
    if (cfg.enabled && cfg.close_pos < 0 && close_pos >= cfg.n_prompt) {
        cfg.close_pos = close_pos;
    }
}

bool Bank::verify_slot_pin(int slot_id, std::string& err) const {
    if (slot_id < 0 || slot_id >= kL3MaxBatchSlots) {
        err = "ERR invalid_slot_id";
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    const auto& p = slot_pins_[static_cast<size_t>(slot_id)];
    if (!p.snapshot) {
        err = "ERR slot_not_pinned";
        return false;
    }
    if (p.snapshot->is_revoked()) {
        err = "ERR adapter_unloaded";
        return false;
    }
    return true;
}

SlotAdapterPin Bank::slot_pin(int slot_id) const {
    if (slot_id < 0 || slot_id >= kL3MaxBatchSlots) return {};
    std::lock_guard<std::mutex> lk(mu_);
    return slot_pins_[static_cast<size_t>(slot_id)];
}

std::shared_ptr<const ImmutableAdapterSnapshot> Bank::snapshot_for_slot(int slot_id) const {
    if (slot_id < 0 || slot_id >= kL3MaxBatchSlots) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    return slot_pins_[static_cast<size_t>(slot_id)].snapshot;
}

bool Bank::describe_generation(std::uint64_t generation, core::LoraGenerationInfo& out) const {
    auto snap = snapshot_by_generation(generation);
    if (!snap) return false;
    out.adapter_id = snap->adapter_id;
    out.bank_generation_id = snap->generation_id;
    out.published_generation_id = snap->published_generation_id;
    out.adapter_name = snap->adapter_name;
    out.content_sha256 = snap->content_sha256;
    out.training_origin = snap->training_origin;
    out.effective_gdn_channel_order = snap->effective_gdn_channel_order;
    out.has_ordinary = snap->has_ordinary;
    out.has_routed = snap->has_routed;
    return true;
}

std::shared_ptr<const RoutedTable> Bank::routed_table_for_generation(std::uint64_t generation) const {
    if (generation == 0) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = live_snapshots_.find(generation);
    if (it != live_snapshots_.end() && it->second && !it->second->is_revoked()) {
        return it->second->host_routed;
    }
    for (const auto& p : slot_pins_) {
        if (p.generation_id == generation && p.snapshot && !p.snapshot->is_revoked()) {
            return p.snapshot->host_routed;
        }
    }
    return nullptr;
}

std::shared_ptr<const ImmutableAdapterSnapshot> Bank::snapshot_by_generation(std::uint64_t generation) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (generation == 0) return base_snapshot_;
    auto it = live_snapshots_.find(generation);
    if (it != live_snapshots_.end()) return it->second;
    for (const auto& p : slot_pins_) {
        if (p.generation_id == generation && p.snapshot) return p.snapshot;
    }
    return nullptr;
}

bool Bank::select(std::uint64_t generation, std::string& err) {
    std::shared_ptr<const ImmutableAdapterSnapshot> target;
    std::optional<std::uint64_t> previous;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (generation != 0) {
            const auto it = live_snapshots_.find(generation);
            if (it == live_snapshots_.end() || !it->second || it->second->is_revoked()) {
                err = unloaded_gens_.count(generation) ? "ERR adapter_unloaded" : "LoRA generation is not loaded";
                return false;
            }
            target = it->second;
        }
        slot_pins_[0] = SlotAdapterPin{
            0,
            target ? target->adapter_id : 0u,
            generation,
            target ? target->published_generation_id : 0ull,
            target ? target->adapter_name : "BASE",
            target ? target->content_sha256 : std::string{},
            target ? target->effective_gdn_channel_order : std::string{},
            slot_pins_[0].npc_private_scope_id,
            target ? target : base_snapshot_,
        };
        if (device_factory_) {
            // H02 direct-VRAM 2D bank active: no global arena overwrite or cudaDeviceSynchronize()!
            selected_ = generation;
            return true;
        }
        if (selected_ && *selected_ == generation) return true;
        previous = selected_;
        selected_.reset();
    }

    device_.set_bound_generation(generation);
    const Adapter* adapter = target ? &target->adapter : nullptr;
    if (!device_.bind(adapter, err)) {
        std::lock_guard<std::mutex> lk(mu_);
        if (previous) {
            const Adapter* old = nullptr;
            if (*previous != 0) {
                auto oit = live_snapshots_.find(*previous);
                if (oit != live_snapshots_.end() && oit->second) old = &oit->second->adapter;
            }
            std::string rollback;
            device_.set_bound_generation(*previous);
            if (device_.ready_ || device_.bind(old, rollback)) selected_ = previous;
            else err += "; previous generation could not be restored: " + rollback;
        }
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    selected_ = generation;
    return true;
}

bool Bank::set_scale(float scale, std::string& err) {
    return device_.set_runtime_scale(scale, err);
}

}  // namespace basalt::models::qwen4exp::lora
