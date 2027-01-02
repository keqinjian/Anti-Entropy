#pragma once
#include "core/resources.hpp"
#include "model/container.hpp"

namespace ae {
struct Limits {
    unsigned cores = 4;
    uint64_t ram = 8192*MiB, pinned = 64*MiB, disk = 0;
    std::vector<int> gpus;
    std::vector<uint64_t> caps;
    uint64_t reserve = 512*MiB;
};

struct Model {
    std::vector<Container> parts;
    uint64_t bytes = 0;
    size_t count = 0;
    std::string_view scope = "selected_files";
    const Tensor& find(std::string_view name) const;
    const Container& owner(std::string_view name) const;
};
Model read_model(std::span<const std::filesystem::path> paths);
std::string quote(std::string_view s);
enum class HostView { inventory, selected, plan };
void print_host(const Host&, HostView, std::span<const std::string_view> features = {});
void print_plan(const Host&, const Limits&, const Model&, std::string_view tensor, unsigned rows);
void print_compat(const Model&);
uint64_t gpu_budget(const Device&, uint64_t cap, uint64_t reserve);
}
