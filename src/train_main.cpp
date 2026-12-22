#include "data/DataLoader.h"
#include "nn/GPT.h"
#include "nn/Optimizer.h"
#include "nn/Trainer.h"
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

namespace {
std::filesystem::path resolveProjectPath(const std::string& path, const char* argv0) {
    std::filesystem::path given(path);
    std::error_code ec;
    if (given.is_absolute() || std::filesystem::exists(given, ec)) return given;

    auto searchFrom = [&](std::filesystem::path dir) -> std::filesystem::path {
        while (!dir.empty()) {
            const auto candidate = dir / given;
            if (std::filesystem::exists(candidate, ec)) return candidate;
            const auto parent = dir.parent_path();
            if (parent == dir) break;
            dir = parent;
        }
        return {};
    };

    if (auto found = searchFrom(std::filesystem::current_path(ec)); !found.empty()) return found;
    if (auto exe = std::filesystem::absolute(argv0, ec); !ec) {
        if (auto found = searchFrom(exe.parent_path()); !found.empty()) return found;
    }
    return given;
}

std::filesystem::path projectRoot(const char* argv0) {
    std::error_code ec;
    auto startsAtRoot = [&](std::filesystem::path dir) -> std::filesystem::path {
        while (!dir.empty()) {
            if (std::filesystem::exists(dir / "CMakeLists.txt", ec)) return dir;
            const auto parent = dir.parent_path();
            if (parent == dir) break;
            dir = parent;
        }
        return {};
    };
    if (auto root = startsAtRoot(std::filesystem::current_path(ec)); !root.empty()) return root;
    if (auto exe = std::filesystem::absolute(argv0, ec); !ec) {
        if (auto root = startsAtRoot(exe.parent_path()); !root.empty()) return root;
    }
    return std::filesystem::current_path(ec);
}
} // namespace

int main(int argc, char** argv) {
    std::string dataset = resolveProjectPath("data/raw/tiny_shakespeare.txt", argv[0]).string();
    std::size_t steps = 1000;
    if (argc > 1) dataset = resolveProjectPath(argv[1], argv[0]).string();
    if (argc > 2) steps = static_cast<std::size_t>(std::stoul(argv[2]));

    try {
        kaler::data::TextDataLoader loader(dataset, 4, 32);
        if (!loader.load()) return 1;
        const auto& tokenizer = loader.tokenizer();
        const auto& tokens = loader.tokens();

        kaler::nn::GPTConfig model_config(tokenizer.vocab_size(), 64, 32, 2, 1, 64);
        kaler::nn::GPT model(model_config);
        kaler::nn::Adam optimizer(0.001);
        for (auto* parameter : model.parameters()) optimizer.add_parameter(parameter);

        kaler::nn::TrainConfig train_config;
        train_config.steps = steps;
        train_config.sequence_length = 32;
        train_config.eval_interval = 100;
        train_config.eval_batches = 10;
        train_config.checkpoint_path = (projectRoot(argv[0]) / "checkpoints" / "aphrodite_best.bin").string();
        kaler::nn::Trainer trainer(model, optimizer, tokenizer, tokens, train_config);
        trainer.train();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Training failed: " << e.what() << '\n';
        return 1;
    }
}
