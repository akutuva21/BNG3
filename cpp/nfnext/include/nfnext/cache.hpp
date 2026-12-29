#pragma once

#include <string>

namespace nfnext {

struct ModelIR;

class ModelCache {
public:
    static void save(const ModelIR& model, const std::string& path);
    static ModelIR load(const std::string& path);
};

} // namespace nfnext
