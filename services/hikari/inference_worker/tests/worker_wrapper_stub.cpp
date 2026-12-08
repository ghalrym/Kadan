#include <cstdlib>
#include <iostream>

int main(int argc, char** argv) {
    const auto env = [](const char* name) {
        const char* value = std::getenv(name);
        return value ? value : "";
    };
    std::cout << "BIN=" << (argc > 0 ? argv[0] : "") << '\n';
    std::cout << "ARGC=" << (argc > 0 ? argc - 1 : 0) << '\n';
    for (int i = 1; i < argc; ++i)
        std::cout << "ARG=" << argv[i] << '\n';
    std::cout << "OPENBLAS=" << env("OPENBLAS_NUM_THREADS") << '\n';
    std::cout << "OMP=" << env("OMP_NUM_THREADS") << '\n';
    std::cout << "LD=" << env("LD_LIBRARY_PATH") << '\n';
    std::cout << "DYLD=" << env("DYLD_LIBRARY_PATH") << '\n';
    return 0;
}
