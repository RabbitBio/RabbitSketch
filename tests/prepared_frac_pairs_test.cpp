#include "PreparedFracMinHashPairs.h"
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>

int main() {
    std::mt19937_64 rng(918271);
    std::vector<std::unique_ptr<Sketch::FracMinHash>> owned;
    std::vector<Sketch::FracMinHash*> pointers;
    for (int i=0;i<20;++i) {
        owned.emplace_back(new Sketch::FracMinHash(16,21,42));
        pointers.push_back(owned.back().get());
        for (int j=0;j<i*79;++j)
            pointers.back()->addHash(j%3 ? rng() : uint64_t(j)*17);
    }
    Sketch::PreparedFracMinHashPairs batch(pointers);
    for (size_t i=0;i<pointers.size();++i) for(size_t j=0;j<pointers.size();++j) {
        const double native_j=pointers[i]->jaccard(*pointers[j]), prepared_j=batch.jaccard(i,j);
        const double native_d=pointers[i]->distance(*pointers[j]), prepared_d=batch.distance(i,j);
        if (std::memcmp(&native_j,&prepared_j,sizeof(double)) ||
            std::memcmp(&native_d,&prepared_d,sizeof(double))) return 1;
    }
    Sketch::FracMinHash incompatible(32,21,42);
    bool rejected=false;
    try { Sketch::PreparedFracMinHashPairs invalid({pointers[0],&incompatible}); }
    catch (const std::invalid_argument&) { rejected=true; }
    if (!rejected) return 2;
    rejected=false;
    try { Sketch::PreparedFracMinHashPairs invalid({pointers[0],nullptr}); }
    catch (const std::invalid_argument&) { rejected=true; }
    if (!rejected) return 3;
    std::puts("Prepared FracMinHash pairs preserve native floating-point results");
}
