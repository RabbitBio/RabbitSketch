/*
  Most of the functions defined in this file are included from Mash v2.2.
  Modified by Zekun Yin
 */

#ifndef __MINHASH_H__
#define __MINHASH_H__

#include <cstddef>
#include <cstdint>
#include <vector>
#include <queue>
#include <algorithm>

#include "hash.h"
#include <cmath>
#include<unordered_map>
#include "robin_hood.h"


class HashPriorityQueue
{
public:
	
	HashPriorityQueue(bool use64New) : use64(use64New) {}
	void clear();
	void pop() {use64 ? queue64.pop() : queue32.pop();}
	void push(hash_u hash) {use64 ? queue64.push(hash.hash64) : queue32.push(hash.hash32);}
	int size() const {return use64 ? queue64.size() : queue32.size();}
	hash_u top() const;
	
private:
    
	bool use64;
	std::priority_queue<hash32_t> queue32;
	std::priority_queue<hash64_t> queue64;
};

class HashList
{
public:
    
    HashList() {use64 = true;}
    HashList(bool use64new) {use64 = use64new;}
    
    hash_u at(int index) const;
    void clear();
    void resize(int size);
    void set32(int index, uint32_t value);
    void set64(int index, uint64_t value);
    void setUse64(bool use64New) {use64 = use64New;}
    int size() const {return use64 ? hashes64.size() : hashes32.size();}
    void sort();
    void push_back32(hash32_t hash) {hashes32.push_back(hash);}
    void push_back64(hash64_t hash) {hashes64.push_back(hash);}
    bool get64() const {return use64;}

    std::vector<hash32_t> hashes32;
    std::vector<hash64_t> hashes64;
    
private:
    
    bool use64;
};


class HashSet
{
public:

    HashSet(bool use64New) : use64(use64New) {}
    
    int size() const {return use64 ? hashes64.size() : hashes32.size();}
    //void clear() {use64 ? hashes64.clear() : hashes32.clear();}
    void clear() {
			use64 ? hashes64.clear() : hashes32.clear();
			use64 ? hashes64.reserve(0) : hashes32.reserve(0);
    }
    uint32_t count(hash_u hash) const;
    void erase(hash_u hash);
    void insert(hash_u hash, uint32_t count = 1);
    void toHashList(HashList & hashList) const;
    void toCounts(std::vector<uint32_t> & counts) const;
    
private:
    
    bool use64;
    robin_hood::unordered_map<hash32_t, uint32_t> hashes32;
    robin_hood::unordered_map<hash64_t, uint32_t> hashes64;
};

class MinHashHeap
{
public:

	MinHashHeap(bool use64New, uint64_t cardinalityMaximumNew, uint64_t multiplicityMinimumNew = 1, uint64_t memoryBoundBytes = 0);
	~MinHashHeap();
	void computeStats();
	void clear();
	double estimateMultiplicity() const;
	double estimateSetSize() const;
	void toCounts(std::vector<uint32_t> & counts) const;
    void toHashList(HashList & hashList) const;
	void tryInsert(hash_u hash);

private:

	bool use64;
	
	HashSet hashes;
	HashPriorityQueue hashesQueue;
	
	HashSet hashesPending;
	HashPriorityQueue hashesQueuePending;
	
	uint64_t cardinalityMaximum;
	uint64_t multiplicityMinimum;
	
	uint64_t multiplicitySum;
	
    uint64_t kmersTotal;
    uint64_t kmersUsed;
};

inline double MinHashHeap::estimateMultiplicity() const {return hashes.size() ? (double)multiplicitySum / hashes.size() : 0;}
inline double MinHashHeap::estimateSetSize() const {
    const uint64_t retained = static_cast<uint64_t>(hashes.size());
    if (retained == 0) return 0.0;
    if (retained < cardinalityMaximum)
        return static_cast<double>(retained);
    const double threshold = use64
        ? static_cast<double>(hashesQueue.top().hash64)
        : static_cast<double>(hashesQueue.top().hash32);
    if (!(threshold > 0.0))
        return static_cast<double>(retained);
    const double estimate = std::ldexp(1.0, use64 ? 64 : 32) *
        static_cast<double>(retained - 1) / threshold;
    return std::max(static_cast<double>(retained), estimate);
}
inline void MinHashHeap::toHashList(HashList & hashList) const {hashes.toHashList(hashList);}
inline void MinHashHeap::toCounts(std::vector<uint32_t> & counts) const {hashes.toCounts(counts);}


namespace Sketch{

class MinHash;
/**
 * Zero-copy, same-configuration batch of finalized legacy MinHash sketches.
 * Sources must remain alive and unchanged (including load/move operations).
 * Preparation validates metadata and finalization once; const queries are
 * thread-safe. The left sketch still supplies the native bottom-K capacity.
 * No pruning is introduced; empty/empty Jaccard is 1 and distance is capped at 1.
 */
class PreparedMinHashPairs {
public:
    explicit PreparedMinHashPairs(const std::vector<MinHash*>& sketches);
    size_t size() const noexcept { return views_.size(); }
    double jaccard(size_t left, size_t right) const;
    double distance(size_t left, size_t right) const;
private:
    struct View { const uint64_t* data; int size; };
    std::vector<View> views_;
    uint64_t sketch_size_ = 0;
    int kmer_size_ = 0;
};

void reverseComplement(const char * src, char * dest, int length);

} //namespace Sketch
#endif //__MINHASH_H__
