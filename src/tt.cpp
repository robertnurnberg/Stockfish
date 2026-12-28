/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "tt.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <vector>

#include "bitboard.h"
#include "memory.h"
#include "misc.h"
#include "syzygy/tbprobe.h"
#include "thread.h"

namespace Stockfish {


// TTEntry struct is the 6 bytes transposition table entry, defined as:
//
// depth       8 bit
// generation  3 bit
// bound type  2 bit
// pv node     1 bit
// value       9 bit (quantized)
// evaluation  9 bit (quantized)
// move       16 bit
//
// The 16-bit keys are packed separately in Cluster::keys.
//
// We use `bool(depth8)` as the cheap internal occupancy check, corresponding
// to `depth == DEPTH_NONE` externally, so we offset the internal depth by DEPTH_NONE.
//
// Generation, bound, pv and the 9th bits of value and eval are packed in a single byte.

static constexpr u8 GENERATION_BITS = 3;
static constexpr u8 GENERATION_MASK = (1 << GENERATION_BITS) - 1;
static constexpr u8 BOUND_SHIFT     = GENERATION_BITS;
static constexpr u8 BOUND_MASK      = 0b11 << BOUND_SHIFT;
static constexpr u8 PV_SHIFT        = BOUND_SHIFT + 2;
static constexpr u8 PV_MASK         = 1 << PV_SHIFT;
static constexpr u8 VALUE_HI_SHIFT  = PV_SHIFT + 1;
static constexpr u8 EVAL_HI_SHIFT   = VALUE_HI_SHIFT + 1;

// Non-decisive scores are stored as multiples of QuantStep, in 9 bits. Three codes
// are reserved: VALUE_NONE and the two clamped decisive scores stay exact.
static constexpr int QuantShift = 4;
static constexpr int QuantStep  = 1 << QuantShift;
static constexpr int CodeNone   = -256;
static constexpr int CodeWin    = 255;
static constexpr int CodeLoss   = -CodeWin;
static constexpr int CodeMax    = CodeWin - 1;

static int quantize(Value v) {
    if (v == VALUE_NONE)
        return CodeNone;
    if (v >= VALUE_TT_WIN)
        return CodeWin;
    if (v <= VALUE_TT_LOSS)
        return CodeLoss;

    // Round to nearest, saturating if QuantShift is too small to cover v
    return std::clamp((v + QuantStep / 2) >> QuantShift, -CodeMax, CodeMax);
}

// The noise (in [0, QuantStep)) spreads the result uniformly over all values
// which quantize to the same code, so that a rewrite does not drift.
static Value dequantize(int code, int noise) {
    if (code == CodeNone)
        return VALUE_NONE;
    if (code == CodeWin)
        return VALUE_TT_WIN;
    if (code == CodeLoss)
        return VALUE_TT_LOSS;

    return std::clamp(code * QuantStep - QuantStep / 2 + noise, VALUE_TT_LOSS + 1,
                      VALUE_TT_WIN - 1);
}

// Sign extends a 9-bit code from its low 8 bits and its high bit
static int decode9(int low, int high) { return low - (high << 8); }

// Clamps a score into the non-decisive range
static void clamp_tt_value(Value& v, Bound& b) {
    if (v == VALUE_NONE)
        return;

    if (is_win(v))
        v = VALUE_TT_WIN, b = BOUND_LOWER;
    else if (is_loss(v))
        v = VALUE_TT_LOSS, b = BOUND_UPPER;
}

struct TTEntry {

    // Extract data from the TT entry. We have to convert TT internal bitfields
    // to external types.
    TTData read(u8 storedDepth, u64 entropy) const {
        const u8  flags  = genBound8;
        const u16 packed = valueEval16;

        // Deterministic pseudo-random bits, independent for value and eval
        const u64 noise      = entropy * 0x9E3779B97F4A7C15ULL;
        const int valueNoise = int(noise >> (64 - QuantShift));
        const int evalNoise  = int(noise >> (64 - 2 * QuantShift)) & (QuantStep - 1);

        return TTData{Move(move16),
                      dequantize(decode9(packed & 0xFF, (flags >> VALUE_HI_SHIFT) & 1), valueNoise),
                      dequantize(decode9(packed >> 8, (flags >> EVAL_HI_SHIFT) & 1), evalNoise),
                      Depth(DEPTH_NONE + storedDepth),
                      Bound((flags & BOUND_MASK) >> BOUND_SHIFT),
                      bool(flags & PV_MASK)};
    }

    // Check if the TT entry is occupied
    bool is_occupied() const { return bool(depth8); }

    // Return TT entry age
    u8 relative_age(const u8 curr_generation) const;

   private:
    friend class TranspositionTable;
    friend struct TTWriter;

    RelaxedAtomic<Move> move16;
    RelaxedAtomic<u16>  valueEval16;  // low 8 bits of value and eval codes
    RelaxedAtomic<u8>   depth8;
    RelaxedAtomic<u8>   genBound8;
};

static_assert(sizeof(TTEntry) == 6, "Suboptimal TTEntry size");

// A TranspositionTable is an array of Cluster, of size clusterCount. Each
// cluster consists of ClusterSize number of TTEntry. Each non-empty TTEntry
// contains information on exactly one position. The size of a Cluster should
// divide the size of a cache line for best performance, as the cacheline is
// prefetched when possible.

static constexpr int ClusterSize = 4;
static constexpr int KeyBits     = 16;
static constexpr u64 KeyMask     = (1ULL << KeyBits) - 1;

struct Cluster {
    // keys contains the low 16 bits of the Zobrist keys of the 4 TT entries in this cluster,
    // packed together into an u64
    RelaxedAtomic<u64> keys;
    TTEntry            entry[ClusterSize];
};

static_assert(sizeof(Cluster) == 32, "Suboptimal Cluster size");

// Populates the TTEntry and its key with a new node's data, possibly overwriting
// an old position. The update is non-atomic and can be racy. We convert external
// types to internal bitfields.
void TTWriter::write(
  Key k, Value v, bool pv, Bound b, Depth d, Move m, Value ev, u8 curr_generation) {

    const int shift   = KeyBits * index;
    const u64 keys    = cluster->keys;
    const u64 keyDiff = ((keys >> shift) ^ k) & KeyMask;
    auto&     entry   = cluster->entry[index];

    const bool exact = b == BOUND_EXACT;

    // Never store decisive scores
    clamp_tt_value(v, b);

    // Preserve the old ttmove if we don't have a new one
    if (m || keyDiff)
        entry.move16 = m;

    // Overwrite less valuable entries (cheapest checks first)
    if (exact || keyDiff || d - DEPTH_NONE + 2 * pv > entry.depth8 - 4
        || entry.relative_age(curr_generation))
    {
        assert(d > DEPTH_NONE);
        assert(d - DEPTH_NONE < 256);
        assert(curr_generation <= GENERATION_MASK);  // TT::new_search() plays nice

        const int vCode = quantize(v);
        const int eCode = quantize(ev);

        cluster->keys     = keys ^ (keyDiff << shift);
        entry.depth8      = u8(d - DEPTH_NONE);
        entry.genBound8   = u8(curr_generation | b << BOUND_SHIFT | u8(pv) << PV_SHIFT
                               | (vCode < 0) << VALUE_HI_SHIFT | (eCode < 0) << EVAL_HI_SHIFT);
        entry.valueEval16 = u16((vCode & 0xFF) | (eCode & 0xFF) << 8);
    }

    // Secondary aging. Important for elementary mate finding.
    // (*Scaler) Secondary aging on entries relevant to singular extensions
    // generally scales poorly and requires VVLTC verification.
    else if (entry.depth8 + DEPTH_NONE >= 5
             && Bound((entry.genBound8 & BOUND_MASK) >> BOUND_SHIFT) != BOUND_EXACT)
    {
        const int code = decode9(entry.valueEval16 & 0xFF, (entry.genBound8 >> VALUE_HI_SHIFT) & 1);

        if (code == CodeWin || code == CodeLoss)
            entry.depth8 = std::max(int(entry.depth8) - 1, 0);
    }
}

// Returns this entry's age. We count generations like clocks count hours,
// i.e. we require 0 - 1 == 7. Unsigned subtraction guarantees the required
// borrowing regardless of the upper bits.
u8 TTEntry::relative_age(const u8 curr_generation) const {
    return (curr_generation - genBound8) & GENERATION_MASK;
}


// TTWriter is but a very thin wrapper around the pointer
TTWriter::TTWriter(Cluster* cl, int idx) :
    cluster(cl),
    index(idx) {}

// Flag a TTEntry as useless (decrementing the stored depth by the given penalty)
void TTWriter::penalize(int penalty) {
    auto& entry = cluster->entry[index];
    // Guard against racy underflows, default to "unoccupied"
    entry.depth8 = std::max(int(entry.depth8) - penalty, 0);
}


// Sets the size of the transposition table, measured in megabytes.
// Transposition table consists of clusters and each cluster consists
// of ClusterSize number of TTEntry.
void TranspositionTable::resize(usize mbSize, ThreadPool& threads) {
    aligned_large_pages_free(table);

    clusterCount  = mbSize * 1024 * 1024 / sizeof(Cluster);
    usize ttBytes = clusterCount * sizeof(Cluster);

    // Request 1GB pages if we'd get at least eight per NUMA node, to avoid
    // memory oversubscription
    bool hugePageHint = ttBytes >= threads.numa_nodes() * HugePageSize * 8;

    table = static_cast<Cluster*>(aligned_large_pages_alloc_with_hint(ttBytes, hugePageHint));

    if (!table)
    {
        std::cerr << "Failed to allocate " << mbSize << "MB for transposition table." << std::endl;
        exit(EXIT_FAILURE);
    }

    clear(threads);
}

// Returns the size of the transposition table, measured in megabytes
usize TranspositionTable::size() {
    assert(clusterCount * sizeof(Cluster) % (1024 * 1024) == 0);
    return clusterCount * sizeof(Cluster) / (1024 * 1024);
}

// Initializes the entire transposition table to zero, in a multi-threaded way
void TranspositionTable::clear(ThreadPool& threads) {
    generation8             = 0;
    const usize threadCount = threads.num_threads();

    std::vector<usize> threadToNuma = threads.get_bound_thread_to_numa_node();

    std::vector<usize> order(threadCount);
    std::iota(order.begin(), order.end(), 0);

    // To promote good NUMA distribution (esp. with huge pages), we permute
    // threads so that all threads in a NUMA node clear a contiguous region.
    if (threadToNuma.size() == threadCount)
        std::stable_sort(order.begin(), order.end(), [&threadToNuma](usize t1, usize t2) {
            return threadToNuma.at(t1) < threadToNuma.at(t2);
        });

    for (usize i = 0; i < threadCount; ++i)
    {
        threads.run_on_thread(order[i], [this, i, threadCount]() {
            // Each thread will zero its part of the hash table
            const usize stride = clusterCount / threadCount;
            const usize start  = stride * i;
            const usize len    = i + 1 != threadCount ? stride : clusterCount - start;

            std::memset(static_cast<void*>(&table[start]), 0, len * sizeof(Cluster));
        });
    }

    for (usize i = 0; i < threadCount; ++i)
        threads.wait_on_thread(i);
}


// Returns an approximation of the hashtable occupation during a search.
// The hash is x permill full, as per UCI protocol. Only counts entries
// which are younger than maxAge.
int TranspositionTable::hashfull(int maxAge) const {
    int cnt = 0;
    for (int i = 0; i < 1000; ++i)
        for (int j = 0; j < ClusterSize; ++j)
            cnt += table[i].entry[j].is_occupied()
                && table[i].entry[j].relative_age(generation8) <= maxAge;

    return cnt / ClusterSize;
}


// Must be called at the beginning of each root search to track entry aging
void TranspositionTable::new_search() {
    ++generation8;
    // Don't overflow into the other bits of TTEntry::genBound8
    generation8 &= GENERATION_MASK;
}


// The current age, used when writing new data to the TT
u8 TranspositionTable::generation() const { return generation8; }


// Looks up the current position in the transposition table. Calling probe(key)
// returns true if the key is found (which may be a collision) and has non-null
// data. Otherwise, it returns false and a pointer to an empty or least valuable
// TTEntry to be replaced later. The value of an entry is its depth minus 8 times
// its relative age.
std::tuple<bool, TTData, TTWriter> TranspositionTable::probe(const Key key, u64 nodes) const {

    Cluster* const cluster = get_cluster(key);
    auto&          tte     = cluster->entry;
    const u64      key16   = key & KeyMask;  // Use the low 16 bits as key inside the cluster

    constexpr u64 KeyLsb  = 0x0001000100010001ULL;
    constexpr u64 KeyMsb  = KeyLsb << (KeyBits - 1);
    const u64     keys    = cluster->keys;
    const u64     keyXors = keys ^ (KeyLsb * key16);
    // This bit twiddling trick will produce a one in the last (=most significant) bit of
    // the first 16bit block matching key16. The bits before that first matching block will
    // be all zeros, but after the first matching block there could be garbage.
    const u64 matches = (keyXors - KeyLsb) & ~keyXors & KeyMsb;

    if (matches)
    {
        static_assert(KeyBits == 16, "Index computation below assumes KeyBits == 16");
        const int i = int(lsb(matches)) >> 4;
        // This gap is the main place for read races.
        // After `read()` completes, that copy is final, but may be self-inconsistent.
        if (const u8 depth = tte[i].depth8)
            return {true, tte[i].read(depth, key ^ nodes), TTWriter(cluster, i)};

        return {false, TTData{Move::none(), VALUE_NONE, VALUE_NONE, DEPTH_NONE, BOUND_NONE, false},
                TTWriter(cluster, i)};
    }

    // Find an entry to be replaced according to the replacement strategy
    int replace      = 0;
    int replaceValue = tte[0].depth8 - 8 * tte[0].relative_age(generation8);
    for (int i = 1; i < ClusterSize; ++i)
    {
        const int value = tte[i].depth8 - 8 * tte[i].relative_age(generation8);
        if (replaceValue > value)
        {
            replace      = i;
            replaceValue = value;
        }
    }

    return {false, TTData{Move::none(), VALUE_NONE, VALUE_NONE, DEPTH_NONE, BOUND_NONE, false},
            TTWriter(cluster, replace)};
}


// The hash function; its only external use is memory prefetching
Cluster* TranspositionTable::get_cluster(const Key key) const {
    return &table[mul_hi64(key, clusterCount)];
}

}  // namespace Stockfish
