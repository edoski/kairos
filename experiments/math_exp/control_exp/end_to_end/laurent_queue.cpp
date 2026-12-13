// Batched, deterministic empirical-scenario packing. Integer amounts are wei and gas.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using I = int64_t;
constexpr I transfer = 21000;
constexpr I impossible = std::numeric_limits<I>::max() / 2;

struct Tx {
    I sender, nonce, gas, tip, cap, arrived, expires, mined, available_block;
};
struct Block {
    I base, child_base, limit, used, public_capacity, floor, ratio_ppm;
};
struct Bid {
    I tip;
    int group, row;
    bool operator<(const Bid& other) const {
        if (tip != other.tip) return tip < other.tip;
        return row > other.row;
    }
};
struct Queue {
    std::vector<int> rows, head, end;
};

Queue make_queue(std::vector<int> rows, const Tx *tx,
                 const std::unordered_map<I,I>& floors) {
    std::sort(rows.begin(), rows.end(), [&](int a, int b) {
        if (tx[a].sender != tx[b].sender) return tx[a].sender < tx[b].sender;
        if (tx[a].nonce != tx[b].nonce) return tx[a].nonce < tx[b].nonce;
        return a < b;
    });
    Queue q;
    for (size_t i = 0; i < rows.size();) {
        size_t end = i + 1;
        while (end < rows.size() && tx[rows[end]].sender == tx[rows[i]].sender) ++end;
        auto found = floors.find(tx[rows[i]].sender);
        I next = found == floors.end() ? tx[rows[i]].nonce : found->second;
        size_t p = i;
        while (p < end && tx[rows[p]].nonce < next) ++p;
        int first = static_cast<int>(q.rows.size());
        while (p < end && tx[rows[p]].nonce == next) {
            do { q.rows.push_back(rows[p++]); } while (p < end && tx[rows[p]].nonce == next);
            ++next;
        }
        if (static_cast<int>(q.rows.size()) > first) {
            q.head.push_back(first);
            q.end.push_back(static_cast<int>(q.rows.size()));
        }
        i = end;
    }
    return q;
}

// A fresh transfer loses ties to incumbents. Until it would be selected, its
// presence leaves the competitor-only trace unchanged. Its threshold is the
// smallest accepted tip + 1 before residual gas drops below 21,000, or the
// builder floor if the block closes with space. Non-monotone nonce releases
// are therefore allowed. Min across the five blocks gives the exact threshold.
I scenario(const Queue& visible, const Queue& future, const Tx* tx,
           const Block* blocks, int h, int donor) {
    std::vector<int> heads[] = {visible.head, future.head};
    const Queue* queues[] = {&visible, &future};
    int split = static_cast<int>(visible.head.size());
    I base = blocks[h].child_base, best = impossible;
    for (int step=1; step<=5; ++step) {
        const auto& d = blocks[donor+step];
        I remaining = (I)((__int128)d.public_capacity * blocks[h].limit / d.limit);
        I min_tip = impossible;
        std::priority_queue<Bid> available;
        auto insert = [&](int side, int group) {
            auto& q = *queues[side];
            int i = heads[side][group], end = q.end[group];
            if (i == end) return;
            I nonce = tx[q.rows[i]].nonce;
            while (i < end && tx[q.rows[i]].nonce == nonce) {
                int row = q.rows[i++];
                const auto& t = tx[row];
                if (side && t.available_block > donor + step) continue;
                if (t.cap < base) continue;
                I tip = std::min(t.tip, t.cap-base);
                if (tip >= d.floor && t.gas <= remaining)
                    available.push({tip, group + (side ? split : 0), row});
            }
        };
        if (remaining >= transfer) {
            for (int side=0; side<2; ++side)
                for (int g=0; g<(int)heads[side].size(); ++g) insert(side,g);
            while (!available.empty() && remaining >= transfer) {
                auto bid = available.top();
                available.pop();
                int side = bid.group >= split, g = bid.group - (side ? split : 0);
                const auto& q = *queues[side];
                int& i = heads[side][g];
                const auto& t = tx[bid.row];
                if (i == q.end[g] || tx[q.rows[i]].nonce != t.nonce || t.gas > remaining) continue;
                min_tip = std::min(min_tip, bid.tip);
                I consumed = std::max(transfer, (I)((__int128)t.gas * d.ratio_ppm / 1000000));
                remaining -= consumed;
                do { ++i; } while (i < q.end[g] && tx[q.rows[i]].nonce == t.nonce);
                insert(side,g);
            }
            I needed = remaining >= transfer ? d.floor : std::max(d.floor, min_tip+1);
            best = std::min(best, needed);
        }
        if (best == 0) break;
        // EIP-1559 update at donor utilization, scaled to today's gas limit.
        I target = blocks[h].limit / 2;
        I used = (I)((__int128)d.used * blocks[h].limit / d.limit);
        I delta = (I)((__int128)base * std::abs(used-target) / target / 8);
        base += used > target ? std::max<I>(1,delta) : -delta;
    }
    return best;
}

extern "C" void lbf_day(const Tx* tx, int n, const Block* blocks, int count,
                        const int* origins, int n_origins, int donors, I* output) {
    std::vector<std::vector<int>> arrivals(count), mined(count), expired(count), broadcasts(count);
    for (int i=0; i<n; ++i) {
        auto& t = tx[i];
        if (t.arrived >= 0 && t.arrived < count) arrivals[t.arrived].push_back(i);
        if (t.available_block >= 0 && t.available_block < count) broadcasts[t.available_block].push_back(i);
        if (t.mined >= 0 && t.mined < count) mined[t.mined].push_back(i);
        if (t.expires >= 0 && t.expires < count) expired[t.expires].push_back(i);
    }
    std::unordered_set<int> pending;
    std::unordered_map<I,I> floors;
    std::vector<Queue> windows(donors+5);
    int task = 0;
    for (int h=0; h<count && task<n_origins; ++h) {
        for (auto i: mined[h]) {
            auto& t=tx[i];
            auto& f=floors[t.sender];
            f=std::max(f,t.nonce+1);
            pending.erase(i);
        }
        for (auto i: expired[h]) pending.erase(i);
        for (auto i: arrivals[h]) {
            auto f=floors.find(tx[i].sender);
            if (f==floors.end() || tx[i].nonce >= f->second) pending.insert(i);
        }
        // Cache donor h only for decisions after the whole window closes.
        if (h+5<count && h >= origins[0]-donors-4) {
            std::vector<int> rows;
            for (int k=1; k<=5; ++k)
                for (auto i: broadcasts[h+k])
                    if (tx[i].arrived > h) rows.push_back(i);
            windows[h % windows.size()] = make_queue(std::move(rows),tx,floors);
        }
        if (h != origins[task]) continue;
        auto visible = make_queue({pending.begin(),pending.end()},tx,floors);
        for (int j=0; j<donors; ++j) {
            int donor=h-5-j;
            output[task*donors+j]=scenario(visible,windows[donor % windows.size()],tx,blocks,h,donor);
        }
        ++task;
    }
}
