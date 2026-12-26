#include "nanoexchange/order_book.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>

using namespace nanoexchange;

void require(bool yes, const char* reason) {
    if (!yes) throw std::runtime_error(reason);
}

// Independent, intentionally O(n) reference implementation. Vector insertion
// order is the time-priority oracle; no map/list iterators are shared with SUT.
struct ReferenceBook {
    std::vector<Order> orders;

    std::vector<Trade> add(Order incoming) {
        std::vector<Trade> events;
        while (incoming.quantity > 0) {
            std::size_t best = orders.size();
            for (std::size_t i = 0; i < orders.size(); ++i) {
                const auto& candidate = orders[i];
                if (candidate.side == incoming.side) continue;
                if (incoming.side == Side::Buy && candidate.price > incoming.price) continue;
                if (incoming.side == Side::Sell && candidate.price < incoming.price) continue;
                if (best == orders.size() ||
                    (incoming.side == Side::Buy && candidate.price < orders[best].price) ||
                    (incoming.side == Side::Sell && candidate.price > orders[best].price)) best = i;
            }
            if (best == orders.size()) break;
            auto& resting = orders[best];
            auto quantity = std::min(incoming.quantity, resting.quantity);
            events.push_back(Trade{
                incoming.side == Side::Buy ? incoming.id : resting.id,
                incoming.side == Side::Sell ? incoming.id : resting.id,
                resting.price, quantity
            });
            incoming.quantity -= quantity;
            resting.quantity -= quantity;
            if (resting.quantity == 0) orders.erase(orders.begin() + static_cast<std::ptrdiff_t>(best));
        }
        if (incoming.quantity) orders.push_back(incoming);
        return events;
    }

    bool cancel(std::uint64_t id) {
        auto found = std::find_if(orders.begin(), orders.end(), [id](const Order& o) {return o.id == id;});
        if (found == orders.end()) return false;
        orders.erase(found);
        return true;
    }

    BookSnapshot snapshot() const {
        std::map<std::int64_t, std::uint64_t, std::greater<>> bids;
        std::map<std::int64_t, std::uint64_t> asks;
        for (const auto& o : orders) {
            if (o.side == Side::Buy) bids[o.price] += o.quantity;
            else asks[o.price] += o.quantity;
        }
        BookSnapshot out;
        for (const auto& [price, quantity] : bids) out.bids.push_back({price, quantity});
        for (const auto& [price, quantity] : asks) out.asks.push_back({price, quantity});
        return out;
    }
};

void compare(const OrderBook& indexed, const ReferenceBook& oracle) {
    require(indexed.check_invariants(), "invalid order locator");
    require(indexed.active_order_count() == oracle.orders.size(), "active count mismatch");
    const auto actual = indexed.snapshot(100);
    const auto expected = oracle.snapshot();
    require(actual.bids.size() == expected.bids.size(), "bid depth mismatch");
    require(actual.asks.size() == expected.asks.size(), "ask depth mismatch");
    for (std::size_t i = 0; i < actual.bids.size(); ++i)
        require(actual.bids[i].price == expected.bids[i].price &&
                actual.bids[i].quantity == expected.bids[i].quantity, "bid mismatch");
    for (std::size_t i = 0; i < actual.asks.size(); ++i)
        require(actual.asks[i].price == expected.asks[i].price &&
                actual.asks[i].quantity == expected.asks[i].quantity, "ask mismatch");
}

int main() {
    try {
        std::mt19937_64 rng(0xC0FFEE);
        OrderBook indexed;
        ReferenceBook reference;
        std::uint64_t next_id = 1;
        for (int step = 0; step < 4000; ++step) {
            if (step % 3 == 0 && !reference.orders.empty()) {
                const auto id = reference.orders[rng() % reference.orders.size()].id;
                require(indexed.cancel(id) == reference.cancel(id), "cancel result mismatch");
                require(!indexed.cancel(id), "duplicate cancellation");
            } else {
                Order incoming{
                    next_id++,
                    rng() % 2 == 0 ? Side::Buy : Side::Sell,
                    static_cast<std::int64_t>(90 + rng() % 20),
                    1 + rng() % 8
                };
                const auto actual = indexed.add(incoming);
                const auto expected = reference.add(incoming);
                require(actual.size() == expected.size(), "trade count mismatch");
                for (std::size_t i = 0; i < actual.size(); ++i) {
                    require(actual[i].buy_order_id == expected[i].buy_order_id &&
                            actual[i].sell_order_id == expected[i].sell_order_id &&
                            actual[i].quantity == expected[i].quantity &&
                            actual[i].price == expected[i].price, "trade order/priority mismatch");
                }
            }
            compare(indexed, reference);
        }
        std::cout << "4000 randomized operations matched independent reference book\n";
    } catch (const std::exception& e) {
        std::cerr << "Differential test failed: " << e.what() << '\n';
        return 1;
    }
}
