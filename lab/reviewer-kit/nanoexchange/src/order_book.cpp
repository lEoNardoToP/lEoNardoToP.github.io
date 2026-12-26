#include "nanoexchange/order_book.hpp"

#include <algorithm>
#include <iterator>
#include <unordered_set>
#include <stdexcept>
#include <limits>
#include <utility>

namespace nanoexchange {

OrderBook::OrderBook(const OrderBook& other) {
    *this = from_orders(other.resting_orders());
}

OrderBook& OrderBook::operator=(const OrderBook& other) {
    if (this != &other) *this = from_orders(other.resting_orders());
    return *this;
}

OrderBook::OrderBook(OrderBook&& other) noexcept {
    *this = std::move(other);
}

OrderBook& OrderBook::operator=(OrderBook&& other) noexcept {
    if (this != &other) {
        // Swap each owning container together with its locator index. Both
        // books remain coherent; the source may hold the old target's book.
        bids_.swap(other.bids_);
        asks_.swap(other.asks_);
        locators_.swap(other.locators_);
    }
    return *this;
}

std::vector<Order> OrderBook::resting_orders() const {
    std::vector<Order> result;
    result.reserve(locators_.size());
    for (const auto& [price, queue] : bids_) {
        (void)price; result.insert(result.end(), queue.orders.begin(), queue.orders.end());
    }
    for (const auto& [price, queue] : asks_) {
        (void)price; result.insert(result.end(), queue.orders.begin(), queue.orders.end());
    }
    return result;
}

OrderBook OrderBook::from_orders(const std::vector<Order>& orders) {
    OrderBook result;
    bool asks = false;
    std::int64_t previous_bid = std::numeric_limits<std::int64_t>::max(), previous_ask = 0;
    for (const auto& order : orders) {
        if (order.side == Side::Buy) {
            if (asks || order.price > previous_bid)
                throw std::invalid_argument("state bids are not in price/time order");
            previous_bid = order.price;
        } else if (order.side == Side::Sell) {
            if (order.price < previous_ask)
                throw std::invalid_argument("state asks are not in price/time order");
            asks = true; previous_ask = order.price;
            if (result.best_bid() && *result.best_bid() >= order.price)
                throw std::invalid_argument("state order book is crossed");
        } else throw std::invalid_argument("invalid state order side");
        if (!result.add(order).empty()) throw std::logic_error("state restoration executed a trade");
    }
    return result;
}

void OrderBook::validate_new_order(const Order& order) const {
    if (order.side != Side::Buy && order.side != Side::Sell) {
        throw std::invalid_argument("order side must be Buy or Sell");
    }
    if (order.client_id == 0) {
        throw std::invalid_argument("client id must be non-zero");
    }
    if (order.id == 0) {
        throw std::invalid_argument("order id must be non-zero");
    }
    if (order.price <= 0) {
        throw std::invalid_argument("price must be positive integer ticks");
    }
    if (order.quantity == 0) {
        throw std::invalid_argument("quantity must be positive");
    }
    if (locators_.contains(order.id)) {
        throw std::invalid_argument("order id is already active");
    }
    const auto check_total = [&](const auto& levels) {
        const auto found = levels.find(order.price);
        if (found == levels.end()) return;
        if (found->second.quantity > std::numeric_limits<std::uint64_t>::max() - order.quantity)
            throw std::invalid_argument("price level quantity overflow");
    };
    // At an existing same-side price, an uncrossed book cannot also match
    // the opposite side. The full incoming quantity would rest at this level.
    if (order.side == Side::Buy) check_total(bids_); else check_total(asks_);
}

std::vector<Trade> OrderBook::add(Order order) {
    validate_new_order(order);
    if (order.side == Side::Buy) {
        return match_buy(order);
    }
    return match_sell(order);
}

std::vector<Trade> OrderBook::match_buy(Order& incoming) {
    std::vector<Trade> trades;

    while (incoming.quantity > 0 && !asks_.empty()) {
        auto level = asks_.begin();
        if (level->first > incoming.price) {
            break;
        }

        auto& queue = level->second.orders;
        Order& resting = queue.front();
        const std::uint64_t executed = std::min(incoming.quantity, resting.quantity);
        trades.push_back(Trade{
            .buy_order_id = incoming.id,
            .sell_order_id = resting.id,
            .price = resting.price,
            .quantity = executed,
        });

        incoming.quantity -= executed;
        resting.quantity -= executed;
        level->second.quantity -= executed;

        if (resting.quantity == 0) {
            locators_.erase(resting.id);
            queue.pop_front();
            if (queue.empty()) {
                asks_.erase(level);
            }
        }
    }

    if (incoming.quantity > 0) {
        auto level = bids_.try_emplace(incoming.price).first;
        level->second.orders.push_back(incoming);
        level->second.quantity += incoming.quantity;
        locators_.emplace(incoming.id, Locator{Side::Buy, BidLevel{level}, std::prev(level->second.orders.end())});
    }
    return trades;
}

std::vector<Trade> OrderBook::match_sell(Order& incoming) {
    std::vector<Trade> trades;

    while (incoming.quantity > 0 && !bids_.empty()) {
        auto level = bids_.begin();
        if (level->first < incoming.price) {
            break;
        }

        auto& queue = level->second.orders;
        Order& resting = queue.front();
        const std::uint64_t executed = std::min(incoming.quantity, resting.quantity);
        trades.push_back(Trade{
            .buy_order_id = resting.id,
            .sell_order_id = incoming.id,
            .price = resting.price,
            .quantity = executed,
        });

        incoming.quantity -= executed;
        resting.quantity -= executed;
        level->second.quantity -= executed;

        if (resting.quantity == 0) {
            locators_.erase(resting.id);
            queue.pop_front();
            if (queue.empty()) {
                bids_.erase(level);
            }
        }
    }

    if (incoming.quantity > 0) {
        auto level = asks_.try_emplace(incoming.price).first;
        level->second.orders.push_back(incoming);
        level->second.quantity += incoming.quantity;
        locators_.emplace(incoming.id, Locator{Side::Sell, AskLevel{level}, std::prev(level->second.orders.end())});
    }
    return trades;
}

bool OrderBook::cancel(const std::uint64_t order_id) {
    const auto found = locators_.find(order_id);
    if (found == locators_.end()) return false;
    const auto locator = found->second;
    if (locator.side == Side::Buy) {
        auto level = std::get<BidLevel>(locator.level).iterator;
        level->second.quantity -= locator.order->quantity;
        level->second.orders.erase(locator.order);
        if (level->second.orders.empty()) bids_.erase(level);
    } else {
        auto level = std::get<AskLevel>(locator.level).iterator;
        level->second.quantity -= locator.order->quantity;
        level->second.orders.erase(locator.order);
        if (level->second.orders.empty()) asks_.erase(level);
    }
    locators_.erase(found);
    return true;
}

bool OrderBook::check_invariants() const {
    if (!bids_.empty() && !asks_.empty() && bids_.begin()->first >= asks_.begin()->first)
        return false;
    std::unordered_set<std::uint64_t> observed;
    const auto verify = [this, &observed](const auto& book, Side side) {
        for (const auto& [price, level_data] : book) {
            const auto& orders=level_data.orders;
            if (orders.empty()) return false;
            std::uint64_t total=0;
            for (const auto& order : orders) {
                if (order.quantity>std::numeric_limits<std::uint64_t>::max()-total) return false;
                total+=order.quantity;
                if (order.side != side || order.price != price || order.quantity == 0)
                    return false;
                if (!observed.insert(order.id).second) return false;
                const auto found = locators_.find(order.id);
                if (found == locators_.end() || found->second.side != side) return false;
                if (&(*found->second.order) != &order) return false;
                if (side == Side::Buy) {
                    auto level = std::get_if<BidLevel>(&found->second.level);
                    if (!level || level->iterator->first != price) return false;
                } else {
                    auto level = std::get_if<AskLevel>(&found->second.level);
                    if (!level || level->iterator->first != price) return false;
                }
            }
            if(total!=level_data.quantity) return false;
        }
        return true;
    };
    return verify(bids_, Side::Buy) && verify(asks_, Side::Sell)
        && observed.size() == locators_.size();
}

std::optional<std::int64_t> OrderBook::best_bid() const {
    if (bids_.empty()) {
        return std::nullopt;
    }
    return bids_.begin()->first;
}

std::optional<std::int64_t> OrderBook::best_ask() const {
    if (asks_.empty()) {
        return std::nullopt;
    }
    return asks_.begin()->first;
}

BookSnapshot OrderBook::snapshot(const std::size_t depth) const {
    BookSnapshot result;

    for (const auto& [price, level] : bids_) {
        if (result.bids.size() >= depth) {
            break;
        }
        result.bids.push_back(Level{price, level.quantity});
    }

    for (const auto& [price, level] : asks_) {
        if (result.asks.size() >= depth) {
            break;
        }
        result.asks.push_back(Level{price, level.quantity});
    }

    return result;
}

bool OrderBook::contains(const std::uint64_t id) const noexcept {
    return locators_.contains(id);
}

std::size_t OrderBook::active_order_count() const noexcept {
    return locators_.size();
}

std::size_t OrderBook::active_order_count_for_client(const std::uint64_t client) const noexcept {
    std::size_t count = 0;
    for (const auto& [price, orders] : bids_) {
        (void)price;
        for (const auto& order : orders.orders) if (order.client_id == client) ++count;
    }
    for (const auto& [price, orders] : asks_) {
        (void)price;
        for (const auto& order : orders.orders) if (order.client_id == client) ++count;
    }
    return count;
}

std::uint64_t OrderBook::checksum() const noexcept {
    // Canonical unsigned little-endian encoding, independent of std::hash
    // implementation, process randomization, and CPU byte order.
    std::uint64_t hash = 14695981039346656037ULL;
    const auto mix = [&hash](std::uint64_t value) {
        for (int i = 0; i < 8; ++i) {
            hash ^= value & 0xffULL;
            hash *= 1099511628211ULL;
            value >>= 8U;
        }
    };
    for (const auto& [price, queue] : bids_) {
        for (const auto& order : queue.orders) {
            mix(0); mix(static_cast<std::uint64_t>(price));
            mix(order.id); mix(order.quantity); mix(order.client_id);
        }
    }
    for (const auto& [price, queue] : asks_) {
        for (const auto& order : queue.orders) {
            mix(1); mix(static_cast<std::uint64_t>(price));
            mix(order.id); mix(order.quantity);
        }
    }
    return hash;
}

}  // namespace nanoexchange
