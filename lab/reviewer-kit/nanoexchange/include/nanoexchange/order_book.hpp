#pragma once

#include <cstdint>
#include <list>
#include <variant>
#include <unordered_map>
#include <functional>
#include <map>
#include <optional>
#include <unordered_set>
#include <vector>

namespace nanoexchange {

enum class Side { Buy, Sell };

struct Order {
    std::uint64_t id{};
    Side side{Side::Buy};
    std::int64_t price{};
    std::uint64_t quantity{};
    // Stable logical client identity; default preserves four-field demos.
    std::uint64_t client_id{1};
    bool operator==(const Order&) const = default;
};

struct Trade {
    std::uint64_t buy_order_id{};
    std::uint64_t sell_order_id{};
    std::int64_t price{};
    std::uint64_t quantity{};
    bool operator==(const Trade&) const = default;
};

struct Level {
    std::int64_t price{};
    std::uint64_t quantity{};
    bool operator==(const Level&) const = default;
};

struct BookSnapshot {
    std::vector<Level> bids;
    std::vector<Level> asks;
    bool operator==(const BookSnapshot&) const = default;
};

class OrderBook {
  public:
    OrderBook() = default;
    // Locator iterators refer into this book's maps/lists. A raw memberwise
    // copy would leave the copy pointing into the original book.
    OrderBook(const OrderBook& other);
    OrderBook& operator=(const OrderBook& other);
    OrderBook(OrderBook&& other) noexcept;
    OrderBook& operator=(OrderBook&& other) noexcept;
    [[nodiscard]] std::vector<Order> resting_orders() const;
    [[nodiscard]] static OrderBook from_orders(const std::vector<Order>& orders);
    std::vector<Trade> add(Order order);
    bool cancel(std::uint64_t order_id);

    [[nodiscard]] std::optional<std::int64_t> best_bid() const;
    [[nodiscard]] std::optional<std::int64_t> best_ask() const;
    [[nodiscard]] BookSnapshot snapshot(std::size_t depth = 5) const;
    [[nodiscard]] bool contains(std::uint64_t id) const noexcept;
    [[nodiscard]] std::size_t active_order_count() const noexcept;
    // Correctness-first per-client accounting derived from resting orders.
    [[nodiscard]] std::size_t active_order_count_for_client(std::uint64_t client) const noexcept;
    // Stable FNV-1a digest over every resting order in price/time order.
    [[nodiscard]] std::uint64_t checksum() const noexcept;
    // Cross-check cached order handles, price levels and crossed-market state.
    [[nodiscard]] bool check_invariants() const;

  private:
    using OrderQueue = std::list<Order>;
    struct PriceLevel { OrderQueue orders; std::uint64_t quantity{}; };
    using BidBook = std::map<std::int64_t, PriceLevel, std::greater<>>;
    using AskBook = std::map<std::int64_t, PriceLevel, std::less<>>;

    // Map and list iterators remain stable until their own element is erased.
    // Keeping BOTH handles makes expected O(1) cancellation possible.
    struct BidLevel { BidBook::iterator iterator; };
    struct AskLevel { AskBook::iterator iterator; };
    struct Locator {
        Side side;
        std::variant<BidLevel, AskLevel> level;
        OrderQueue::iterator order;
    };

    BidBook bids_;
    AskBook asks_;
    std::unordered_map<std::uint64_t, Locator> locators_;

    void validate_new_order(const Order& order) const;
    std::vector<Trade> match_buy(Order& incoming);
    std::vector<Trade> match_sell(Order& incoming);
};

}  // namespace nanoexchange
