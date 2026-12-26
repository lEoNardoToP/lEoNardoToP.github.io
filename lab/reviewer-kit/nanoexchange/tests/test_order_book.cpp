#include "nanoexchange/order_book.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(const bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_price_time_priority() {
    using namespace nanoexchange;
    OrderBook book;
    book.add(Order{1, Side::Sell, 101, 5});
    book.add(Order{2, Side::Sell, 101, 4});

    const auto trades = book.add(Order{3, Side::Buy, 101, 7});

    require(trades.size() == 2, "expected two trades");
    require(trades[0].sell_order_id == 1, "first resting order must execute first");
    require(trades[0].quantity == 5, "first trade quantity mismatch");
    require(trades[1].sell_order_id == 2, "second resting order must execute second");
    require(trades[1].quantity == 2, "second trade quantity mismatch");

    const auto snapshot = book.snapshot();
    require(snapshot.asks.size() == 1, "one ask level should remain");
    require(snapshot.asks[0].price == 101, "remaining ask price mismatch");
    require(snapshot.asks[0].quantity == 2, "remaining ask quantity mismatch");
}

void test_trade_uses_resting_price() {
    using namespace nanoexchange;
    OrderBook book;
    book.add(Order{10, Side::Buy, 105, 2});

    const auto trades = book.add(Order{11, Side::Sell, 100, 2});

    require(trades.size() == 1, "crossing orders should trade");
    require(trades[0].price == 105, "trade must use resting order price");
    require(book.active_order_count() == 0, "both orders should be fully filled");
}

void test_partial_order_rests() {
    using namespace nanoexchange;
    OrderBook book;
    book.add(Order{20, Side::Sell, 100, 3});

    const auto trades = book.add(Order{21, Side::Buy, 100, 5});

    require(trades.size() == 1, "expected one trade");
    require(book.best_bid().has_value(), "remaining buy quantity should rest");
    require(*book.best_bid() == 100, "remaining bid price mismatch");
    const auto snapshot = book.snapshot();
    require(snapshot.bids[0].quantity == 2, "remaining bid quantity mismatch");
}

void test_cancel() {
    using namespace nanoexchange;
    OrderBook book;
    book.add(Order{30, Side::Buy, 99, 4});

    require(book.cancel(30), "active order should cancel");
    require(!book.cancel(30), "cancelled order should not cancel twice");
    require(!book.best_bid().has_value(), "book should have no bids");
}

void test_validation() {
    using namespace nanoexchange;
    OrderBook book;

    bool rejected = false;
    try {
        book.add(Order{0, Side::Buy, 100, 1});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "zero order id must be rejected");

    book.add(Order{40, Side::Buy, 100, 1});
    rejected = false;
    try {
        book.add(Order{40, Side::Sell, 101, 1});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "duplicate active order id must be rejected");
}

}  // namespace

int main() {
    try {
        test_price_time_priority();
        test_trade_uses_resting_price();
        test_partial_order_rests();
        test_cancel();
        test_validation();
    } catch (const std::exception& error) {
        std::cerr << "NanoExchange test failure: " << error.what() << '\n';
        return 1;
    }

    std::cout << "All NanoExchange tests passed\n";
    return 0;
}
