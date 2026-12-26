#include "nanoexchange/order_book.hpp"

#include <iostream>
#include <string_view>

namespace {

std::string_view side_name(const nanoexchange::Side side) {
    return side == nanoexchange::Side::Buy ? "BUY" : "SELL";
}

void print_order(const nanoexchange::Order& order) {
    std::cout << side_name(order.side) << " id=" << order.id << " price="
              << order.price << " quantity=" << order.quantity << '\n';
}

}  // namespace

int main() {
    using nanoexchange::Order;
    using nanoexchange::OrderBook;
    using nanoexchange::Side;

    OrderBook book;
    const Order sell_one{1, Side::Sell, 101, 5};
    const Order sell_two{2, Side::Sell, 101, 4};
    const Order buy_one{3, Side::Buy, 102, 7};

    std::cout << "Adding resting orders\n";
    print_order(sell_one);
    book.add(sell_one);
    print_order(sell_two);
    book.add(sell_two);

    std::cout << "\nCrossing order\n";
    print_order(buy_one);
    const auto trades = book.add(buy_one);

    std::cout << "\nTrades\n";
    for (const auto& trade : trades) {
        std::cout << "buy=" << trade.buy_order_id << " sell="
                  << trade.sell_order_id << " price=" << trade.price
                  << " quantity=" << trade.quantity << '\n';
    }

    const auto snapshot = book.snapshot();
    std::cout << "\nRemaining asks\n";
    for (const auto& level : snapshot.asks) {
        std::cout << "price=" << level.price << " quantity=" << level.quantity
                  << '\n';
    }

    return 0;
}
