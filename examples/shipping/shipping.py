"""Shipping prices for a small online shop."""


def shipping_cost(weight_kg, express=False):
    """Price in rupees for sending a parcel."""
    if weight_kg <= 0:
        raise ValueError("weight must be positive")
    if weight_kg <= 1:
        cost = 50
    elif weight_kg <= 5:
        cost = 50 + (weight_kg - 1) * 20
    else:
        cost = 130 + (weight_kg - 5) * 15
    return cost * 2 if express else cost


def free_shipping(total, is_member=False):
    """Members get free shipping from Rs 500, everyone else from Rs 999."""
    limit = 500 if is_member else 999
    return total >= limit


def format_price(rupees):
    """1234.5 -> 'Rs 1,234.50'"""
    if rupees < 0:
        return "-" + format_price(-rupees)
    return f"Rs {rupees:,.2f}"
