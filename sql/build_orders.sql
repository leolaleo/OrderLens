-- Aggregate items and payments separately to retain one row per order.
WITH item_ranked AS (
    SELECT
        i.order_id,
        i.order_item_id,
        i.product_id,
        i.seller_id,
        i.price,
        i.freight_value,
        i.shipping_limit_date,
        p.product_category_name,
        p.product_weight_g,
        p.product_length_cm,
        p.product_height_cm,
        p.product_width_cm,
        -- Use item ID to break price ties so the primary seller stays consistent.
        ROW_NUMBER() OVER (
            PARTITION BY i.order_id
            ORDER BY i.price DESC, i.order_item_id
        ) AS price_rank
    FROM order_items i
    LEFT JOIN products p ON i.product_id = p.product_id
),

primary_item AS (
    SELECT
        order_id,
        product_id            AS primary_product_id,
        seller_id             AS primary_seller_id,
        product_category_name AS primary_category,
        product_weight_g      AS primary_weight_g,
        product_length_cm     AS primary_length_cm,
        product_height_cm     AS primary_height_cm,
        product_width_cm      AS primary_width_cm
    FROM item_ranked
    WHERE price_rank = 1
),

items_agg AS (
    SELECT
        order_id,
        COUNT(*)                        AS n_items,
        COUNT(DISTINCT seller_id)       AS n_sellers,
        COUNT(DISTINCT product_id)      AS n_products,
        ROUND(SUM(price), 2)            AS gross_item_value,   -- sum of item prices, BRL
        ROUND(SUM(freight_value), 2)    AS total_freight,      -- sum of freight, BRL
        MAX(shipping_limit_date)        AS max_shipping_limit_date
    FROM order_items
    GROUP BY order_id
),

payments_agg AS (
    SELECT
        order_id,
        ROUND(SUM(payment_value), 2)        AS payment_value,
        COUNT(*)                            AS n_payments,
        MAX(payment_installments)           AS max_installments,
        FIRST(payment_type ORDER BY payment_value DESC, payment_sequential, payment_type) AS primary_payment_type
    FROM payments
    GROUP BY order_id
)

SELECT
    o.order_id,
    o.customer_id,
    o.order_status,
    o.order_purchase_timestamp,
    o.order_approved_at,
    o.order_delivered_carrier_date,
    o.order_delivered_customer_date,
    o.order_estimated_delivery_date,

    c.customer_state,
    c.customer_city,
    c.customer_zip_code_prefix,

    ia.n_items,
    ia.n_sellers,
    ia.n_products,
    ia.gross_item_value,
    ia.total_freight,
    ia.max_shipping_limit_date,

    pi.primary_product_id,
    pi.primary_category,
    COALESCE(t.product_category_name_english, pi.primary_category) AS primary_category_en,
    pi.primary_seller_id,
    pi.primary_weight_g,
    pi.primary_length_cm,
    pi.primary_height_cm,
    pi.primary_width_cm,
    s.seller_state AS primary_seller_state,

    pa.payment_value,
    pa.n_payments,
    pa.max_installments,
    pa.primary_payment_type

FROM orders o
-- Keep unmatched orders in the audit before deciding which rows to model.
LEFT JOIN customers        c  ON o.customer_id = c.customer_id
LEFT JOIN items_agg        ia ON o.order_id = ia.order_id
LEFT JOIN primary_item     pi ON o.order_id = pi.order_id
LEFT JOIN payments_agg     pa ON o.order_id = pa.order_id
LEFT JOIN sellers          s  ON pi.primary_seller_id = s.seller_id
LEFT JOIN category_translation t ON pi.primary_category = t.product_category_name;
