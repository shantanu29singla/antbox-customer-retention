# Data quality report

## Rows and revenue removed, by reason

| step | rows | revenue |
| --- | --- | --- |
| Raw rows | 1,067,371 | 19,287,250.57 |
| Removed: Repeated in both sheets | -22,523 | -377,488.45 |
| Removed: Missing Customer ID | -235,287 | -2,566,093.08 |
| Removed: Not a product (fees, postage etc.) | -3,652 | 68,225.71 |
| Removed: Price is zero or negative | -61 | -0 |
| Removed: Quantity and invoice type disagree | 0 | -0 |
| Clean sales and cancellations | 805,848 | 16,411,894.75 |

## Revenue after cancellations

| measure | value |
| --- | --- |
| Purchases | 17,124,941 |
| Cancellations | 713,046.25 |
| Cancellations matched to a purchase | 664,389.37 |
| Cancellations with no matching purchase (not deducted) | 48,656.88 |
| Retained revenue | 16,460,551.63 |

## Reconciliation checks

| check | left | right | difference |
| --- | --- | --- | --- |
| Cancellations = matched + unmatched | 713,046.25 | 713,046.25 | 0 |
| Purchases - matched = retained | 16,460,551.63 | 16,460,551.63 | 0 |
| Customer table total = retained | 16,460,551.63 | 16,460,551.63 | 0 |

## Missing Customer ID

| measure | value |
| --- | --- |
| Rows without an ID | 235,287 |
| Invoices they belong to | 8,752 |
| Invoices where the ID could be copied from another line | 0 |
| Share of positive sales value % | 15.10 |
| Of these rows: zero or negative price | 5,959 |
| Of these rows: negative quantity | 4,111 |

## Customers, wholesale buyers and countries

| measure | value |
| --- | --- |
| Customers | 5,839 |
| Customers whose every purchase was cancelled (left out) | 13 |
| Wholesale customers (top 1%) | 59 |
| Wholesale share of revenue % | 31.10 |
| Customers in more than one country | 12 |

## Seasonality

| period | q4_revenue | period_revenue | q4_share_pct | share_if_sales_were_even_pct |
| --- | --- | --- | --- | --- |
| 2010, full year | 2,674,442 | 8,029,950 | 33.30 | 25.20 |
| 2010, to 9 Dec | 2,425,702 | 7,781,210 | 31.20 | 20.40 |
| 2011, to 9 Dec | 2,434,877 | 7,763,277 | 31.40 | 20.40 |
