# NBP Web API - currency exchange rates (user manual, excerpt)

Source: https://api.nbp.pl/en.html
Publisher: Narodowy Bank Polski (NBP)
Licence: No licence stated on the page. Short excerpt of the public user manual, copied without changes, with the source given.
Retrieved: 2026-12-03

## Datasets: tables A, B and C

Currency exchange rates and gold prices in the XML and JSON formats
The api.nbp.pl service operates a public Web API enabling HTTP clients to make enquiries on the following datasets published by the NBP.PL service:
current and historic exchange rates of foreign currencies :
table A of middle exchange rates of foreign currencies,
table B of middle exchange rates of foreign currencies,
table C of buy and sell prices of foreign currencies;
current and historic prices of gold calculated at NBP .
Communication with the service based on parametrized HTTP GET requests send to the https://api.nbp.pl/api/ address.

## General information: formats, history and limits

Service reply is returned in the JSON or XML format, depending on client requirements. The reply format may be indicated in two ways – with an query parameter ?format or with a HTTP Accept header:
JSON format: Accept: application/json header or ?format=json parameter
XML format: Accept: application/xml header or ?format=xml parameter
If the format has not been determined, JSON is returned.
Historic data are available respectively:
for currency exchange rates – since 2 January 2002,
for gold prices – since 2 January 2013.
and a single enquiry cannot cover a period longer than 93 days.
The time frame for enquiry results may be determined in one of the following ways:
current data – the last released piece of data at the moment of making the enquiry,
data published today – the value published on the given day,
a series of data from the last N quotations,
data for a particular date of publication,
a series of data from a predetermined time bracket.

## Exchange rate queries and parameters

The data for currency exchange rates are made available in two ways:
as a complete table of exchange rates (or a series of such tables) of a determined type,
as an exchange rate (or a series of exchange rates) of a particular currency for a determined table type and currency symbol.
Exchange rate query parameters
{table} – table type ( A , B , or C )
{code} – a three- letter currency code ( ISO 4217 standard)
{topCount} – a number determining the maximum size of the returned data series
{date} , {startDate} , {endDate} – a date in the YYYY-MM-DD format ( ISO 8601 standard)

## Description of response parameters for exchange rate queries

Table – table type
No – table number
TradingDate – trading date (for table C only)
EffectiveDate – publication date
Rates – a list of exchange rates of particular currencies in the table
Country – country name
Symbol – currency symbol (numerical, concerns historic exchange rates)
Currency – currency name
Code – currency code
Bid – calculated currency buy exchange rate (concerns table C) (for table C only)
Ask – calculated currency sell exchange rate (concerns table C) ()
Mid – calculated currency average exchange rate (for tables A and B)

## Query examples: data not published yet

If the current table has not been published yet, the 404 error code is returned
If today’s table has not been published yet, the 404 error code is returned

## Error messages

In the case of lack of data for a correctly determined time interval, 404 Not Found message is returned
In the case of incorrectly formulated enquiries, the service returns 400 Bad Request message
In the case of an enquiry/query exceeding the returned data size limit, the service returns the message 400 Bad Request - Limit exceeded
