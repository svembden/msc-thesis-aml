## Code
Run full feature pipeline:
python -m utility.calculate_features

## Table samples

SELECT * FROM public.accounts
ORDER BY account_number ASC LIMIT 100

"account_number"	"bank_id"	"bank_name"	"entity_id"
"100428660"	"70"	"Oasis Thrift"	"800B93710"
"1004286A8"	"70"	"Oasis Thrift"	"800CD3AC0"

--

SELECT * FROM public.entities
ORDER BY entity_id ASC LIMIT 100

"entity_id"	"entity_name"
"8000488C0"	"Partnership #37"
"800048940"	"Sole Proprietorship #33"

--

SELECT * FROM public.transactions
ORDER BY transaction_id ASC LIMIT 100

"transaction_id"	"transaction_timestamp"	"from_bank_id"	"from_account_number"	"to_bank_id"	"to_account_number"	"amount_received"	"receiving_currency"	"amount_paid"	"payment_currency"	"payment_format"	"is_laundering"
1	"2022-09-01 00:20:00"	"010"	"8000EBD30"	"010"	"8000EBD30"	3697.34	"US Dollar"	3697.34	"US Dollar"	"Reinvestment"	false
2	"2022-09-01 00:20:00"	"03208"	"8000F4580"	"001"	"8000F5340"	0.01	"US Dollar"	0.01	"US Dollar"	"Cheque"	false

## Specs
16GB RAM Laptop with AMD RYZEN 5 4800 Series

## Exchange rates
EXCHANGE_RATES = {
    "US Dollar": 1.0, "Euro": 0.8534, "Yuan": 6.6976, "Yen": 105.4, "Rupee": 73.444, "Ruble": 77.804, 
    "UK Pound": 0.7742, "Canadian Dollar": 1.3193, "Australian Dollar": 1.4128, "Mexican Peso": 21.1431, 
    "Brazil Real": 5.6465, "Swiss Franc": 0.9150, "Shekel": 3.3770, "Saudi Riyal": 3.7511, "Bitcoin": 0.0000841611 
}

