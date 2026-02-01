#!/usr/bin/env python3
"""Générer des datasets synthétiques avec de nouvelles variations de colonnes - Version CSV simple"""
import csv
import random
from datetime import datetime, timedelta

random.seed(42)

def generate_date_range(start_date, periods, freq_minutes=1):
    """Generate date strings"""
    dates = []
    current = start_date
    for _ in range(periods):
        dates.append(current.strftime('%Y-%m-%d %H:%M:%S'))
        current += timedelta(minutes=freq_minutes)
    return dates

# Dataset 1: Variations anglaises UK/EU (50k lignes)
print("Création uk_retail_50k.csv...")
with open('/home/kevyn-odjo/Documents/Q-Sense/data/uk_retail_50k.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['InvoiceNo', 'StockCode', 'Description', 'Quantity', 'InvoiceDate', 'UnitPrice', 'CustomerID', 'Country'])
    countries = ['UK', 'France', 'Germany', 'Spain', 'Italy']
    for i in range(50000):
        writer.writerow([
            10000 + i,
            f'SKU-{i:05d}',
            f'Product {i}',
            random.randint(1, 100),
            (datetime(2023, 1, 1) + timedelta(minutes=i)).strftime('%Y-%m-%d %H:%M:%S'),
            round(random.uniform(1, 500), 2),
            random.randint(10000, 99999),
            random.choice(countries)
        ])
print("✓ uk_retail_50k.csv créé (50k lignes)")

# Dataset 2: Variations avec Profit/Margin (30k lignes)
print("Création profit_margin_30k.csv...")
with open('/home/kevyn-odjo/Documents/Q-Sense/data/profit_margin_30k.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Product_ID', 'Product_Name', 'Category', 'Cost_Price', 'Sale_Price', 'Profit', 'Margin_Percent', 'Stock_Qty', 'Reorder_Point'])
    categories = ['Electronics', 'Clothing', 'Food', 'Home']
    for i in range(30000):
        cost = round(random.uniform(10, 200), 2)
        sale = round(cost * random.uniform(1.1, 2.0), 2)
        profit = round(sale - cost, 2)
        margin = round((profit / sale) * 100, 2)
        writer.writerow([
            i + 1,
            f'Item {i}',
            random.choice(categories),
            cost,
            sale,
            profit,
            margin,
            random.randint(0, 500),
            random.randint(10, 50)
        ])
print("✓ profit_margin_30k.csv créé (30k lignes)")

# Dataset 3: Variations US Retail avec MarkDown (40k lignes)
print("Création us_retail_40k.csv...")
with open('/home/kevyn-odjo/Documents/Q-Sense/data/us_retail_40k.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Store_ID', 'Dept', 'Date', 'Weekly_Sales', 'Temperature', 'Fuel_Price', 'MarkDown1', 'MarkDown2', 'CPI', 'Unemployment'])
    depts = ['Grocery', 'Electronics', 'Clothing', 'Pharmacy']
    for i in range(40000):
        writer.writerow([
            random.randint(1, 50),
            random.choice(depts),
            (datetime(2023, 1, 1) + timedelta(minutes=i*2)).strftime('%Y-%m-%d %H:%M:%S'),
            round(random.uniform(100, 5000), 2),
            round(random.uniform(20, 100), 1),
            round(random.uniform(2, 5), 2),
            round(random.uniform(0, 500), 2),
            round(random.uniform(0, 300), 2),
            round(random.uniform(100, 250), 2),
            round(random.uniform(3, 15), 2)
        ])
print("✓ us_retail_40k.csv créé (40k lignes)")

# Dataset 4: Variations e-commerce moderne (25k lignes)
print("Création ecommerce_modern_25k.csv...")
with open('/home/kevyn-odjo/Documents/Q-Sense/data/ecommerce_modern_25k.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['order_id', 'product_sku', 'product_title', 'category_name', 'variant', 'unit_cost', 'selling_price', 'available_stock', 'territory', 'state'])
    categories = ['Smartphones', 'Laptops', 'Accessories', 'Software']
    variants = ['Black', 'White', 'Red', 'Blue', 'Large', 'Small']
    states = ['CA', 'NY', 'TX', 'FL', 'IL']
    territories = ['North', 'South', 'East', 'West']
    for i in range(25000):
        cost = round(random.uniform(50, 1000), 2)
        writer.writerow([
            100000 + i,
            f'SKU-{i:06d}',
            f'Product Title {i}',
            random.choice(categories),
            random.choice(variants),
            cost,
            round(cost * random.uniform(1.2, 2.5), 2),
            random.randint(0, 200),
            random.choice(territories),
            random.choice(states)
        ])
print("✓ ecommerce_modern_25k.csv créé (25k lignes)")

# Dataset 5: Variations internationales/espagnol (35k lignes)
print("Création international_35k.csv...")
with open('/home/kevyn-odjo/Documents/Q-Sense/data/international_35k.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['codigo_producto', 'nombre_producto', 'descripcion', 'categoria', 'precio_costo', 'precio_venta', 'margen', 'cantidad_stock', 'punto_reorden', 'zona'])
    categorias = ['Electronica', 'Ropa', 'Hogar', 'Deportes']
    zonas = ['Norte', 'Sur', 'Este', 'Oeste']
    for i in range(35000):
        cost = round(random.uniform(10, 500), 2)
        sale = round(cost * random.uniform(1.15, 2.0), 2)
        writer.writerow([
            f'PROD-{i:05d}',
            f'Producto {i}',
            f'Descripcion {i}',
            random.choice(categorias),
            cost,
            sale,
            round((sale - cost) / sale * 100, 2),
            random.randint(0, 300),
            random.randint(5, 30),
            random.choice(zonas)
        ])
print("✓ international_35k.csv créé (35k lignes)")

print("\n📊 Total: 180,000 lignes créées dans 5 fichiers")
