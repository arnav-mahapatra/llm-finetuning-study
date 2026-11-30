#%%
from datasets import load_dataset
from collections import Counter
dataset = load_dataset("hyperbots-inc/synthetic-invoice-extraction")
num_splits = len(dataset)
name_split= dataset.keys()
num_examples=dataset['test'].num_rows
column_names = list(dataset['test'].features.keys())

counts_layout=Counter(dataset['test']['layout'])

#example ocr text and labels
ocr_text=dataset['test'][0]['ocr_text']
label= dataset['test'][0]['labels']

label_entities= label['entities']
label_lineitems=label['line_items']
null_counts= dataset['test'].to_pandas().isnull().sum()


empty_counts={}
missing_counts={}

for i in range(dataset['test'].num_rows):

    entities=    dataset['test'][i]['labels']['entities']
    for field,value in entities.items():

        if value is None:
            missing_counts[field]=missing_counts.get(field,0)+1
        if isinstance(value,str) and value.strip()=="" :
            empty_counts[field]=empty_counts.get(field,0)+1
            
lengths=[]
for i in range(dataset['test'].num_rows):
    
    lengths.append(len(dataset['test'][i]['labels']['line_items']))

average= sum(lengths)/len(lengths)
maximum= max(lengths)
minimum= min(lengths)


countries_dict= {}
currency_dict={}

unique_ocrs=set()
unique_ids= set()


for i in range(dataset['test'].num_rows):

    country= dataset['test'][i]['country']
    currency= dataset['test'][i]['labels']['entities']['currency']
    countries_dict[country]= countries_dict.get(country,0)+1
    currency_dict[currency]= currency_dict.get(currency,0)+1

    

    unique_ocrs.add(dataset['test'][i]['ocr_text'])
    unique_ids.add(dataset['test'][i]['id'])
    

duplicate_ids = num_examples - len(unique_ids)
duplicate_ocrs = num_examples - len(unique_ocrs)


print(num_splits)
print(name_split)
print(num_examples)
print(dataset["test"].features)
print(counts_layout)
print(ocr_text)
print(label_entities)
print(label_lineitems)
print(null_counts)


print("Missing fields:", missing_counts)
print("Empty fields:", empty_counts)

print("Average line items:", average)
print("Maximum line items:", maximum)
print("Minimum line items:", minimum)

print("Countries:", countries_dict)
print("Currencies:", currency_dict)

print("Duplicate IDs:", duplicate_ids)
print("Duplicate OCRs:", duplicate_ocrs)
#%%
from pydantic import BaseModel
from decimal import Decimal

class LineItem(BaseModel):
    description:str
    quantity:int
    unit_price:Decimal
    total:Decimal


LineItem(description='abs',quantity=12,unit_price=8.9,total=9.9)
LineItem(description=11,quantity='aia',unit_price=8,total='a')
#%%
item = LineItem(
    description="Mouse",
    quantity="12",
    unit_price="8.90",
    total="106.80"
)

print(item)
print(type(item.quantity))
print(type(item.unit_price))
print(item.model_dump_json())
#%%
values = {'description':'abs','quantity':12,'unit_price':8.9,'total':9.9}

line_item= LineItem.model_validate(values)
line_item.model_dump_json()

print(LineItem.model_json_schema())
#%%
from datetime import date

class InvoiceEntities(BaseModel):
    invoice_number: str
    date: date
    due_date:date
    vendor_name: str
    vendor_address:str
    bill_to_name:str
    bill_to_address:str
    po_number: str|None
    payment_terms:str
    currency:str
    subtotal:Decimal
    tax_rate:Decimal
    tax_amount:Decimal
    total_amount:Decimal


class Invoice(BaseModel):

    entities: InvoiceEntities
    line_items: list[LineItem]



def normalize_decimal(value:int|str|float|Decimal)-> Decimal:
    if isinstance(value,Decimal):
        return value

    return Decimal(str(value).replace(',','').strip())
    
    
def normalize_values(labels:dict)-> Invoice:

    entities= labels['entities'].copy()

    for field in ['subtotal','tax_rate','tax_amount','total_amount']:
        entities[field]=normalize_decimal(entities[field])
        

    line_items= labels['line_items']

    normalized_items= []
    for item in line_items:
        item=item.copy()
        for field in ['unit_price','total']:
            item[field]=normalize_decimal(item[field])

        normalized_items.append(item)    
    

    return Invoice.model_validate({'entities':entities,'line_items':normalized_items})


normalized_invoices= []

for i in range(dataset['test'].num_rows):
    normalized_invoices.append(normalize_values(dataset['test'][i]['labels']))
#%%
invoice = normalize_values(dataset['test'][0]['labels'])

print(invoice.model_dump_json())
#%%
dataset["test"][0]["labels"]
#%%

#%%

'''
"3,567.71"
"10.60"
"  1,698.95  "
10.0
0
"invalid"

'''
normalize_decimal("invalid")
#%%
!git clone https://huggingface.co/datasets/hyperbots-inc/synthetic-invoice-extraction
!ls synthetic-invoice-extraction
!node --version
#%%
!cat synthetic-invoice-extraction/README.md
#%%
!head -n 100 synthetic-invoice-extraction/generate.js
#%%
!tail -n 30 synthetic-invoice-extraction/generate.js
#%%
!node -e "const {buildDataset} = require('./synthetic-invoice-extraction/generate.js'); process.stdout.write(buildDataset(42, 1500));" > invoices_generated.jsonl
#%% md
# NEW DATASET LOADING
#%%
from datasets import load_dataset

dataset = load_dataset(
    "json",
    data_files="/kaggle/working/invoices_generated.jsonl"
)
#%%
num_splits = len(dataset)
name_split= dataset.keys()
num_examples=dataset['train'].num_rows
column_names = list(dataset['train'].features.keys())

counts_layout=Counter(dataset['train']['layout'])

#example ocr text and labels
ocr_text=dataset['train'][0]['ocr_text']
label= dataset['train'][0]['labels']

label_entities= label['entities']
label_lineitems=label['line_items']
null_counts= dataset['train'].to_pandas().isnull().sum()


empty_counts={}
missing_counts={}

for i in range(dataset['train'].num_rows):

    entities=    dataset['train'][i]['labels']['entities']
    for field,value in entities.items():

        if value is None:
            missing_counts[field]=missing_counts.get(field,0)+1
        if isinstance(value,str) and value.strip()=="" :
            empty_counts[field]=empty_counts.get(field,0)+1

lengths=[]
for i in range(dataset['train'].num_rows):

    lengths.append(len(dataset['train'][i]['labels']['line_items']))

average= sum(lengths)/len(lengths)
maximum= max(lengths)
minimum= min(lengths)


countries_dict= {}
currency_dict={}

unique_ocrs=set()
unique_ids= set()


for i in range(dataset['train'].num_rows):

    country= dataset['train'][i]['country']
    currency= dataset['train'][i]['labels']['entities']['currency']
    countries_dict[country]= countries_dict.get(country,0)+1
    currency_dict[currency]= currency_dict.get(currency,0)+1



    unique_ocrs.add(dataset['train'][i]['ocr_text'])
    unique_ids.add(dataset['train'][i]['id'])


duplicate_ids = num_examples - len(unique_ids)
duplicate_ocrs = num_examples - len(unique_ocrs)


print(num_splits)
print(name_split)
print(num_examples)
print(dataset["train"].features)
print(counts_layout)
print(ocr_text)
print(label_entities)
print(label_lineitems)
print(null_counts)


print("Missing fields:", missing_counts)
print("Empty fields:", empty_counts)

print("Average line items:", average)
print("Maximum line items:", maximum)
print("Minimum line items:", minimum)

print("Countries:", countries_dict)
print("Currencies:", currency_dict)

print("Duplicate IDs:", duplicate_ids)
print("Duplicate OCRs:", duplicate_ocrs)
#%%
normalized_invoices= []

for i in range(dataset['train'].num_rows):
    normalized_invoices.append(normalize_values(dataset['train'][i]['labels']))
#%%
ood_dataset = dataset.filter(lambda x:x['layout']=='two-column')['train']
rest_dataset= dataset.filter(lambda x: x['layout']!='two-column')
rest_dataset=rest_dataset.shuffle(seed=42)
splits= rest_dataset['train'].train_test_split(test_size=1/6,seed=42)
train=splits['train']
test= splits['test']

splits2= test.train_test_split(test_size=0.5,seed=42)
validation= splits2['train']
id_test = splits2['test']

### performance Validation 

print(ood_dataset.num_rows)
print(train.num_rows)
print(validation.num_rows)
print(id_test.num_rows)


if any(layout!='two-column' for layout in ood_dataset['layout']):
    print('invalid ood distribution')
else :
    print('valid ood')

splits= [train,validation,id_test]

for split in splits:
    assert all(layout!='two-column' for layout in split['layout'])


splits= [train,validation,id_test,ood_dataset]

for field in ['id','ocr_text']:
    values = [v for split in splits for v in split[field]]
    assert len(values)== len(set(values))


#%%
dataset['train'].features['layout']
#%%
import random 
import numpy as np


def whitespace_noise(text:str,probability:float,seed:int)-> str:

    res= []
    
    rng= np.random.default_rng(seed=seed)
    for c in list(text):
        if c==' ':
            n=rng.random()
            if n<probability:

                m=rng.integers(2,6)
                res.append(" "*m)
        else:
            res.append(c)
    
    return "".join(res)

def delimiter_noise(text:str,probability:float,seed:int)->str:

    res= []
    
    rng= np.random.default_rng(seed=seed)
    for c in list(text):
        if c==':':
            n=rng.random()
            if n<probability:
                
               res.append("")
            else:
                res.append(c)
        else:
            res.append(c)
    
    return "".join(res)

    
#%%
whitespace_noise('hello world',1,42)
#%%
"".join(list('hello world'))
#%%
delimiter_noise('jsj:  ijioios: sjijiog:', 0.02, 42)
#%%
