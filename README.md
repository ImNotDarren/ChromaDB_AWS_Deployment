# ChromaDB_AWS_Deployment ✨🚀

## 1. Configure AWS Credentials 🔐🛠️

Use the following command to configure your AWS credentials from command line:

```bash
aws configure
```

You will need to configure your:

* `AWS Access Key` 🔑
* `Secret Access Key` 🕵️‍♂️
* `default region name` (e.g. us-east-1) 🌎
* `default output format` (e.g. json) 🧾

> [!NOTE]
> Your user needs to have access to create stacks inside AWS CloudFormation ☁️📦
> IAM -> Users -> your_user_name -> Add Permissions -> Add `AWSCloudFormationFullAccess` and `AmazonEC2FullAccess` ✔️


## 2. Create Stack 🏗️📜

Use the following command to create a stack:

```bash
aws cloudformation create-stack \
  --stack-name fndds \
  --template-body file://config.json
```

The `config.json` file is located [here](./config.json). 📁

You can find your public address in:
**CloudFormation → your_stack_name → Outputs** 🌐

> [!NOTE]
> This public address is `http://` **not** `https://` 🚨

## 3. Upsert Your DB 🍱📚

Here's a Python example to upsert your Chroma DB:

```python
import os
import pandas as pd
from dotenv import load_dotenv
import chromadb
from langchain_openai import OpenAIEmbeddings

# -------- config --------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Cloud Run v2 endpoint
CHROMA_HOST = os.getenv("CHROMA_HOST")  # e.g., "chromadb-xxxxx-ue.a.run.app"
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
CHROMA_SSL = True

# Optional auth headers
TENANT = os.getenv("CHROMA_TENANT", "default_tenant")
DATABASE = os.getenv("CHROMA_DATABASE", "default_database")
TOKEN = os.getenv("CHROMA_TOKEN")

CSV_PATH = "./2019-2020 FNDDS - Foods and Beverages.csv"
COLLECTION_NAME = "fndds"
BATCH_SIZE = 500

# -------- connect --------
headers = {"X-Chroma-Tenant": TENANT, "X-Chroma-Database": DATABASE}
if TOKEN:
    headers["Authorization"] = f"Bearer {TOKEN}"

print(f"Connecting to ChromaDB at {CHROMA_HOST}:{CHROMA_PORT}")
client = chromadb.HttpClient(
    host=CHROMA_HOST,
    port=CHROMA_PORT,
    ssl=CHROMA_SSL,
    headers=headers,
)

# Test connection
try:
    print(f"ChromaDB version: {client.get_version()}")
    print(f"Heartbeat: {client.heartbeat()}")
except Exception as e:
    print(f"Connection error: {e}")
    exit(1)

# Get or create collection with proper settings
try:
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "FNDDS Food Codes and Descriptions"}
    )
    print(f"Collection '{COLLECTION_NAME}' ready")
except Exception as e:
    print(f"Error creating collection: {e}")
    exit(1)

# -------- data --------
print(f"Loading data from {CSV_PATH}")
df = pd.read_csv(CSV_PATH)

# Clean/ensure strings
df = df.dropna(subset=["Food description", "Food code"])
df["Food code"] = df["Food code"].astype(str)
docs = df["Food description"].astype(str).tolist()
ids = df["Food code"].tolist()
metas = [{"Food code": fc} for fc in ids]

print(f"Loaded {len(docs)} food items")

# -------- embeddings (client-side) --------
emb = OpenAIEmbeddings(
    api_key=OPENAI_API_KEY, 
    model="text-embedding-3-large"
)

def chunk(lst, size):
    """Yield successive chunks from lst."""
    for i in range(0, len(lst), size):
        yield lst[i:i+size]

before = collection.count()
print(f"Collection '{COLLECTION_NAME}' current count: {before}")

# -------- ingest in batches --------
batch_num = 0
total_batches = (len(docs) + BATCH_SIZE - 1) // BATCH_SIZE

for id_batch, doc_batch, meta_batch in zip(
    chunk(ids, BATCH_SIZE),
    chunk(docs, BATCH_SIZE),
    chunk(metas, BATCH_SIZE),
):
    batch_num += 1
    print(f"Processing batch {batch_num}/{total_batches} ({len(doc_batch)} items)...")
    
    try:
        # Generate embeddings
        vecs = emb.embed_documents(doc_batch)
        print(f"  Generated {len(vecs)} embeddings")
        
        # Upsert to ChromaDB
        collection.upsert(
            ids=id_batch,
            documents=doc_batch,
            metadatas=meta_batch,
            embeddings=vecs,
        )
        print(f"  ✓ Batch {batch_num} upserted successfully")
        
    except Exception as e:
        print(f"  ✗ Error in batch {batch_num}: {e}")
        continue

after = collection.count()
print(f"\n{'='*50}")
print(f"Ingestion complete!")
print(f"Items before: {before}")
print(f"Items after: {after}")
print(f"New items added: {after - before}")
print(f"{'='*50}")

# -------- verify persistence --------
print("\nVerifying data...")
try:
    results = collection.peek(limit=5)
    print(f"Sample items in collection: {len(results['ids'])} items")
    for i, (doc_id, doc) in enumerate(zip(results['ids'], results['documents'])):
        print(f"  {i+1}. ID: {doc_id}, Doc: {doc[:50]}...")
except Exception as e:
    print(f"Error verifying data: {e}")
```

To check your collection 🧐📦:

```python
import chromadb
import os
client = chromadb.HttpClient(
    host=os.getenv("CHROMA_HOST"),
    port=int(os.getenv("CHROMA_PORT", 8000)),
    ssl=False,
    headers={"X-Chroma-Tenant":"default_tenant","X-Chroma-Database":"default_database"}
)
print([c.name for c in client.list_collections()])
```

To check your item count 🔢🍎:

```python
client.get_collection(name="fndds").count()
```
