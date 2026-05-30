"""Diagnostic script — run this on the target machine to find what fails."""
import sys
import os

print(f"Python: {sys.version}", flush=True)
print(f"Platform: {sys.platform}", flush=True)
print(f"Executable: {sys.executable}", flush=True)
print(f"User home: {os.path.expanduser('~')}", flush=True)
print(flush=True)

# Step 1: basic imports
print("=== Step 1: basic imports ===", flush=True)

print("  importing chromadb...", flush=True)
try:
    import chromadb
    print(f"  chromadb {chromadb.__version__}: OK", flush=True)
except Exception as e:
    print(f"  chromadb FAIL: {e}", flush=True)
    sys.exit(1)

print("  importing sentence_transformers...", flush=True)
try:
    import sentence_transformers
    print(f"  sentence_transformers {sentence_transformers.__version__}: OK", flush=True)
except Exception as e:
    print(f"  sentence_transformers FAIL: {e}", flush=True)
    sys.exit(1)

print("  importing torch...", flush=True)
try:
    import torch
    print(f"  torch {torch.__version__}: OK", flush=True)
except Exception as e:
    print(f"  torch FAIL (not critical): {e}", flush=True)

print("  importing embedding_functions...", flush=True)
try:
    from chromadb.utils import embedding_functions
    print(f"  embedding_functions: OK", flush=True)
except Exception as e:
    print(f"  embedding_functions FAIL: {e}", flush=True)
    sys.exit(1)

# Step 2: model cache
print(flush=True)
print("=== Step 2: model cache ===", flush=True)
cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
print(f"  Cache dir: {cache_dir}", flush=True)
if os.path.exists(cache_dir):
    items = os.listdir(cache_dir)
    print(f"  Contents ({len(items)} items):", flush=True)
    for item in items:
        print(f"    {item}", flush=True)
    model_dir = os.path.join(cache_dir, "models--sentence-transformers--paraphrase-multilingual-mpnet-base-v2")
    if os.path.exists(model_dir):
        print(f"  Model folder: FOUND", flush=True)
        for root, dirs, files in os.walk(model_dir):
            level = root.replace(model_dir, '').count(os.sep)
            indent = '    ' * level
            print(f"  {indent}{os.path.basename(root)}/", flush=True)
            if level < 2:
                for f in files:
                    fpath = os.path.join(root, f)
                    size_mb = round(os.path.getsize(fpath) / 1024 / 1024, 1)
                    print(f"  {indent}  {f} ({size_mb} MB)", flush=True)
    else:
        print(f"  Model folder: NOT FOUND", flush=True)
else:
    print(f"  Cache dir does not exist", flush=True)

# Step 3: load embedding model
print(flush=True)
print("=== Step 3: load embedding model ===", flush=True)
print("  Creating SentenceTransformerEmbeddingFunction...", flush=True)
try:
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-mpnet-base-v2"
    )
    print("  EmbeddingFunction created: OK", flush=True)
except Exception as e:
    print(f"  EmbeddingFunction FAIL: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("  Testing embedding on sample text...", flush=True)
try:
    result = ef(["тест"])
    print(f"  Embedding shape: {len(result)}x{len(result[0])}: OK", flush=True)
except Exception as e:
    print(f"  Embedding test FAIL: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 4: ChromaDB init
print(flush=True)
print("=== Step 4: ChromaDB init ===", flush=True)
print("  Creating PersistentClient...", flush=True)
try:
    client = chromadb.PersistentClient(path="./test_diag_chroma")
    print("  PersistentClient: OK", flush=True)
except Exception as e:
    print(f"  PersistentClient FAIL: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("  Creating collection...", flush=True)
try:
    col = client.get_or_create_collection("diag_test", embedding_function=ef)
    print("  Collection created: OK", flush=True)
except Exception as e:
    print(f"  Collection FAIL: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 5: add and search
print(flush=True)
print("=== Step 5: add document and search ===", flush=True)
print("  Adding document...", flush=True)
try:
    col.add(ids=["test1"], documents=["Москва — столица России"])
    print("  Add: OK", flush=True)
except Exception as e:
    print(f"  Add FAIL: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("  Querying...", flush=True)
try:
    results = col.query(query_texts=["столица"], n_results=1)
    print(f"  Query result: {results['documents'][0]}: OK", flush=True)
except Exception as e:
    print(f"  Query FAIL: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)

import shutil
shutil.rmtree("./test_diag_chroma", ignore_errors=True)

print(flush=True)
print("=== ALL STEPS PASSED ===", flush=True)
