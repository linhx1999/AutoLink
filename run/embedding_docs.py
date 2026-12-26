# Original (26c7231):
# from sentence_transformers import SentenceTransformer
from embedding_client import EmbeddingClient
import os
import json
import data_layer
import telemetry
import numpy as np
import faiss
from stage_progress import stage_bar
import time
from pathlib import Path


# BIGQUERY_PATH = "resource/databases/bigquery"
# SNOWFLAKE_PATH = "resource/databases/snowflake"
# LOCALDB_PATH = "resource/databases/sqlite"
BIGQUERY_PATH = data_layer.resource_path("databases/bigquery")
SNOWFLAKE_PATH = data_layer.resource_path("databases/snowflake")
LOCALDB_PATH = data_layer.resource_path("databases/sqlite")

DBS_PATH = [BIGQUERY_PATH, SNOWFLAKE_PATH, LOCALDB_PATH]

def embed_documents(input_file: str, embed_path: str, batch_size: int = 32):
    os.makedirs(embed_path, exist_ok=True)

    # Original (26c7231):
    #     model = SentenceTransformer("BAAI/bge-large-en-v1.5")
    model = EmbeddingClient()

    with open(input_file, "r", encoding="utf-8") as f:
        documents = json.load(f)

    # The encoder consumes the same zipped column triples as the original loop.
    total = sum(
        min(len(table[key]) for key in ("columns", "column_types", "sample_values"))
        for tables in documents.values() for table in tables.values()
    )
    with stage_bar("embeddings", total, "列") as bar:
        _embed_databases(documents, model, embed_path, batch_size, bar)


def _embed_databases(documents, model, embed_path, batch_size, bar):
    for db_name, tables in documents.items():
        bar.set_postfix_str(db_name, refresh=False)

        db_dir = os.path.join(embed_path, db_name)
        os.makedirs(db_dir, exist_ok=True)

        all_descriptions = []
        metadata_mapping = []

        for table_name, table_info in tables.items():
            columns = table_info["columns"]
            column_types = table_info["column_types"]
            column_values = table_info["sample_values"]
            
            if len(columns) != len(column_types) or len(columns) != len(column_values) or len(column_types) != len(column_values):
                print(f"Warning: Length mismatch in table {table_name} of database {db_name}.")
                print(f"Columns: {len(columns)}, Column Types: {len(column_types)}, Column Values: {len(column_values)}")
            
            for (column_name, desc), column_type, column_value in zip(columns.items(), column_types, column_values):
                all_descriptions.append(desc)
                metadata_mapping.append({
                    "table": table_name,
                    "column": column_name,
                    "column_type": column_type,
                    "column_value": column_value,
                    "description": desc
                })

        db_embeddings = []
        for i in range(0, len(all_descriptions), batch_size):
            batch_descriptions = all_descriptions[i:i + batch_size]
            # Original (26c7231):
            #             batch_embeddings = model.encode(batch_descriptions, convert_to_numpy=True)
            with telemetry.scope(stage="embeddings", db_id=db_name,
                                 batch_index=i // batch_size, embedding_role="document"):
                batch_embeddings = model.encode(batch_descriptions, convert_to_numpy=True)
            db_embeddings.extend(batch_embeddings)
            bar.update(len(batch_descriptions))

        assert len(db_embeddings) == len(metadata_mapping)

        dimension = len(db_embeddings[0])
        index = faiss.IndexFlatL2(dimension)
        index.add(np.array(db_embeddings, dtype=np.float32))

        faiss.write_index(index, os.path.join(db_dir, "index.faiss"))
        data_layer.write_json(Path(db_dir) / "embedding_config.json",
                              model.config.signature())

        with open(os.path.join(db_dir, "metadata.json"), "w", encoding="utf-8") as f_meta:
            json.dump(metadata_mapping, f_meta, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    for db in DBS_PATH:
        if "bigquery" in db:
            print("Embedding BigQuery documents...")
            # embed_documents(os.path.join("documents", "bigquery.json"), "embeddings/bigquery", batch_size=1024)
            embed_documents(data_layer.artifact_path("documents/bigquery.json"), data_layer.artifact_path("embeddings/bigquery"), batch_size=1024)
        if "snowflake" in db:
            print("Embedding Snowflake documents...")
            # embed_documents(os.path.join("documents", "snowflake.json"), "embeddings/snowflake", batch_size=1024)
            embed_documents(data_layer.artifact_path("documents/snowflake.json"), data_layer.artifact_path("embeddings/snowflake"), batch_size=1024)
        if "sqlite" in db:
            print("Embedding SQLite documents...")
            # embed_documents(os.path.join("documents", "localdb.json"), "embeddings/localdb", batch_size=1024)
            embed_documents(data_layer.artifact_path("documents/localdb.json"), data_layer.artifact_path("embeddings/localdb"), batch_size=1024)
