
import argparse
import json
from src.extractor import extract_for_query


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Path to input text manual")
    p.add_argument("--query", required=True, help="Natural language query")
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--collection-name", default="vehicle_specs", help="ChromaDB collection name")
    args = p.parse_args()

    result = extract_for_query(
        args.input, 
        args.query, 
        top_k=args.topk,
        collection_name=args.collection_name
    )
    print(json.dumps({
        "query": result["query"],
        "extracted_specs": result["extracted_specs"]
    }, indent=2))


if __name__ == "__main__":
    main()
