import argparse
import json
from tqdm import tqdm
import os
from systems import simplify_baseline, simplify_expert, GenerativePipeline

def read_jsonl(filepath):
    """Reads a .jsonl file and returns a list of dictionaries."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]

def write_jsonl(data, filepath):
    """Writes a list of dictionaries to a .jsonl file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        for entry in data:
            f.write(json.dumps(entry) + '\n')

def main():
    parser = argparse.ArgumentParser(description="Run simplification systems from 'HOPE at TSAR 2025'.")
    parser.add_argument(
        '--system', type=str, required=True, choices=['baseline', 'expert', 'generative'],
        help="The simplification system to run."
    )
    parser.add_argument(
        '--input_file', type=str, required=True,
        help="Path to the input .jsonl file (e.g., data/tsar2025_test_blind.jsonl)."
    )
    parser.add_argument(
        '--output_file', type=str, required=True,
        help="Path to save the generated output .jsonl file."
    )
    args = parser.parse_args()

    input_data = read_jsonl(args.input_file)
    outputs = []

    if args.system == 'generative':
        generative_pipeline = GenerativePipeline()

    for item in tqdm(input_data, desc=f"Running {args.system.capitalize()} system"):
        original_text = item['original']
        target_cefr = item['target_cefr']
        simplified_text = ""

        if args.system == 'baseline':
            simplified_text = simplify_baseline(original_text)
        elif args.system == 'expert':
            simplified_text = simplify_expert(original_text, target_cefr)
        elif args.system == 'generative':
            simplified_text = generative_pipeline.simplify(original_text, target_cefr)

        outputs.append({
            'text_id': item['text_id'],
            'simplified': simplified_text
        })

    write_jsonl(outputs, args.output_file)
    print(f"\n✅ Successfully generated {len(outputs)} simplifications.")
    print(f"   Saved to: {args.output_file}")

if __name__ == '__main__':
    main()