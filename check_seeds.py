#!/usr/bin/env python3
import sys
sys.path.insert(0, '.')

from src.dataset.seeds import SEED_EXAMPLES

print(f"Total seeds: {len(SEED_EXAMPLES)}")
print(f"\nFirst seed: {SEED_EXAMPLES[0]['instruction'][:60]}...")
print(f"Last seed: {SEED_EXAMPLES[-1]['instruction'][:60]}...")

# Count seeds by checking for math/logic markers
math_count = sum(1 for s in SEED_EXAMPLES if any(w in s['instruction'].lower() for w in ['math', 'train', 'speed', 'probability', 'algebra', 'calculus', 'physics']))
print(f"\nMath-related seeds: ~{math_count}")

# Check system prompt
from src.dataset.formatter import SYSTEM_MESSAGE
if 'PRESERVE all numbers' in SYSTEM_MESSAGE:
    print("✓ System prompt rule 9-10 present")
else:
    print("✗ System prompt rule 9-10 missing")
