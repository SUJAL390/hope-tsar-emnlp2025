import re
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
from sentence_transformers import SentenceTransformer, util

# --- System 1: Baseline ---
# Logic derived from the paper's description of a "curated 10-word substitution dictionary".
BASELINE_LEXICON = {
    'approximately': 'about', 'demonstrated': 'showed', 'subsequently': 'then',
    'utilise': 'use', 'facilitate': 'help', 'commence': 'start',
    'terminate': 'end', 'endeavour': 'try', 'assistance': 'help',
    'extraordinary': 'amazing'
}

def simplify_baseline(text: str) -> str:
    """
    Implements the deterministic Baseline system.
    1. Lowercases text.
    2. Applies a curated 10-word substitution dictionary.
    3. Capitalizes the first letter of the output.
    """
    simplified = text.lower()
    for old, new in BASELINE_LEXICON.items():
        simplified = simplified.replace(old, new)
    
    if simplified:
        simplified = simplified[0].upper() + simplified[1:]
    return simplified.strip()


# --- System 2: Expert ---
# Logic derived from the paper's description of a two-tiered lexicon and truncation rule.
# The `expert_text_simplification` function in the notebook was used as a base.
EXPERT_LEXICON_A_LEVEL = {
    "approximately": "about", "substantial": "big", "individuals": "people",
    "established": "made", "demonstrated": "showed", "subsequently": "then",
    "utilise": "use", "utilize": "use", "facilitate": "help", "commence": "start",
    "terminate": "end", "endeavour": "try", "assistance": "help",
    "extraordinary": "amazing", "furthermore": "also", "nevertheless": "but",
    "consequently": "so", "magnificent": "great", "tremendous": "very big",
    "beneficial": "good", "implementation": "doing", "methodology": "way",
    "acquisition": "getting"
}

EXPERT_LEXICON_B_LEVEL = {
    "approximately": "about", "utilise": "use", "utilize": "use",
    "commence": "start", "terminate": "end", "endeavour": "try",
    "extraordinary": "amazing", "assistance": "help"
}

def simplify_expert(text: str, target_cefr: str) -> str:
    """
    Implements the heuristic-driven Expert system.
    1. Uses a two-tiered substitution lexicon based on target CEFR.
    2. Applies a sentence truncation rule for long A1/A2 texts.
    """
    simplified = text.lower()
    
    replacements = EXPERT_LEXICON_A_LEVEL if target_cefr.upper() in ['A1', 'A2'] else EXPERT_LEXICON_B_LEVEL
    for old, new in replacements.items():
        simplified = simplified.replace(old, new)
        
    # Heuristic for structural simplification (truncation)
    if target_cefr.upper() in ['A1', 'A2'] and len(text.split()) > 50:
        sentences = re.split(r'(?<=[.!?])\s+', simplified)
        simplified = ' '.join(sentences[:3])

    if simplified:
        simplified = simplified[0].upper() + simplified[1:]
    return ' '.join(simplified.split()) # Cleans up extra spaces


# --- System 3: Generative Pipeline ---
# This class is a direct implementation of the three stages described in the paper,
# using the models and parameters from the notebook.
class GenerativePipeline:
    def __init__(self, device=None):
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Initializing Generative Pipeline on device: {self.device}")
        
        self.t5_tokenizer = T5Tokenizer.from_pretrained('t5-base')
        self.t5_model = T5ForConditionalGeneration.from_pretrained('t5-base').to(self.device)
        self.similarity_model = SentenceTransformer('all-MiniLM-L6-v2', device=self.device)
        print("Generative Pipeline ready.")

    def _preprocess_text(self, text: str, target_cefr: str) -> str:
        """
        Stage 1: Applies the non-truncating lexical rules from the Expert system.
        """
        simplified = text.lower()
        replacements = EXPERT_LEXICON_A_LEVEL if target_cefr.upper() in ['A1', 'A2'] else EXPERT_LEXICON_B_LEVEL
        for old, new in replacements.items():
            simplified = simplified.replace(old, new)
        return ' '.join(simplified.split())

    def _create_prompt(self, text: str, target_cefr: str) -> str:
        """Stage 2: Creates the dynamic instructional prompt for the T5 model."""
        cefr_map = {
            'A1': 'for a beginner', 'A2': 'for an elementary level',
            'B1': 'for an intermediate level', 'B2': 'for an upper-intermediate level'
        }
        level_desc = cefr_map.get(target_cefr.upper(), 'for an intermediate level')
        return f"Simplify this text using clear language {level_desc}: {text}"

    def simplify(self, text: str, target_cefr: str) -> str:
        """
        Runs the full multi-stage generative pipeline.
        """
        preprocessed_text = self._preprocess_text(text, target_cefr)
        prompt = self._create_prompt(preprocessed_text, target_cefr)
        
        inputs = self.t5_tokenizer.encode(prompt, return_tensors="pt", max_length=512, truncation=True).to(self.device)
        outputs = self.t5_model.generate(
            inputs,
            max_length=256,
            temperature=0.7,
            top_p=0.9,
            num_beams=4,
            early_stopping=True
        )
        t5_output = self.t5_tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Stage 3: Semantic Guardrail
        original_embedding = self.similarity_model.encode(text, convert_to_tensor=True)
        t5_embedding = self.similarity_model.encode(t5_output, convert_to_tensor=True)
        cosine_sim = util.pytorch_cos_sim(original_embedding, t5_embedding).item()
        
        # If similarity is too low, revert to the pre-processed text
        final_output = t5_output if cosine_sim >= 0.75 else preprocessed_text

        if final_output:
            final_output = final_output[0].upper() + final_output[1:]
            
        return final_output.strip()